"""连接前向研究、模拟账户与只读报告，不生成额外模型调用。

LiveSettings 固定本轮基金、资金与策略阈值；load_live 从显式JSON读取配置。
LiveSession 复用 market/forward/Ledger/PaperStore：refresh 取得真实净值并结算，
cycle 登记频率基线及模拟指令，apply_sentiment 消费当前Codex已登记的预测。
舆情申请必须引用该轮基线冻结的行情快照；不同输入在创建应用记录和订单前拒绝。
write_report 原子替换看板报告，错误和滞后数据保留；浏览器刷新不触发交易。
报告中的 prediction_scores 直接使用 Ledger.score 的日期等权分组，保留准时、迟到、
回放及待结算边界；方法名称另附映射，不在看板重算或混入模拟交易收益。
交易日历仅用于本次明确配置的境内基金，基金暂停日仍须配置。历史研究目录不改写。
每个公开写入入口持同一个运行锁，失败不自动重试；模拟引擎另用SQLite事务幂等。
信号记录日期和订单成交日期分开：晚间预测不获得次日买入之前的净值涨跌收益。
distribution_status 核对三个已有账户与配置，返回原政策指纹及现金分红选择；
elect_cash_distribution 和 register_cash_dividend 显式接收已审阅输入，复用PaperStore
的三账户原子事务。不初始化账户、联网、推进支付或生成订单，也不改初始政策。
选择和公告登记后由既有refresh推进结算；公告真实性、资格及金额须由调用者核验。
"""

import json
import os
import tempfile
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd
from filelock import FileLock
from pydantic import Field, model_validator

from .forward import issue_frequency, register_forward_method, settle_previous
from .ledger import Ledger, validate_history
from .market import fetch_nav_history
from .models import FundCode, Record
from .paper import CashDistributionElection, CashDividend, FundRules, PaperStore, policy_sha256

SHANGHAI = ZoneInfo("Asia/Shanghai")
ACCOUNT_NAMES = {
    "sentiment": "Codex舆情策略",
    "frequency": "上涨频率基线",
    "buy_hold": "等额买入持有",
}


class LiveFund(Record):
    code: FundCode
    name: str
    user_code: str
    rules: FundRules
    rule_sources: list[str]
    assumptions: list[str]


class LiveSettings(Record):
    enabled: bool = False
    fund_codes: list[LiveFund]
    initial_cash: Annotated[float, Field(gt=0, le=1_000_000)] = 100000
    timezone: Literal["Asia/Shanghai"] = "Asia/Shanghai"
    forecast_time: str = "20:30"
    lookback_dates: Annotated[int, Field(ge=1)] = 252
    buy_threshold: Annotated[float, Field(ge=0, le=1)] = 0.55
    sell_threshold: Annotated[float, Field(ge=0, le=1)] = 0.45
    root: str = "data/forward"
    automation_id: str | None = None
    refresh_automation_id: str | None = None

    @model_validator(mode="after")
    def consistent(self):
        codes = [f.code for f in self.fund_codes]
        if not codes or len(codes) != len(set(codes)):
            raise ValueError("需要非空且唯一的基金名单")
        if self.sell_threshold >= self.buy_threshold:
            raise ValueError("卖出阈值须小于买入阈值")
        time.fromisoformat(self.forecast_time)
        return self


def load_live(path: Path) -> LiveSettings:
    return LiveSettings.model_validate_json(Path(path).read_bytes())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as f:
        temporary = Path(f.name)
        try:
            f.write(raw + "\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def valuation_dates(settings, now):
    """配置的境内开放日：不把周末工作日当交易日，不推断境外估值日。"""
    today = now.astimezone(SHANGHAI).date()
    pairs = []
    for fund in settings.fund_codes:
        rules = fund.rules
        calendar = xcals.get_calendar(rules.calendar)
        base = calendar.date_to_session(pd.Timestamp(today), direction="previous").date()
        while base in rules.closed_dates:
            base = calendar.previous_session(pd.Timestamp(base)).date()
        target = calendar.next_session(pd.Timestamp(base)).date()
        while target in rules.closed_dates:
            target = calendar.next_session(pd.Timestamp(target)).date()
        pairs.append((base, target))
    if len(set(pairs)) != 1:
        raise ValueError("基金开放日不一致，需要分开预测，不能强制共用日期")
    if now.astimezone(SHANGHAI).time() < time(15):
        raise ValueError("晚间前向流程只在北京时间15:00后运行")
    return pairs[0]


class LiveSession:
    def __init__(self, settings, project_root, *, clock=None, fetcher=fetch_nav_history):
        self.settings = settings
        self.root = Path(project_root) / settings.root
        self.root.mkdir(parents=True, exist_ok=True)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.fetcher = fetcher
        self.ledger = Ledger(self.root / "ledger", clock=self.clock)
        self.paper = PaperStore(self.root / "paper.sqlite3", clock=self.clock)
        self.lock = FileLock(str(self.root / "cycle.lock"), timeout=0)
        self.funds = {f.code: f for f in settings.fund_codes}

    def _initial_policy(self):
        return {
            "funds": sorted(self.funds),
            "buy_threshold": self.settings.buy_threshold,
            "sell_threshold": self.settings.sell_threshold,
            "allocation": "initial_cash_equal_sleeves",
            "rules": {k: v.rules.model_dump(mode="json") for k, v in self.funds.items()},
        }

    def initialize(self):
        policy = self._initial_policy()
        for key, name in ACCOUNT_NAMES.items():
            self.paper.create_account(key, name, self.settings.initial_cash, policy)

    def _distribution_status(self):
        policies = self.paper.distribution_policies(list(ACCOUNT_NAMES))
        expected = policy_sha256(self._initial_policy())
        for key, policy in policies.items():
            if (
                policy["initial_policy_sha256"] != expected
                or policy["name"] != ACCOUNT_NAMES[key]
                or Decimal(policy["initial_cash_exact"]) != Decimal(str(self.settings.initial_cash))
            ):
                raise ValueError("前向配置与已有账户不一致，不能改变分红设置或登记事件")
        return {"accounts": policies}

    def distribution_status(self):
        """读取已初始化的三个账户，未初始化或配置漂移时拒绝，不自动建账户。"""
        with self.lock:
            return self._distribution_status()

    def elect_cash_distribution(self, request):
        """显式为三个旧账户选择现金分红，保留初始政策并绑定生效日期。"""
        request = CashDistributionElection.model_validate(request)
        if set(request.expected_initial_policy_sha256) != set(ACCOUNT_NAMES):
            raise ValueError("现金分红选择必须完整包含三个前向账户")
        with self.lock:
            self._distribution_status()
            return self.paper.elect_cash_distribution(request)

    def register_cash_dividend(self, event):
        """登记已核验的配置内基金公告；只冻结权益，后续refresh推进应收及到账。"""
        event = CashDividend.model_validate(event)
        if event.fund_code not in self.funds:
            raise ValueError("分红基金不在前向配置中")
        with self.lock:
            self._distribution_status()
            return self.paper.register_cash_dividend_batch(list(ACCOUNT_NAMES), event)

    def _deadline(self, *, bootstrap=False):
        now = self.clock()
        local = now.astimezone(SHANGHAI)
        start = datetime.combine(
            local.date(), time.fromisoformat(self.settings.forecast_time), SHANGHAI
        )
        if local < start:
            raise ValueError("尚未到配置的晚间预测时间")
        path = self.root / "bootstrap.json"
        if bootstrap:
            if path.exists():
                deadline = datetime.fromisoformat(json.loads(path.read_bytes())["deadline"])
            else:
                if self.ledger.records("predictions"):
                    raise ValueError("首次试运行只能在尚无前向预测时启用")
                deadline = now + timedelta(minutes=30)
                atomic_json(
                    path,
                    {
                        "started_at": now.isoformat(),
                        "deadline": deadline.isoformat(),
                        "note": "首次启动窗口，不冒充当天20:30准时运行",
                    },
                )
        else:
            deadline = start + timedelta(minutes=15)
        if now > deadline:
            raise ValueError("已超过本轮固定截止时间；首次启动可显式使用bootstrap，日常不能回填")
        return deadline

    def _history(self):
        manifest = json.loads((self.root / "market-latest.json").read_bytes())
        path = self.root / manifest["path"]
        if sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
            raise ValueError("当前行情快照哈希不匹配")
        return path, validate_history(pd.read_csv(path, dtype={"fund_code": str}), self.clock())

    @staticmethod
    def _paper_history(history):
        frame = history.rename(columns={"unit_nav": "nav"}).copy()
        frame["nav_date"] = frame.nav_date.map(str)
        frame["observed_at"] = frame.observed_at.map(lambda x: pd.Timestamp(x).isoformat())
        return frame[["fund_code", "nav_date", "nav", "observed_at"]].to_dict("records")

    def _fetch(self):
        frames, failures = [], []
        for code in self.funds:
            try:
                frame = self.fetcher(code)
                if frame.empty:
                    raise ValueError("来源返回空净值表")
                frames.append(frame)
            except Exception as exc:
                failures.append({"fund_code": code, "error": str(exc), "type": type(exc).__name__})
        stamp = self.clock().strftime("%Y%m%dT%H%M%S%fZ")
        if failures:
            atomic_json(self.root / "runs" / f"{stamp}-fetch-failed.json", {"failures": failures})
            raise ValueError(f"本轮净值不完整：{failures}")
        history = validate_history(pd.concat(frames, ignore_index=True), self.clock())
        payload = history.to_csv(index=False).encode()
        digest = sha256(payload).hexdigest()
        path = self.root / "market" / f"{stamp}-{digest[:12]}.csv"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError("相同快照标识已有不同内容")
        else:
            with path.open("xb") as f:
                f.write(payload)
        atomic_json(
            self.root / "market-latest.json",
            {
                "path": str(path.relative_to(self.root)),
                "sha256": digest,
                "observed_at": self.clock().isoformat(),
            },
        )
        return path, history

    def refresh(self):
        """更新净值、既有订单和结果；不产生新预测或交易申请。"""
        with self.lock:
            self.initialize()
            try:
                _, history = self._fetch()
                self.paper.advance(self._paper_history(history))
                settle_previous(
                    self.ledger,
                    history,
                    before_target_date=self.clock().astimezone(SHANGHAI).date() + timedelta(days=1),
                )
                return self.write_report(history)
            except Exception as exc:
                self.write_report(None, error=str(exc))
                raise

    def cycle(self, *, fetch=True, bootstrap=False):
        """晚间基线预测与模拟指令；舆情判断由Codex另行登记后apply。"""
        if not self.settings.enabled:
            raise ValueError("前向配置尚未启用")
        with self.lock:
            self.initialize()
            try:
                base, target = valuation_dates(self.settings, self.clock())
                if base != self.clock().astimezone(SHANGHAI).date():
                    raise ValueError("非共同基金开放日，只能刷新已有账户与预测结果")
                deadline = self._deadline(bootstrap=bootstrap)
                path, history = self._fetch() if fetch else self._history()
                self.paper.advance(self._paper_history(history))
                if self.clock() > deadline:
                    raise ValueError("取数完成时已超过固定截止时间，不生成迟到预测或新订单")
                method = register_forward_method(
                    self.ledger,
                    fund_codes=list(self.funds),
                    lookback_dates=self.settings.lookback_dates,
                )
                cutoff = self.clock()
                predictions = issue_frequency(
                    self.ledger,
                    path,
                    fund_codes=list(self.funds),
                    expected_base_date=base,
                    target_nav_date=target,
                    information_cutoff=cutoff,
                    deadline=deadline,
                    method_id=method.method_id,
                    lookback_dates=self.settings.lookback_dates,
                )
                self._orders("frequency", predictions, history, target)
                self._orders("buy_hold", [], history, target)
                settle_previous(self.ledger, history, before_target_date=target)
                report = self.write_report(history)
                atomic_json(
                    self.root / "cycle-latest.json",
                    {
                        "generated_at": self.clock().isoformat(),
                        "target_nav_date": str(target),
                        "base_nav_date": str(base),
                        "snapshot": str(path),
                        "frequency_method_id": method.method_id,
                        "deadline": deadline.isoformat(),
                        "bootstrap": bootstrap,
                        "sentiment_status": "awaiting_codex_forecasts",
                    },
                )
                return report
            except Exception as exc:
                self.write_report(None, error=str(exc))
                raise

    def _orders(self, account_id, predictions, history, target):
        report = self.paper.report(account_id, self._paper_history(history))
        known = {p.fund_code: p for p in predictions}
        budget = Decimal(str(self.settings.initial_cash)) / len(self.funds)
        for code, fund in self.funds.items():
            report = self.paper.report(account_id, self._paper_history(history))
            orders = [o for o in report["orders"] if o["fund_code"] == code]
            if account_id == "buy_hold" and orders:
                continue
            if any(o["status"] not in ("confirmed", "paid") for o in orders):
                continue
            if any(o["execution_date"] == str(target) for o in orders):
                continue
            position = next((p for p in report["positions"] if p["fund_code"] == code), None)
            units = Decimal(position["units_exact"]) if position else Decimal(0)
            available = Decimal(position["available_units_exact"]) if position else Decimal(0)
            prediction = known.get(code)
            if account_id != "buy_hold" and prediction is None:
                continue
            p = 1 if account_id == "buy_hold" else prediction.p_up
            request = f"{account_id}:{code}:{target}"
            kwargs = {
                "account_id": account_id,
                "request_id": request,
                "fund_code": code,
                "execution_date": target,
                "rules": fund.rules,
                "prediction_id": prediction.prediction_id if prediction else None,
            }
            if p >= self.settings.buy_threshold and units == 0:
                cash = min(budget, Decimal(str(report["cash"]))).quantize(Decimal("0.01"))
                if cash >= 1:
                    self.paper.submit_order(**kwargs, side="buy", amount=str(cash))
            elif p <= self.settings.sell_threshold and available > 0:
                self.paper.submit_order(**kwargs, side="sell", units=str(available))

    def apply_sentiment(self, method_id):
        """只消费已存的完整、准时前向预测，不用基线冒充缺失的舆情判断。"""
        from .models import Forecast

        if not self.settings.enabled:
            raise ValueError("前向配置尚未启用")
        with self.lock:
            self.initialize()
            _, history = self._history()
            base, target = valuation_dates(self.settings, self.clock())
            cycle = json.loads((self.root / "cycle-latest.json").read_bytes())
            deadline = datetime.fromisoformat(cycle["deadline"])
            if cycle["target_nav_date"] != str(target) or self.clock() > deadline:
                raise ValueError("没有同目标日有效运行窗口，或已超过截止")
            methods = {m["method_id"]: m for m in self.ledger.records("methods")}
            if (
                method_id not in methods
                or methods[method_id]["name"] == "pooled_recent_up_frequency"
            ):
                raise ValueError("需要明确的Codex舆情预测方法")
            predictions = [
                Forecast.model_validate(p)
                for p in self.ledger.records("predictions")
                if p["mode"] == "forward"
                and p["method_id"] == method_id
                and p["target_nav_date"] == str(target)
            ]
            if {p.fund_code for p in predictions} != set(self.funds) or len(predictions) != len(
                self.funds
            ):
                raise ValueError("本轮舆情预测基金不完整")
            if any(
                p.base_nav_date != base or p.late or not p.evidence_ids or p.deadline != deadline
                for p in predictions
            ):
                raise ValueError("舆情预测须准时、基础日期匹配且引用实际证据")
            cycle_digest = sha256(Path(cycle["snapshot"]).read_bytes()).hexdigest()
            if any(p.data_snapshot_sha256 != cycle_digest for p in predictions):
                raise ValueError("舆情预测须使用本轮基线冻结的行情快照")
            application = self.root / "applications" / f"{target}.json"
            identity = {
                "method_id": method_id,
                "prediction_ids": [p.prediction_id for p in predictions],
            }
            if application.exists():
                prior = json.loads(application.read_bytes())
                if any(prior[k] != v for k, v in identity.items()):
                    raise ValueError("该目标日已有其它舆情方法应用，不能改写策略身份")
            else:
                atomic_json(
                    application, {**identity, "status": "planned", "target_nav_date": str(target)}
                )
            self._orders("sentiment", predictions, history, target)
            atomic_json(
                application, {**identity, "status": "applied", "target_nav_date": str(target)}
            )
            atomic_json(
                self.root / "sentiment-latest.json",
                {
                    "method_id": method_id,
                    "target_nav_date": str(target),
                    "applied_at": self.clock().isoformat(),
                    "prediction_ids": [p.prediction_id for p in predictions],
                },
            )
            return self.write_report(history)

    def write_report(self, history, *, error=None):
        if history is None:
            try:
                _, history = self._history()
            except (OSError, ValueError):
                history = None
        rows = self._paper_history(history) if history is not None else []
        accounts = [self.paper.report(k, rows) for k in self.paper.accounts()]
        warnings = [
            "模拟费用/到账按配置规则；当前收益未包含未处理的分红拆分。",
            "晚间申请按未来开放日未知净值成交，不获得买入前的预测日涨跌。",
        ]
        if error:
            warnings.append(error)
        if history is not None:
            for code, frame in history.groupby("fund_code"):
                warnings.extend(self.funds[code].assumptions)
        outcomes = {x["prediction_id"]: x for x in self.ledger.records("outcomes")}
        names = {m["method_id"]: m["name"] for m in self.ledger.records("methods")}
        forecasts = [
            {
                "fund_code": p["fund_code"],
                "target_nav_date": p["target_nav_date"],
                "p_up": p["p_up"],
                "method": names.get(p["method_id"], p["method_id"]),
                "issued_at": p["issued_at"],
                "status": outcomes.get(p["prediction_id"], {}).get("status", "pending"),
                "actual_return": outcomes.get(p["prediction_id"], {}).get("actual_return"),
            }
            for p in self.ledger.records("predictions")
        ]
        report = {
            "generated_at": self.clock().isoformat(),
            "status": "data_error" if error else "provisional",
            "error": error,
            "warnings": list(dict.fromkeys(warnings)),
            "accounts": accounts,
            "forecasts": forecasts,
            "prediction_scores": {**self.ledger.score(), "method_names": names},
            "market_data": []
            if history is None
            else [
                {
                    "fund_code": code,
                    "name": self.funds[code].name,
                    "latest_nav_date": str(frame.nav_date.max()),
                    "observed_at": frame.observed_at.max().isoformat(),
                }
                for code, frame in history.groupby("fund_code")
            ],
        }
        atomic_json(self.root / "report.json", report)
        return report
