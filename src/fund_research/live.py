"""连接前向研究、模拟账户与只读报告，不生成额外模型调用。

LiveSettings 固定本轮基金、资金与策略阈值；load_live 从显式JSON读取配置。
LiveSession 复用 market/forward/Ledger/PaperStore：refresh 取得真实净值并结算，
cycle 登记频率基线及模拟指令，apply_sentiment 消费当前Codex已登记的预测。
paper_factory 和 ledger_factory 可供研究入口注入既有存储访问器，默认保持原有类型。
_orders 先为整轮策略预测保存买入、卖出或持有意图，再记录提交或受阻结果；订单与
结果记录之间发生中断时使用原请求键恢复，不补造未发生的订单。买入持有账户保留原流程。
refresh 先在本地恢复建议关联，再请求行情，因此取数失败也能报告已提交或过期状态。
截止后刷新逐条记录已冻结建议的影子未执行诊断；该过程不创建影子场景或订单。
已认证的未完成基线周期在刷新或归档前，按冻结行情和方法核验已保存预测并补登记建议；
旧周期保持只读，登记时间是真实恢复时间，截止后的建议只标记受阻，不生成订单。
舆情申请必须引用该轮基线冻结的行情快照；不同输入在创建应用记录和订单前拒绝。
显式绑定有界策略的新方法通过context_adjustment核验实际周期基线、调整和概率，
校验完成后再创建应用记录；命名有界候选的新交接须绑定策略，其它方法保留通用入口。
新建或恢复模拟申请前复核预测所引用的账本依赖；有效周期窗口内已完成应用重试恢复摘要且不重复下单。
write_report 原子替换看板报告，错误和滞后数据保留；浏览器刷新不触发交易。
refresh 逐基金保存实际行情批次及版本交接，部分成功只推进可用净值对应的既有记录；
本批未取得的基金在账户、影子及建议视图中统一标记估值未知，部分批次暂停权益曲线。
预测明细保留账本原有理由和信息截止，供看板解释每一条预测的依据及时间范围。
行情明细的净值日期和获取时间来自同一最新日期行，避免较旧日期的后续修订混淆时效。
报告中的 prediction_scores 直接使用 Ledger.score 的日期等权分组，保留准时、迟到、
回放及待结算边界；方法名称另附映射，不在看板重算或混入模拟交易收益。
交易日历仅用于本次明确配置的境内基金，基金暂停日仍须配置。历史研究目录不改写。
每个公开写入入口持同一个运行锁，失败不自动重试；模拟引擎另用SQLite事务幂等。
cycle-latest 冻结行情、日期、截止及方法；基线准备完成后才允许应用舆情。
新周期在写入 preparing 清单后登记不可变周期证明，再生成预测、建议及订单；
恢复、申请和过期归档分别核验证明，旧周期仅保留原有恢复流程与未认证状态。
同目标日重试复用冻结上下文；write_report 从 applications 与账本预测派生周期状态，
记录缺失、未完成或身份冲突，不把创建时的 sentiment_status 当作当前结果。
apply_sentiment 的单基金入口逐项冻结同一周期的方法、预测及处理状态；清单与 SQLite
分别持久化，依据持久化建议结果区分已处理和截止过期；重试通过原建议和订单请求键
恢复，截止后只核验已有结果并标记过期。逐基金申请只遍历选定基金的订单流程。
信号记录日期和订单成交日期分开：晚间预测不获得次日买入之前的净值涨跌收益。
distribution_status 核对三个已有账户与配置，返回原政策指纹及现金分红选择；
elect_cash_distribution 和 register_cash_dividend 显式接收已审阅输入，复用PaperStore
的三账户原子事务。不初始化账户、联网、推进支付或生成订单，也不改初始政策。
选择和公告登记后由既有refresh推进结算；公告真实性、资格及金额须由调用者核验。
"""

import json
import os
import sqlite3
import tempfile
from contextlib import closing
from copy import deepcopy
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, localcontext
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd
from filelock import FileLock
from pydantic import Field, model_validator

from .forward import issue_frequency, register_forward_method, settle_previous_registered
from .ledger import Ledger, validate_history
from .market import fetch_nav_history
from .models import FundCode, Record
from .paper import (
    ALLOCATION_CONTEXT,
    CashDistributionElection,
    CashDividend,
    FundRules,
    PaperStore,
    _close,
    _instant,
    _offset,
    policy_sha256,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")
ACCOUNT_NAMES = {
    "sentiment": "Codex舆情策略",
    "frequency": "上涨频率基线",
    "buy_hold": "等额买入持有",
}


class CycleRegistrationError(ValueError):
    """周期登记缺失、未完成或与冻结上下文冲突。"""


class CycleRegistrationIncomplete(CycleRegistrationError):
    """周期登记尚缺完成证明，可继续维护已有订单。"""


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
    daily_supervision_enabled: bool = False
    shadow_enabled: bool = False
    shadow_version: str = "1"
    shadow_buy_amounts: dict[str, str] = Field(default_factory=dict)
    shadow_buy_sources: dict[str, str] = Field(default_factory=dict)
    shadow_sell_assumptions: dict[str, dict] = Field(default_factory=dict)
    shadow_sell_policies: dict[str, dict] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent(self):
        codes = [f.code for f in self.fund_codes]
        if not codes or len(codes) != len(set(codes)):
            raise ValueError("需要非空且唯一的基金名单")
        if self.sell_threshold >= self.buy_threshold:
            raise ValueError("卖出阈值须小于买入阈值")
        time.fromisoformat(self.forecast_time)
        if not self.shadow_version.strip() or self.shadow_version != self.shadow_version.strip():
            raise ValueError("影子版本须为无首尾空格的非空字符串")
        if self.shadow_enabled:
            if set(self.shadow_buy_amounts) != set(codes) or set(self.shadow_buy_sources) != set(
                codes
            ):
                raise ValueError("影子配置须为每只基金提供预算与来源")
            if set(self.shadow_sell_assumptions) & set(self.shadow_sell_policies):
                raise ValueError("同一基金只能选择一种影子卖出假设")
            if not set(self.shadow_sell_policies) <= set(codes):
                raise ValueError("影子卖出策略基金不在名单中")
            for policy in self.shadow_sell_policies.values():
                units = Decimal(str(policy.get("units", "0")))
                days = policy.get("holding_days")
                if (
                    not units.is_finite()
                    or units <= 0
                    or isinstance(days, bool)
                    or not isinstance(days, int)
                    or days < 1
                    or policy.get("cost_basis") != "units_times_latest_nav"
                    or not isinstance(policy.get("assumption_source"), str)
                    or not policy["assumption_source"].strip()
                    or not isinstance(policy.get("nav_source"), str)
                    or not policy["nav_source"].strip()
                ):
                    raise ValueError("影子卖出策略须指定份额、持有天数、成本口径和来源")
            if not set(self.shadow_sell_assumptions) <= set(codes):
                raise ValueError("影子卖出假设基金不在名单中")
            for code in codes:
                amount = Decimal(self.shadow_buy_amounts[code])
                if (
                    not amount.is_finite()
                    or amount <= 0
                    or not self.shadow_buy_sources[code].strip()
                ):
                    raise ValueError("影子预算和来源无效")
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
    def __init__(
        self,
        settings,
        project_root,
        *,
        clock=None,
        fetcher=fetch_nav_history,
        paper_factory=PaperStore,
        ledger_factory=Ledger,
    ):
        self.settings = settings
        self.root = Path(project_root) / settings.root
        self.root.mkdir(parents=True, exist_ok=True)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.fetcher = fetcher
        self.ledger = ledger_factory(self.root / "ledger", clock=self.clock)
        self.paper = paper_factory(self.root / "paper.sqlite3", clock=self.clock)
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
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != manifest["sha256"]:
            raise ValueError("当前行情快照哈希不匹配")
        return path, validate_history(
            pd.read_csv(
                BytesIO(payload),
                dtype={"fund_code": str},
                float_precision="round_trip",
                keep_default_na=False,
            ),
            self.clock(),
        )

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
        return self._publish_history(history), history

    def _publish_history(self, history):
        """保存完整共同批次并更新 latest；调用者先核对基金完整性。"""
        if set(history.fund_code) != set(self.funds):
            raise ValueError("完整行情快照基金范围不一致")
        stamp = self.clock().strftime("%Y%m%dT%H%M%S%fZ")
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
        return path

    def _capture_refresh_history(self):
        """读取逐基金批次并复核清单与原始快照字节，返回可用于结算的行情。"""
        from .partial_nav_capture import capture_partial_nav

        root = self.root / "nav-captures"
        root.mkdir(parents=True, exist_ok=True)
        fetcher = self.fetcher
        module = getattr(fetcher, "__module__", type(fetcher).__module__)
        name = getattr(fetcher, "__qualname__", type(fetcher).__qualname__)
        batch = capture_partial_nav(
            self.ledger, root, list(self.funds), fetcher, source=f"{module}.{name}"
        )
        manifest = batch["manifest"]
        raw = Path(manifest["path"]).read_bytes()
        if sha256(raw).hexdigest() != manifest["sha256"]:
            raise ValueError("行情批次清单哈希不一致")
        saved = json.loads(raw)
        if saved.get("batch_id") != batch["batch_id"] or saved.get("results") != batch["results"]:
            raise ValueError("行情批次清单内容不一致")
        frames, sources, failures = [], {}, {}
        for result in batch["results"]:
            code = result["fund_code"]
            if result["usable_for_settlement"]:
                snapshot = result["snapshot"]
                path = Path(snapshot["path"])
                payload = path.read_bytes()
                if sha256(payload).hexdigest() != snapshot["sha256"]:
                    raise ValueError(f"基金 {code} 行情快照哈希不一致")
                frame = validate_history(
                    pd.read_csv(
                        BytesIO(payload),
                        dtype={"fund_code": str},
                        float_precision="round_trip",
                        keep_default_na=False,
                    ),
                    self.clock(),
                )
                if set(frame.fund_code) != {code}:
                    raise ValueError(f"基金 {code} 行情快照身份不一致")
                frames.append(frame)
                sources[code] = {"path": str(path), "sha256": snapshot["sha256"]}
            else:
                failure = result.get("failure") or result.get("handoff") or {}
                failures[code] = failure
        if set(sources) | set(failures) != set(self.funds) or set(sources) & set(failures):
            raise ValueError("行情批次基金范围不一致")
        history = pd.concat(frames, ignore_index=True) if frames else None
        return (
            history,
            sources,
            failures,
            {"batch_id": batch["batch_id"], "manifest": manifest, "results": batch["results"]},
        )

    def _settle_snapshot_sources(self, sources, *, batch_id, before_target_date):
        """逐基金登记冻结字节并结算；单基金失败保留在报告中。"""
        from .settlement_input_registry import read_settlement_input, register_settlement_input

        failures = {}
        for code, source in sources.items():
            try:
                payload = Path(source["path"]).read_bytes()
                digest = sha256(payload).hexdigest()
                if digest != source["sha256"]:
                    raise ValueError("净值快照哈希不一致")
                event = register_settlement_input(self.ledger, payload)["registration"]
                registered = read_settlement_input(self.ledger, event["registration_id"])
                if (
                    registered["registration"] != event
                    or registered["snapshot_bytes"] != payload
                    or event["identity"]["snapshot_sha256"] != digest
                    or code not in event["identity"]["fund_codes"]
                ):
                    raise ValueError("登记净值与基金快照不一致")
                settle_previous_registered(
                    self.ledger,
                    {code: event["registration_id"]},
                    batch_id=batch_id,
                    before_target_date=before_target_date,
                )
            except Exception as exc:
                failures[code] = f"{type(exc).__name__}: {exc}"
        return failures

    def refresh(self):
        """更新净值、既有订单和结果；不产生新预测或交易申请。"""
        with self.lock:
            self._shadow_error = None
            self._daily_errors = []
            supervision_context = None
            recovery_error = None
            history = None
            batch = None
            unavailable = set(self.funds)
            self.initialize()
            try:
                self.paper.reconcile_advices()
                try:
                    self._recover_preparing_intents()
                except CycleRegistrationError as exc:
                    recovery_error = f"准备周期登记未知：{exc}"
                self._recover_existing_shadow_associations()
                self._record_expired_shadow_advice()
                history, sources, failures, batch = self._capture_refresh_history()
                unavailable = set(failures)
                if history is None:
                    empty = pd.DataFrame(
                        columns=["fund_code", "nav_date", "unit_nav", "observed_at", "source"]
                    )
                    self.paper.advance([], record_equity=False)
                    self._advance_existing_shadow(empty, record_equity=False)
                    if self.settings.daily_supervision_enabled:
                        before = self._daily_supervision_report()
                        supervision_context = {
                            "started_at": self.clock().isoformat(),
                            "before": before,
                        }
                        self._refresh_daily_supervision(
                            None, empty, sources=sources, failures=failures, batch=batch
                        )
                    raise ValueError(f"本轮净值不完整，全部不可用：{failures}")
                complete = not failures
                market_path = self._publish_history(history) if complete else None
                self.paper.advance(self._paper_history(history), record_equity=complete)
                self._advance_existing_shadow(history, record_equity=complete)
                if self.settings.daily_supervision_enabled:
                    before = self._daily_supervision_report()
                    supervision_context = {"started_at": self.clock().isoformat(), "before": before}
                    self._refresh_daily_supervision(
                        market_path, history, sources=sources, failures=failures, batch=batch
                    )
                settlement_failures = self._settle_snapshot_sources(
                    sources,
                    batch_id=f"refresh:{batch['batch_id']}",
                    before_target_date=self.clock().astimezone(SHANGHAI).date() + timedelta(days=1),
                )
                if supervision_context is not None and failures and not recovery_error:
                    supervision_context["partial_market"] = True
                errors = [f"本轮部分基金净值不可用：{failures}"] if failures else []
                if settlement_failures:
                    errors.append(f"本轮基金结算失败：{settlement_failures}")
                if recovery_error:
                    errors.append(recovery_error)
                error = "；".join(errors) or None
                return self.write_report(
                    history,
                    error=error,
                    supervision_context=supervision_context,
                    unavailable_funds=unavailable,
                    refresh_batch=batch,
                )
            except Exception as exc:
                self.write_report(
                    history,
                    error=str(exc),
                    supervision_context=supervision_context,
                    unavailable_funds=unavailable,
                    refresh_batch=batch,
                )
                raise

    def _cycle_history(self, cycle):
        """核对周期冻结的文件，并按当前时钟读取该原始快照。"""
        path = Path(cycle["snapshot"])
        payload = path.read_bytes()
        digest = sha256(payload).hexdigest()
        if cycle.get("snapshot_sha256", digest) != digest:
            raise ValueError("周期冻结的行情快照哈希不匹配")
        return path, validate_history(
            pd.read_csv(
                BytesIO(payload),
                dtype={"fund_code": str},
                float_precision="round_trip",
                keep_default_na=False,
            ),
            self.clock(),
        )

    def _cycle_history_with_legacy_location(self, cycle):
        """常规入口可恢复迁移前的未登记周期；缺证证明仅使用原严格读取入口。"""
        try:
            return self._cycle_history(cycle)
        except FileNotFoundError as exc:
            old_path = Path(cycle["snapshot"])
            if (
                exc.filename != str(old_path)
                or cycle.get("registry") is not None
                or cycle.get("baseline_status", "ready") != "ready"
                or not old_path.is_absolute()
                or old_path.parent.name != "market"
            ):
                raise
        path = self.root.absolute() / "market" / old_path.name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("迁移后的行情快照必须是规范路径下的普通文件")
        digest = sha256(path.read_bytes()).hexdigest()
        self._baseline_predictions(cycle, digest)
        if cycle.get("snapshot_sha256", digest) != digest:
            raise ValueError("周期冻结的行情快照哈希不匹配")
        # 用已核对的摘要再次读取，防止两次读取间替换；不改动冻结的清单。
        return self._cycle_history({**cycle, "snapshot": str(path), "snapshot_sha256": digest})

    def _write_cycle(self, path, cycle):
        """原子保存周期并同步目录，在登记证明前保留可重建上下文。"""
        from .paired_portfolio_protocol import _pinned_root, _sync_ledger_directory

        root = SimpleNamespace(root=self.root.absolute())
        with _pinned_root(root) as check_root:
            atomic_json(path, cycle)
            check_root()
            _sync_ledger_directory(root)
            check_root()

    def _sync_preparing_cycle(self, path, expected):
        """恢复前同步清单原字节及目录，并拒绝替换和不完整数据。"""
        import stat

        from .paired_portfolio_protocol import _pinned_root, _sync_ledger_directory

        root = SimpleNamespace(root=self.root.absolute())
        with _pinned_root(root) as check_root:
            before_path = os.lstat(path)
            if not stat.S_ISREG(before_path.st_mode):
                raise ValueError("周期清单必须是普通文件")
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
            try:
                before = os.fstat(fd)
                data = bytearray()
                while part := os.read(fd, 1024 * 1024):
                    data.extend(part)
                os.fsync(fd)
                after, current = os.fstat(fd), os.lstat(path)

                def identity(item):
                    return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns

                if bytes(data) != expected or not identity(before_path) == identity(
                    before
                ) == identity(after) == identity(current):
                    raise ValueError("周期清单在同步期间变化")
            finally:
                os.close(fd)
            _sync_ledger_directory(root)
            check_root()
            if identity(before_path) != identity(os.lstat(path)):
                raise ValueError("周期清单在目录同步期间变化")

    @staticmethod
    def _cycle_registry_context(cycle):
        from .forward_cycle_registry import CycleContext, CycleContextV2

        base = dict(
            base_nav_date=cycle["base_nav_date"],
            target_nav_date=cycle["target_nav_date"],
            deadline=cycle["deadline"],
            information_cutoff=cycle["information_cutoff"],
            snapshot_path=cycle["snapshot"],
            snapshot_sha256=cycle["snapshot_sha256"],
            method_id=cycle["frequency_method_id"],
            funds=cycle["fund_rules"],
            thresholds=cycle["strategy_thresholds"],
        )
        marker = cycle.get("registry")
        if isinstance(marker, dict) and marker.get("schema") == "forward_cycle_registry_v2":
            saved = marker.get("context")
            if not isinstance(saved, dict):
                raise ValueError("周期 v2 上下文缺失")
            canonical = CycleContextV2.model_validate(
                {
                    **base,
                    "schema_version": 2,
                    "account_snapshot_sha256": saved.get("account_snapshot_sha256"),
                }
            ).model_dump(mode="json")
            if saved != canonical:
                raise ValueError("周期登记身份与清单不一致：v2 上下文冲突")
            return canonical
        return CycleContext.model_validate(base).model_dump(mode="json")

    def _cycle_registry_gate(self, cycle, *, register=False):
        """核对周期证明、主账户身份和预测时序；旧周期保持未认证。"""
        import stat

        from . import forward_cycle_registry as registry
        from .models import Forecast
        from .paired_portfolio_protocol import _digest

        try:
            current = registry.cycle_registration_status(self.ledger, cycle["target_nav_date"])
            marker = cycle.get("registry")
            if marker is None:
                if current["status"] != "absent":
                    raise ValueError("已有周期登记但清单缺少登记标记")
                return {"status": "legacy_unverified", "timing": "unknown"}
            if not isinstance(marker, dict) or not (
                (
                    marker.get("schema") == "forward_cycle_registry_v1"
                    and set(marker) == {"schema", "cycle_id"}
                )
                or (
                    marker.get("schema") == "forward_cycle_registry_v2"
                    and set(marker) == {"schema", "cycle_id", "context"}
                )
            ):
                raise ValueError("周期登记标记无效")
            context = self._cycle_registry_context(cycle)
            cycle_id = _digest(context)
            if marker["cycle_id"] != cycle_id:
                raise ValueError("周期登记身份与清单不一致")
            if current["status"] != "absent" and current["cycle_id"] != cycle_id:
                raise ValueError("目标日已有不同周期登记")
            if current["status"] != "complete":
                if not register:
                    raise CycleRegistrationIncomplete("周期登记证明尚未完成")
                proof = registry.freeze_cycle(self.ledger, self.paper, context)
            else:
                proof = registry.read_cycle(self.ledger, cycle_id)
            if proof["cycle_id"] != cycle_id or proof["context"] != context:
                raise ValueError("周期登记内容与清单不一致")
            paper_path = Path(self.paper.path).absolute()
            info = os.lstat(paper_path)
            guard = proof["event"]["guard"]
            if (
                not stat.S_ISREG(info.st_mode)
                or paper_path.resolve(strict=True) != paper_path
                or guard["paper_path"] != str(paper_path)
                or (guard["paper_dev"], guard["paper_ino"]) != (info.st_dev, info.st_ino)
                or not set(ACCOUNT_NAMES) <= set(guard["account_ids"])
            ):
                raise ValueError("周期登记账户范围或数据库身份不一致")
            completed = _instant(proof["proof"]["completed_at"])
            lower_bound = registry.cycle_proof_lower_bound(proof)
            predictions = [
                Forecast.model_validate(row)
                for row in self.ledger.records("predictions")
                if row.get("mode") == "forward"
                and row.get("target_nav_date") == cycle["target_nav_date"]
                and row.get("fund_code") in self.funds
            ]
            if any(_instant(p.issued_at) < (lower_bound or completed) for p in predictions):
                raise ValueError("预测时间早于周期登记完成")
            equal_time = any(_instant(p.issued_at) == lower_bound for p in predictions)
            return {
                "status": "complete",
                "cycle_id": cycle_id,
                "proof_completed_at": completed.isoformat(),
                "proof_observed_at": lower_bound.isoformat() if lower_bound else None,
                "timing": "legacy_unverified"
                if lower_bound is None
                else "same_instant_unverified"
                if equal_time
                else "strict_or_pending",
                "independent_time_authentication": "unknown",
                "account_snapshot_authentication": proof.get(
                    "account_snapshot_authentication", "unknown"
                ),
                "initial_account_creation_authentication": "unknown",
            }
        except CycleRegistrationIncomplete:
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            if "method identity" in str(exc):
                raise CycleRegistrationError(f"方法内容哈希或信息截止不一致：{exc}") from exc
            raise CycleRegistrationError(str(exc)) from exc

    def _baseline_predictions(self, cycle, digest):
        """核对已完成基线与冻结周期，缺失或冲突时拒绝复用。"""
        from .forward import _protocol
        from .models import Forecast, Method

        methods = {m["method_id"]: Method.model_validate(m) for m in self.ledger.records("methods")}
        method = methods[cycle["frequency_method_id"]]
        if method.name != "pooled_recent_up_frequency" or method.files.get(
            "protocol.json"
        ) != _protocol(list(self.funds), self.settings.lookback_dates):
            raise ValueError("周期频率方法身份无效")
        predictions = [
            Forecast.model_validate(p)
            for p in self.ledger.records("predictions")
            if p["mode"] == "forward"
            and p["method_id"] == method.method_id
            and p["target_nav_date"] == cycle["target_nav_date"]
        ]
        if (
            len(predictions) != len(self.funds)
            or {p.fund_code for p in predictions} != set(self.funds)
            or any(
                str(p.base_nav_date) != cycle["base_nav_date"]
                or p.data_snapshot_sha256 != digest
                or p.deadline != datetime.fromisoformat(cycle["deadline"])
                or (
                    "information_cutoff" in cycle
                    and p.information_cutoff != datetime.fromisoformat(cycle["information_cutoff"])
                )
                or p.late
                for p in predictions
            )
        ):
            raise ValueError("周期基线预测与冻结上下文不一致")
        return predictions

    def _check_partial_baseline(self, cycle, digest):
        """恢复前核验已登记的部分基线，避免在身份冲突后追加预测。"""
        from .forward import _protocol
        from .models import Forecast, Method

        methods = {m["method_id"]: Method.model_validate(m) for m in self.ledger.records("methods")}
        method = methods[cycle["frequency_method_id"]]
        if method.name != "pooled_recent_up_frequency" or method.files.get(
            "protocol.json"
        ) != _protocol(list(self.funds), self.settings.lookback_dates):
            raise ValueError("周期频率方法身份无效")

        predictions = [
            Forecast.model_validate(p)
            for p in self.ledger.records("predictions")
            if p["mode"] == "forward"
            and p["method_id"] == cycle["frequency_method_id"]
            and p["target_nav_date"] == cycle["target_nav_date"]
        ]
        funds = [p.fund_code for p in predictions]
        if (
            len(funds) != len(set(funds))
            or not set(funds) <= set(self.funds)
            or any(
                str(p.base_nav_date) != cycle["base_nav_date"]
                or p.data_snapshot_sha256 != digest
                or p.deadline != datetime.fromisoformat(cycle["deadline"])
                or p.information_cutoff != datetime.fromisoformat(cycle["information_cutoff"])
                or p.late
                for p in predictions
            )
        ):
            raise ValueError("已有部分基线预测与冻结周期不一致")
        self.ledger.validate_forecast_dependencies(predictions)
        return predictions

    def _archive_incomplete_cycle(self, cycle, payload, target):
        """归档已过截止的未完成周期；重试时核对原字节。"""
        if "snapshot_sha256" not in cycle:
            raise ValueError("未完成周期缺少快照哈希")
        old_target = date.fromisoformat(cycle["target_nav_date"])
        old_base = date.fromisoformat(cycle["base_nav_date"])
        deadline = datetime.fromisoformat(cycle["deadline"])
        cutoff = datetime.fromisoformat(cycle["information_cutoff"])
        generated = datetime.fromisoformat(cycle["generated_at"])
        if (
            old_target >= target
            or old_base >= old_target
            or deadline.tzinfo is None
            or cutoff.tzinfo is None
            or generated.tzinfo is None
            or cutoff > deadline
            or self.clock() <= deadline
            or not isinstance(cycle["bootstrap"], bool)
        ):
            raise ValueError("未完成周期尚未过期或冻结上下文无效")
        path, _ = self._cycle_history_with_legacy_location(cycle)
        saved = self._check_partial_baseline(cycle, sha256(path.read_bytes()).hexdigest())
        if (self.root / "applications" / f"{old_target}.json").exists():
            raise ValueError("基线未完成周期存在舆情应用记录")
        try:
            registration = self._cycle_registry_gate(cycle)
        except CycleRegistrationError as exc:
            registration = {"status": "unknown", "error": str(exc)}
        if registration["status"] == "complete":
            self._record_strategy_intents("frequency", saved, old_target, deadline)
        archive = self.root / "cycles" / f"{old_target}.json"
        archive.parent.mkdir(parents=True, exist_ok=True)
        try:
            with archive.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError:
            if archive.read_bytes() != payload:
                raise ValueError("已有周期归档与冻结原字节不一致")
        return {
            "path": str(archive.relative_to(self.root)),
            "sha256": sha256(payload).hexdigest(),
            "deadline": cycle["deadline"],
            "archived_at": self.clock().isoformat(),
            "reason": "baseline_preparation_expired",
            "registry": registration,
        }

    def _recover_preparing_intents(self):
        """核验当前周期并恢复已认证准备周期的建议，不创建预测或订单。"""
        path = self.root / "cycle-latest.json"
        if not path.exists():
            return
        try:
            cycle = json.loads(path.read_bytes())
            required = (
                "generated_at",
                "base_nav_date",
                "target_nav_date",
                "snapshot",
                "deadline",
                "frequency_method_id",
            )
            if not isinstance(cycle, dict) or any(
                not isinstance(cycle.get(key), str) or not cycle[key].strip() for key in required
            ):
                raise CycleRegistrationError("周期必要字段缺失或无效")
            if date.fromisoformat(cycle["base_nav_date"]) >= date.fromisoformat(
                cycle["target_nav_date"]
            ):
                raise CycleRegistrationError("周期目标日期无效")
            _instant(cycle["generated_at"])
            _instant(cycle["deadline"])
            baseline_status = cycle.get("baseline_status", "ready")
            if baseline_status not in ("preparing", "ready"):
                raise CycleRegistrationError("周期基线状态无效")
            registration = self._cycle_registry_gate(cycle)
            snapshot, _ = self._cycle_history_with_legacy_location(cycle)
            digest = sha256(snapshot.read_bytes()).hexdigest()
            if baseline_status == "ready":
                self._baseline_predictions(cycle, digest)
                return
            if (self.root / "applications" / f"{cycle['target_nav_date']}.json").exists():
                raise CycleRegistrationError("基线准备中存在舆情应用记录")
            if registration["status"] == "legacy_unverified":
                return
            predictions = self._check_partial_baseline(cycle, digest)
            self._record_strategy_intents(
                "frequency",
                predictions,
                date.fromisoformat(cycle["target_nav_date"]),
                datetime.fromisoformat(cycle["deadline"]),
            )
        except CycleRegistrationError:
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise CycleRegistrationError(str(exc)) from exc

    def _cycle_status(self):
        """从冻结周期及应用记录计算报告状态，身份异常保留为 unknown。"""
        path = self.root / "cycle-latest.json"
        if not path.exists():
            return None
        status = {"sentiment_status": "unknown", "application": None, "error": None}
        try:
            cycle = json.loads(path.read_bytes())
            for key in (
                "generated_at",
                "base_nav_date",
                "target_nav_date",
                "snapshot",
                "deadline",
                "frequency_method_id",
            ):
                status[key] = cycle[key]
            status["baseline_status"] = cycle.get("baseline_status", "ready")
            if status["baseline_status"] not in ("preparing", "ready"):
                raise ValueError("周期基线状态无效")
            snapshot, _ = self._cycle_history_with_legacy_location(cycle)
            digest = sha256(snapshot.read_bytes()).hexdigest()
            status["snapshot_sha256"] = digest
            status["registry"] = self._cycle_registry_gate(cycle)
            application = self.root / "applications" / f"{cycle['target_nav_date']}.json"
            if status["baseline_status"] == "preparing":
                if application.exists():
                    raise ValueError("基线准备中存在舆情应用记录")
                status["sentiment_status"] = "baseline_preparing"
                return status
            self._baseline_predictions(cycle, digest)
            if not application.exists():
                status["sentiment_status"] = "awaiting_codex_forecasts"
                return status
            app = json.loads(application.read_bytes())
            if app.get("schema_version") == 2:
                status.update(self._partial_application_status(cycle, digest, app))
                return status
            if (
                app.get("status") not in ("planned", "applied")
                or app.get("target_nav_date") != cycle["target_nav_date"]
            ):
                raise ValueError("舆情应用记录状态或目标日无效")
            ids = app.get("prediction_ids")
            if (
                not isinstance(ids, list)
                or len(ids) != len(self.funds)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("舆情应用预测身份无效")
            from .models import Forecast, Method

            methods = {
                m["method_id"]: Method.model_validate(m) for m in self.ledger.records("methods")
            }
            if (
                app.get("method_id") not in methods
                or methods[app["method_id"]].name == "pooled_recent_up_frequency"
            ):
                raise ValueError("舆情应用方法身份无效")
            predictions = {
                p["prediction_id"]: Forecast.model_validate(p)
                for p in self.ledger.records("predictions")
            }
            selected = [predictions[i] for i in ids]
            if {p.fund_code for p in selected} != set(self.funds) or any(
                p.method_id != app.get("method_id")
                or p.mode != "forward"
                or str(p.target_nav_date) != cycle["target_nav_date"]
                or str(p.base_nav_date) != cycle["base_nav_date"]
                or p.deadline != datetime.fromisoformat(cycle["deadline"])
                or p.data_snapshot_sha256 != digest
                or p.late
                or not p.evidence_ids
                for p in selected
            ):
                raise ValueError("舆情应用与周期预测身份不一致")
            status["application"] = {"method_id": app["method_id"], "prediction_ids": ids}
            status["sentiment_status"] = app["status"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            status["error"] = str(exc)
        return status

    def _partial_application_status(self, cycle, digest, app):
        """验证逐基金清单并派生各基金状态；任何身份冲突使整个报告未知。"""
        from .models import Forecast, Method

        identity = {
            "schema_version": 2,
            "target_nav_date": cycle["target_nav_date"],
            "base_nav_date": cycle["base_nav_date"],
            "deadline": cycle["deadline"],
            "snapshot_sha256": digest,
        }
        if any(app.get(key) != value for key, value in identity.items()):
            raise ValueError("逐基金申请与周期冻结身份不一致")
        thresholds = self._cycle_strategy_thresholds(cycle)
        if app.get("thresholds") != thresholds:
            raise ValueError("逐基金申请缺少冻结门限或门限不一致")
        methods = {m["method_id"]: Method.model_validate(m) for m in self.ledger.records("methods")}
        method = methods.get(app.get("method_id"))
        if method is None or method.name == "pooled_recent_up_frequency":
            raise ValueError("逐基金申请方法无效")
        items = app.get("funds")
        if not isinstance(items, dict) or not items or set(items) - set(self.funds):
            raise ValueError("逐基金申请基金无效")
        predictions = {
            p["prediction_id"]: Forecast.model_validate(p)
            for p in self.ledger.records("predictions")
        }
        seen = set()
        funds = {}
        for code, item in items.items():
            if not isinstance(item, dict) or set(item) != {"prediction_id", "status", "intent"}:
                raise ValueError("逐基金申请缺少完整冻结建议")
            prediction_id, state = item["prediction_id"], item["status"]
            if not isinstance(prediction_id, str) or prediction_id in seen:
                raise ValueError("逐基金申请预测身份无效")
            seen.add(prediction_id)
            if state not in ("planned", "applied", "expired"):
                raise ValueError("逐基金申请状态无效")
            p = predictions[prediction_id]
            if (
                p.fund_code != code
                or p.method_id != app["method_id"]
                or p.mode != "forward"
                or str(p.target_nav_date) != cycle["target_nav_date"]
                or str(p.base_nav_date) != cycle["base_nav_date"]
                or p.deadline != datetime.fromisoformat(cycle["deadline"])
                or p.data_snapshot_sha256 != digest
                or p.late
                or not p.evidence_ids
            ):
                raise ValueError("逐基金申请与预测身份不一致")
            expected = self._partial_intent(p, cycle, thresholds)
            if item["intent"] != expected:
                raise ValueError("逐基金申请与冻结建议不一致")
            if (
                state in ("applied", "expired")
                and self._partial_advice_outcome(expected, missing_expired=state == "expired")
                != state
            ):
                raise ValueError("逐基金申请与建议结果不一致")
            funds[code] = {"prediction_id": prediction_id, "status": state}
        for code in self.funds:
            funds.setdefault(code, {"prediction_id": None, "status": "missing"})
        complete = all(item["status"] == "applied" for item in funds.values())
        return {
            "sentiment_status": "applied" if complete else "partial",
            "application": {"method_id": app["method_id"], "funds": funds},
        }

    def _cycle_strategy_thresholds(self, cycle):
        """使用周期及账户已保存策略；旧周期使用账户最初冻结的政策。"""
        from .paired_action_rules import nav_intent

        with closing(self.paper._connect()) as db:
            policy = self.paper._load(db, "sentiment")["policy"]
        frozen = {key: policy[key] for key in ("buy_threshold", "sell_threshold")}
        nav_intent(0.5, **frozen)
        if "strategy_thresholds" in cycle and cycle["strategy_thresholds"] != frozen:
            raise ValueError("周期门限与账户冻结政策不一致")
        return frozen

    @staticmethod
    def _partial_intent(prediction, cycle, thresholds):
        """根据冻结预测、周期和阈值构造唯一的标准化建议。"""
        from .paired_action_rules import nav_intent
        from .paper import AdviceIntent

        return AdviceIntent.model_validate(
            dict(
                request_id=f"sentiment:{prediction.fund_code}:{cycle['target_nav_date']}",
                fund_code=prediction.fund_code,
                prediction_id=prediction.prediction_id,
                execution_date=cycle["target_nav_date"],
                deadline=cycle["deadline"],
                probability=float(prediction.p_up),
                action=nav_intent(prediction.p_up, **thresholds),
            )
        ).model_dump(mode="json")

    def cycle(self, *, fetch=True, bootstrap=False):
        """晚间基线预测与模拟指令；舆情判断由Codex另行登记后apply。"""
        if not self.settings.enabled:
            raise ValueError("前向配置尚未启用")
        with self.lock:
            self._shadow_error = None
            self._daily_errors = []
            self.initialize()
            try:
                base, target = valuation_dates(self.settings, self.clock())
                if base != self.clock().astimezone(SHANGHAI).date():
                    raise ValueError("非共同基金开放日，只能刷新已有账户与预测结果")
                deadline = self._deadline(bootstrap=bootstrap)
                cycle_path = self.root / "cycle-latest.json"
                previous_bytes = cycle_path.read_bytes() if cycle_path.exists() else None
                previous = json.loads(previous_bytes) if previous_bytes is not None else None
                if previous is not None and (
                    not isinstance(previous, dict)
                    or previous.get("baseline_status", "ready") not in ("ready", "preparing")
                ):
                    raise ValueError("已有周期状态无效")
                if previous is not None:
                    required = (
                        "generated_at",
                        "base_nav_date",
                        "target_nav_date",
                        "snapshot",
                        "frequency_method_id",
                        "deadline",
                        "bootstrap",
                    )
                    if any(key not in previous for key in required):
                        raise ValueError("已有周期冻结上下文不完整")
                if previous and previous["target_nav_date"] == str(target):
                    if (
                        previous["base_nav_date"] != str(base)
                        or datetime.fromisoformat(previous["deadline"]) != deadline
                        or previous["bootstrap"] != bootstrap
                    ):
                        raise ValueError("同目标日周期冻结上下文冲突")
                    path, history = self._cycle_history_with_legacy_location(previous)
                    cycle = previous
                    if (
                        previous.get("baseline_status", "ready") == "preparing"
                        and previous.get("registry", {}).get("schema")
                        == "forward_cycle_registry_v2"
                    ):
                        self._sync_preparing_cycle(cycle_path, previous_bytes)
                else:
                    from .forward_cycle_registry import validate_v2_registry

                    try:
                        validate_v2_registry(self.ledger)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                        raise CycleRegistrationError(f"周期登记损坏：{exc}") from exc
                    prior_incomplete = None
                    if previous:
                        if date.fromisoformat(previous["target_nav_date"]) >= target:
                            raise ValueError("已有周期目标日与本轮冲突")
                        if previous.get("baseline_status") == "preparing":
                            prior_incomplete = self._archive_incomplete_cycle(
                                previous, previous_bytes, target
                            )
                        else:
                            if _instant(self.clock()) <= _instant(previous["deadline"]):
                                raise ValueError("已有周期尚未超过截止时间")
                            # 保留损坏的旧清单，避免新周期覆盖尚未核验的登记记录。
                            self._cycle_registry_gate(previous)
                            previous_path, _ = self._cycle_history_with_legacy_location(previous)
                            self._baseline_predictions(
                                previous, sha256(previous_path.read_bytes()).hexdigest()
                            )
                        self._recover_existing_shadow_associations()
                        self._record_expired_shadow_advice(strict=True)
                    path, history = self._fetch() if fetch else self._history()
                    if (
                        history.empty
                        or set(history.fund_code) != set(self.funds)
                        or not history.groupby("fund_code").nav_date.max().eq(base).all()
                        or (history.nav_date >= target).any()
                    ):
                        raise ValueError("最新净值日期或基金范围与本轮不一致")
                    if self.clock() > deadline:
                        raise ValueError("取数完成时已超过固定截止时间，不生成迟到预测或新订单")
                    from .frequency import predict_frequency

                    cutoff = self.clock()
                    predict_frequency(
                        history,
                        lookback_dates=self.settings.lookback_dates,
                        information_cutoff=cutoff,
                    )
                    if self.clock() > deadline:
                        raise ValueError("基线检查完成时已超过固定截止时间")
                    method = register_forward_method(
                        self.ledger,
                        fund_codes=list(self.funds),
                        lookback_dates=self.settings.lookback_dates,
                    )
                    cutoff = self.clock()
                    if cutoff > deadline:
                        raise ValueError("方法登记完成时已超过固定截止时间")
                    path = path.absolute()
                    if path.resolve(strict=True) != path:
                        raise ValueError("周期快照必须使用规范路径")
                    cycle = {
                        "generated_at": self.clock().isoformat(),
                        "target_nav_date": str(target),
                        "base_nav_date": str(base),
                        "snapshot": str(path),
                        "snapshot_sha256": sha256(path.read_bytes()).hexdigest(),
                        "frequency_method_id": method.method_id,
                        "fund_rules": {
                            code: fund.rules.model_dump(mode="json")
                            for code, fund in self.funds.items()
                        },
                        "strategy_thresholds": {
                            "buy_threshold": self.settings.buy_threshold,
                            "sell_threshold": self.settings.sell_threshold,
                        },
                        "deadline": deadline.isoformat(),
                        "bootstrap": bootstrap,
                        "information_cutoff": cutoff.isoformat(),
                        "baseline_status": "preparing",
                        "sentiment_status": "awaiting_codex_forecasts",
                        "shadow_config": dict(
                            enabled=self.settings.shadow_enabled,
                            version=self.settings.shadow_version,
                            buy_amounts=self.settings.shadow_buy_amounts,
                            buy_sources=self.settings.shadow_buy_sources,
                            sell_assumptions=self._freeze_shadow_sell_assumptions(
                                history, target, cutoff
                            ),
                            sell_policies=self.settings.shadow_sell_policies,
                        ),
                    }
                    if prior_incomplete is not None:
                        cycle["previous_incomplete"] = prior_incomplete
                    from .forward_cycle_registry import prepare_cycle_v2
                    from .paired_portfolio_protocol import _digest

                    prepared = prepare_cycle_v2(
                        self.ledger, self.paper, self._cycle_registry_context(cycle)
                    )
                    cycle["registry"] = {
                        "schema": "forward_cycle_registry_v2",
                        "context": prepared["context"],
                        "cycle_id": _digest(prepared["context"]),
                    }
                    self._write_cycle(cycle_path, cycle)
                if self.clock() > deadline:
                    raise ValueError("取数完成时已超过固定截止时间，不生成迟到预测或新订单")
                registration = self._cycle_registry_gate(cycle, register=True)
                if registration["status"] == "legacy_unverified":
                    return self.write_report(history)
                if cycle.get("baseline_status", "ready") == "ready":
                    self._baseline_predictions(cycle, sha256(path.read_bytes()).hexdigest())
                    self._run_shadow(cycle, "frequency", cycle["frequency_method_id"])
                    settlement_failures = self._settle_snapshot_sources(
                        {
                            code: {"path": str(path), "sha256": cycle["snapshot_sha256"]}
                            for code in self.funds
                        },
                        batch_id=f"cycle:{cycle['registry']['cycle_id']}",
                        before_target_date=target,
                    )
                    return self.write_report(
                        history,
                        error=f"本轮基金结算失败：{settlement_failures}"
                        if settlement_failures
                        else None,
                    )
                method = register_forward_method(
                    self.ledger,
                    fund_codes=list(self.funds),
                    lookback_dates=self.settings.lookback_dates,
                )
                if method.method_id != cycle["frequency_method_id"]:
                    raise ValueError("周期频率方法与当前配置不一致")
                cutoff = datetime.fromisoformat(
                    cycle.get("information_cutoff", cycle["generated_at"])
                )
                digest = sha256(path.read_bytes()).hexdigest()
                self._check_partial_baseline(cycle, digest)
                try:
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
                        reject_late=True,
                    )
                except Exception as exc:
                    try:
                        self._cycle_registry_gate(cycle)
                        saved = self._check_partial_baseline(cycle, digest)
                        self._record_strategy_intents("frequency", saved, target, deadline)
                    except Exception as recovery_error:
                        exc.add_note(f"保存已形成建议失败：{recovery_error}")
                    raise
                self._cycle_registry_gate(cycle)
                self._record_strategy_intents("frequency", predictions, target, deadline)
                self._baseline_predictions(cycle, digest)
                if self.clock() > deadline:
                    raise ValueError("基线完成时已超过固定截止时间，不生成新订单")
                self._cycle_registry_gate(cycle)
                self.paper.advance(self._paper_history(history))
                self._orders("frequency", predictions, history, target, deadline)
                self._orders("buy_hold", [], history, target, deadline)
                settlement_failures = self._settle_snapshot_sources(
                    {
                        code: {"path": str(path), "sha256": cycle["snapshot_sha256"]}
                        for code in self.funds
                    },
                    batch_id=f"cycle:{cycle['registry']['cycle_id']}",
                    before_target_date=target,
                )
                if cycle.get("baseline_status") == "preparing":
                    cycle = {**cycle, "baseline_status": "ready"}
                    self._write_cycle(cycle_path, cycle)
                self._run_shadow(cycle, "frequency", cycle["frequency_method_id"])
                return self.write_report(
                    history,
                    error=f"本轮基金结算失败：{settlement_failures}"
                    if settlement_failures
                    else None,
                )
            except Exception as exc:
                try:
                    self.write_report(None, error=str(exc))
                except Exception:
                    pass
                raise

    def _record_strategy_intents(
        self, account_id, predictions, target, deadline, *, reject_expired=False, thresholds=None
    ):
        """先持久化所有已形成的策略意图；事务内按真实时钟处理已过截止。"""
        from .paired_action_rules import nav_intent

        known = {p.fund_code: p for p in predictions}
        if len(known) != len(predictions) or set(known) - set(self.funds):
            raise ValueError("策略预测基金重复或不在配置中")
        intents = []
        thresholds = thresholds or {
            "buy_threshold": self.settings.buy_threshold,
            "sell_threshold": self.settings.sell_threshold,
        }
        for code, prediction in known.items():
            action = nav_intent(prediction.p_up, **thresholds)
            intents.append(
                {
                    "request_id": f"{account_id}:{code}:{target}",
                    "fund_code": code,
                    "prediction_id": prediction.prediction_id,
                    "execution_date": str(target),
                    "deadline": deadline.isoformat(),
                    "probability": float(prediction.p_up),
                    "action": action,
                }
            )
        if reject_expired:
            return self.paper.record_advice_batch(account_id, intents, reject_expired=True)
        return self.paper.record_advice_batch(account_id, intents)

    def _orders(
        self,
        account_id,
        predictions,
        history,
        target,
        deadline,
        *,
        only_selected=False,
        thresholds=None,
        proven_advice=None,
        missing_context=None,
    ):
        report = self.paper.report(account_id, self._paper_history(history))
        known = {p.fund_code: p for p in predictions}
        budget = Decimal(str(self.settings.initial_cash)) / len(self.funds)
        if proven_advice is not None:
            advices = proven_advice
        elif account_id == "buy_hold":
            advices = {}
        elif thresholds is None:
            advices = self._record_strategy_intents(account_id, predictions, target, deadline)
        else:
            advices = self._record_strategy_intents(
                account_id, predictions, target, deadline, thresholds=thresholds
            )
        thresholds = thresholds or {
            "buy_threshold": self.settings.buy_threshold,
            "sell_threshold": self.settings.sell_threshold,
        }
        for code, fund in self.funds.items():
            if only_selected and code not in known:
                continue
            if self.clock() > deadline:
                raise ValueError("已超过本轮固定截止时间，不能生成新订单")
            report = self.paper.report(account_id, self._paper_history(history))
            prediction = known.get(code)
            if account_id != "buy_hold" and prediction is None:
                continue
            request = f"{account_id}:{code}:{target}"
            advice = advices.get(request)
            if advice is not None:
                if missing_context is not None:
                    from .sentiment_missing_apply import _advice

                    expected = _advice(missing_context["decision"]["event"]["identity"])
                    if (
                        advice["intent"] != expected
                        or expected["prediction_id"] != prediction.prediction_id
                    ):
                        raise ValueError("缺证回退建议与冻结决策不一致")
                else:
                    from .paired_action_rules import nav_intent

                    if (
                        advice["intent"]["prediction_id"] != prediction.prediction_id
                        or advice["intent"]["fund_code"] != code
                        or advice["intent"]["execution_date"] != str(target)
                        or advice["intent"]["probability"] != prediction.p_up
                        or advice["intent"]["action"] != nav_intent(prediction.p_up, **thresholds)
                    ):
                        raise ValueError("建议与冻结预测及阈值不一致")
            if advice is not None:
                if advice["status"] != "pending":
                    continue
                if proven_advice is not None:
                    if missing_context is None:
                        self._proven_advice_transaction(
                            proven_advice[request]["freeze"], lambda db: None
                        )
                    else:
                        from .sentiment_missing_apply import _transaction

                        _transaction(self, **missing_context, operation=lambda db: None)
                prior_order = self.paper.find_order_by_request(account_id, request)
                if prior_order is not None:
                    if missing_context is None:
                        self.paper.resolve_advice(
                            account_id,
                            request,
                            status="submitted",
                            reason="order_submitted",
                            order_id=prior_order["order_id"],
                        )
                    else:
                        from .sentiment_missing_apply import _transaction

                        _transaction(
                            self,
                            **missing_context,
                            operation=lambda db: self.paper._resolve_advice_tx(
                                db,
                                account_id,
                                request,
                                status="submitted",
                                reason="order_submitted",
                                order_id=prior_order["order_id"],
                            ),
                        )
                    continue

            def blocked(reason):
                if advice is not None:
                    self.paper.resolve_advice(account_id, request, status="blocked", reason=reason)

            orders = [o for o in report["orders"] if o["fund_code"] == code]
            if account_id == "buy_hold" and orders:
                continue
            if any(o["status"] not in ("confirmed", "paid") for o in orders):
                blocked("pending_order")
                continue
            if any(o["execution_date"] == str(target) for o in orders):
                blocked("already_ordered")
                continue
            position = next((p for p in report["positions"] if p["fund_code"] == code), None)
            units = Decimal(position["units_exact"]) if position else Decimal(0)
            available = Decimal(position["available_units_exact"]) if position else Decimal(0)
            p = 1 if account_id == "buy_hold" else prediction.p_up
            kwargs = {
                "account_id": account_id,
                "request_id": request,
                "fund_code": code,
                "execution_date": target,
                "rules": fund.rules,
                "prediction_id": prediction.prediction_id if prediction else None,
            }

            def submit(**order_args):
                try:
                    if proven_advice is None:
                        order = self.paper.submit_order(**kwargs, **order_args)
                    else:

                        def operation(db):
                            order = self.paper._submit_order_tx(db, **kwargs, **order_args)
                            if missing_context is not None and advice is not None:
                                self.paper._resolve_advice_tx(
                                    db,
                                    account_id,
                                    request,
                                    status="submitted",
                                    reason="order_submitted",
                                    order_id=order["order_id"],
                                )
                            return order

                        if missing_context is None:
                            order = self._proven_advice_transaction(
                                proven_advice[request]["freeze"], operation
                            )
                        else:
                            from .sentiment_missing_apply import _transaction

                            order = _transaction(self, **missing_context, operation=operation)
                except ValueError as exc:
                    reasons = {
                        "fund is closed to this transaction": "transaction_closed",
                        "fund has a pending order": "pending_order",
                        "insufficient cash": "insufficient_cash",
                        "insufficient confirmed units": "no_available_units",
                        "advice deadline has passed": "deadline_expired",
                    }
                    if advice is None or str(exc) not in reasons:
                        raise
                    blocked(reasons[str(exc)])
                    return
                if advice is not None and missing_context is None:
                    self.paper.resolve_advice(
                        account_id,
                        request,
                        status="submitted",
                        reason="order_submitted",
                        order_id=order["order_id"],
                    )

            action = (
                advice["intent"]["action"]
                if advice is not None
                else "buy"
                if p >= thresholds["buy_threshold"]
                else "sell"
                if p <= thresholds["sell_threshold"]
                else "hold"
            )
            if action == "buy" and units == 0:
                cash = min(budget, Decimal(str(report["cash"]))).quantize(Decimal("0.01"))
                if cash >= 1:
                    if self.clock() > deadline:
                        raise ValueError("已超过本轮固定截止时间，不能生成新订单")
                    submit(side="buy", amount=str(cash))
                else:
                    blocked("insufficient_cash")
            elif action == "sell" and available > 0:
                if self.clock() > deadline:
                    raise ValueError("已超过本轮固定截止时间，不能生成新订单")
                submit(side="sell", units=str(available))
            elif advice is not None:
                action = advice["intent"]["action"]
                if action == "hold":
                    reason = (
                        "missing_evidence_policy_hold"
                        if missing_context is not None
                        and missing_context["decision"]["event"]["identity"]["mode"] == "hold"
                        else "within_threshold"
                    )
                    self.paper.resolve_advice(account_id, request, status="hold", reason=reason)
                else:
                    blocked("already_holding" if action == "buy" else "no_available_units")

    def _freeze_sentiment_advice(self, cycle, prediction, expected_intent):
        """为当前预测找到唯一完整意图，并在首次账户操作前冻结建议。"""
        from . import sentiment_advice_freeze as freezes
        from . import sentiment_forecast_intent as forecasts
        from .models import ForecastInput

        with self.ledger.lock:
            events, _ = forecasts._rows(self.ledger, _instant(self.clock()))
            request = prediction.model_dump(include=set(ForecastInput.model_fields), mode="json")
            candidates = [
                event["intent_id"]
                for event in events.values()
                if event["cycle_id"] == cycle["registry"]["cycle_id"]
                and event["request"] == request
            ]
            if len(candidates) != 1:
                raise ValueError("该基金缺少唯一完整预测冻结意图")
            frozen = freezes.freeze_advice(
                self.ledger,
                self.paper,
                forecast_intent_id=candidates[0],
                prediction_id=prediction.prediction_id,
                advice=expected_intent,
            )
            if (
                frozen.get("status") != "complete"
                or frozen.get("provisional_execution_eligibility")
                != "provisional_under_controlled_clock"
                or frozen.get("advice").model_dump(mode="json") != expected_intent
            ):
                raise ValueError("建议冻结尚未完成或不满足本机模拟条件")
            return frozen

    def _proven_advice_transaction(self, frozen, operation):
        """在账户写事务内重验周期账户、建议身份与当前截止时间。"""
        from . import forward_cycle_registry as cycles
        from . import sentiment_advice_freeze as freezes

        freeze_id = frozen["event"]["freeze_id"]
        with self.ledger.lock:
            current = freezes.read_advice_freeze(self.ledger, self.paper, freeze_id)
            if (
                current.get("provisional_execution_eligibility")
                != "provisional_under_controlled_clock"
                or current.get("event") != frozen["event"]
                or current.get("completion_receipt") != frozen["completion_receipt"]
            ):
                raise ValueError("建议冻结或本机模拟条件已改变")
            cycle = cycles.read_cycle(self.ledger, current["event"]["cycle_id"])
            with closing(self.paper._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                now = _instant(self.clock())
                if now > _instant(current["advice"].deadline) or now <= _instant(
                    current["completion_receipt"]["observed_at"]
                ):
                    raise ValueError("建议冻结时序或执行截止时间无效")
                guard = cycle["event"]["guard"]
                if cycles._paper_guard(self.paper, db) != guard:
                    raise ValueError("周期账户数据库身份已改变")
                cycles._verify_v2_accounts(
                    self.ledger, self.paper, db, cycles._cycle_context(cycle["context"]), guard
                )
                cycles._validate_requests_orders(db, self.paper, guard["account_ids"])
                if (
                    freezes._account_identity(self.paper, db, cycle)
                    != current["event"]["account_identity"]
                ):
                    raise ValueError("建议冻结账户身份已改变")
                result = operation(db)
                if _instant(self.clock()) > _instant(current["advice"].deadline):
                    raise ValueError("建议执行事务已超过截止时间")
                db.commit()
                return result

    def apply_sentiment(self, method_id, fund_code=None):
        """只消费已存的完整、准时前向预测，不用基线冒充缺失的舆情判断。"""
        if not self.settings.enabled:
            raise ValueError("前向配置尚未启用")
        with self.lock:
            self._shadow_error = None
            self._daily_errors = []
            try:
                if fund_code is not None:
                    return self._apply_sentiment_one(method_id, fund_code)
                cycle = json.loads((self.root / "cycle-latest.json").read_bytes())
                if cycle.get("registry", {}).get("schema") != "forward_cycle_registry_v2":
                    return self._legacy_application_report(cycle, method_id, None)
                errors = []
                result = None
                for code in self.funds:
                    try:
                        result = self._apply_sentiment_one(method_id, code)
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        errors.append(f"{code}: {exc}")
                if errors:
                    raise ValueError("逐基金申请未完成：" + "; ".join(errors))
                return result
            except Exception as exc:
                try:
                    self.write_report(None, error=str(exc))
                except Exception:
                    pass
                raise

    def _partial_advice_outcome(self, expected_intent, *, missing_expired=False):
        """按持久化建议和订单核验申请结果，迟到拦截保留为 expired。"""
        request = expected_intent["request_id"]
        with closing(self.paper._connect()) as db:
            state = self.paper._load(db, "sentiment")
        matches = [a for a in state.get("advices", []) if a["intent"]["request_id"] == request]
        if len(matches) != 1:
            if not matches and missing_expired:
                return "expired"
            raise ValueError("申请建议缺失或身份不唯一")
        advice = matches[0]
        intent = advice["intent"]
        if intent != expected_intent:
            raise ValueError("申请与建议冻结身份不一致")
        status, result = advice.get("status"), advice.get("result")
        if (
            status not in ("submitted", "hold", "blocked")
            or not isinstance(result, dict)
            or result.get("status") != status
            or not isinstance(result.get("reason"), str)
            or not result["reason"]
        ):
            raise ValueError("建议结果尚未完成或无法核验")
        if status == "submitted":
            order = self.paper.find_order_by_request("sentiment", request)
            if (
                order is None
                or order["order_id"] != result.get("order_id")
                or order["fund_code"] != expected_intent["fund_code"]
                or order["prediction_id"] != expected_intent["prediction_id"]
                or order["execution_date"] != expected_intent["execution_date"]
                or order["side"] != intent["action"]
            ):
                raise ValueError("建议与已提交订单不一致")
        elif result.get("order_id") is not None:
            raise ValueError("未提交建议不能关联订单")
        return (
            "expired"
            if status == "blocked" and result["reason"] == "deadline_expired"
            else "applied"
        )

    def _legacy_application_report(self, cycle, method_id, fund_code):
        """旧周期仅展示已应用的申请，不恢复或创建建议、订单和影子场景。"""
        path = self.root / "applications" / f"{cycle['target_nav_date']}.json"
        if not path.exists():
            raise CycleRegistrationError("旧周期未认证，不能生成新申请")
        application = json.loads(path.read_bytes())
        if application.get("method_id") != method_id:
            raise CycleRegistrationError("旧周期申请方法不一致")
        status = self._cycle_status()
        if status is None or status.get("error"):
            raise CycleRegistrationError("旧周期申请身份无法核验")
        if application.get("schema_version") == 2:
            funds = status.get("application", {}).get("funds", {})
            selected = [fund_code] if fund_code is not None else list(self.funds)
            if any(funds.get(code, {}).get("status") != "applied" for code in selected):
                raise CycleRegistrationError("旧周期未认证，不能生成新申请")
        elif application.get("status") != "applied" or status.get("sentiment_status") != "applied":
            raise CycleRegistrationError("旧周期未认证，不能生成新申请")
        return self.write_report(None)

    def _apply_sentiment_one(self, method_id, fund_code):
        """持周期锁处理单基金预测；创建新建议前核对策略占位，原订单沿用原请求恢复。"""
        from .context_adjustment import validate_adjustment
        from .main_strategy_cli_interlock import require_legacy_cli_clear
        from .models import Forecast, Method

        if fund_code not in self.funds:
            raise ValueError("基金不在配置中")
        cycle = json.loads((self.root / "cycle-latest.json").read_bytes())
        if cycle.get("baseline_status", "ready") != "ready":
            raise ValueError("周期基线尚未准备完成")
        registration = self._cycle_registry_gate(cycle)
        if (
            registration["status"] == "legacy_unverified"
            or cycle.get("registry", {}).get("schema") != "forward_cycle_registry_v2"
        ):
            return self._legacy_application_report(cycle, method_id, fund_code)
        self.initialize()
        deadline = datetime.fromisoformat(cycle["deadline"])
        target = date.fromisoformat(cycle["target_nav_date"])
        snapshot, history = self._cycle_history_with_legacy_location(cycle)
        digest = sha256(snapshot.read_bytes()).hexdigest()
        baselines = self._baseline_predictions(cycle, digest)
        methods = {m["method_id"]: Method.model_validate(m) for m in self.ledger.records("methods")}
        if method_id not in methods or methods[method_id].name == "pooled_recent_up_frequency":
            raise ValueError("需要明确的Codex舆情预测方法")
        path = self.root / "applications" / f"{target}.json"
        app = json.loads(path.read_bytes()) if path.exists() else None
        if app is not None:
            if app.get("schema_version") != 2:
                raise ValueError("该目标日已有全量舆情申请，不能改用逐基金申请")
            self._partial_application_status(cycle, digest, app)
            if app["method_id"] != method_id:
                raise ValueError("该目标日已有其它舆情方法应用")
        predictions = [
            Forecast.model_validate(p)
            for p in self.ledger.records("predictions")
            if p["mode"] == "forward"
            and p["method_id"] == method_id
            and p["target_nav_date"] == str(target)
            and p["fund_code"] == fund_code
        ]
        if len(predictions) != 1:
            raise ValueError("该基金舆情预测缺失或不唯一")
        p = predictions[0]
        if (
            str(p.base_nav_date) != cycle["base_nav_date"]
            or p.deadline != deadline
            or p.late
            or not p.evidence_ids
            or p.data_snapshot_sha256 != digest
        ):
            raise ValueError("该基金预测与周期或证据不一致")
        self.ledger.validate_forecast_dependencies([p])
        validate_adjustment(p, methods=methods, baselines=baselines)
        thresholds = self._cycle_strategy_thresholds(cycle)
        expected_intent = self._partial_intent(p, cycle, thresholds)
        item = app["funds"].get(fund_code) if app else None
        if item and (item["prediction_id"] != p.prediction_id or item["intent"] != expected_intent):
            raise ValueError("该基金已有不同预测申请")
        if self.clock() > deadline:
            if item is None:
                raise ValueError("已超过本轮固定截止时间，不能生成新申请")
            if item["status"] == "planned":
                self.paper.reconcile_advice("sentiment", expected_intent)
                item["status"] = self._partial_advice_outcome(expected_intent, missing_expired=True)
                atomic_json(path, app)
            return self.write_report(history)
        if item is not None and item["status"] == "planned":
            # 历史申请可能已提交订单，恢复其结果无需创建新的建议或订单。
            existing = self.paper.find_order_by_request("sentiment", expected_intent["request_id"])
            if existing is not None:
                self.paper.reconcile_advice("sentiment", expected_intent)
                item["status"] = self._partial_advice_outcome(expected_intent)
                atomic_json(path, app)
        if item is not None and item["status"] == "applied":
            self._run_shadow(cycle, "sentiment", method_id, fund_code=fund_code)
            return self.write_report(history)
        if item is not None and item["status"] == "expired":
            raise ValueError("该基金申请已经过期")
        require_legacy_cli_clear(self, target_date=str(target), fund_codes=[fund_code])
        frozen = self._freeze_sentiment_advice(cycle, p, expected_intent)
        if app is None:
            app = dict(
                schema_version=2,
                target_nav_date=str(target),
                base_nav_date=cycle["base_nav_date"],
                deadline=cycle["deadline"],
                snapshot_sha256=digest,
                method_id=method_id,
                thresholds=thresholds,
                funds={},
            )
        if item is None:
            item = {
                "prediction_id": p.prediction_id,
                "status": "planned",
                "intent": expected_intent,
            }
            app["funds"][fund_code] = item
            atomic_json(path, app)
        if item["status"] == "planned":
            recorded = self._proven_advice_transaction(
                frozen,
                lambda db: self.paper._record_advice_batch_tx(db, "sentiment", [expected_intent]),
            )
            proven = {request: {**value, "freeze": frozen} for request, value in recorded.items()}
            if self.clock() > deadline:
                raise ValueError("已超过本轮固定截止时间，不能生成新订单")
            self._orders(
                "sentiment",
                [p],
                history,
                target,
                deadline,
                only_selected=True,
                thresholds=thresholds,
                proven_advice=proven,
            )
            item["status"] = self._partial_advice_outcome(expected_intent)
            atomic_json(path, app)
        self._run_shadow(cycle, "sentiment", method_id, fund_code=fund_code)
        return self.write_report(history)

    def _freeze_shadow_sell_assumptions(self, history, target, cutoff):
        """用冻结行情生成显式假设；来源、份额及费率持有天数均可追溯。"""
        output = {}
        for code, assumption in self.settings.shadow_sell_assumptions.items():
            try:
                nav = assumption["nav_observation"]
                stamp = pd.Timestamp(nav["observed_at"])
                if stamp.tzinfo is None:
                    continue
                observed = stamp.to_pydatetime()
                day = date.fromisoformat(str(nav["nav_date"]))
                if (
                    nav["fund_code"] != code
                    or day != cutoff.astimezone(SHANGHAI).date()
                    or observed > cutoff
                    or observed < _close(day)
                ):
                    continue
                matches = history[(history.fund_code == code) & (history.nav_date == day)]
                if len(matches) != 1:
                    continue
                row = matches.iloc[0]
                if (
                    pd.Timestamp(row.observed_at).to_pydatetime() != observed
                    or row.source != assumption["nav_source"]
                    or not isinstance(row.source, str)
                    or not row.source.strip()
                    or Decimal(str(row.unit_nav)) != Decimal(str(nav["nav"]))
                ):
                    continue
                output[code] = assumption
            except (KeyError, TypeError, ValueError, ArithmeticError):
                continue
        for code, policy in self.settings.shadow_sell_policies.items():
            try:
                rows = history[
                    (history.fund_code == code)
                    & (history.nav_date <= cutoff.astimezone(SHANGHAI).date())
                    & (history.observed_at <= cutoff)
                ]
                if rows.empty:
                    continue
                row = rows.sort_values("nav_date").iloc[-1]
                observed = pd.Timestamp(row.observed_at).to_pydatetime()
                if (
                    row.nav_date != cutoff.astimezone(SHANGHAI).date()
                    or observed < _close(row.nav_date)
                    or row.source != policy["nav_source"]
                ):
                    continue
                rules = self.funds[code].rules
                sell_confirm = _offset(target, rules.confirmation_sessions, rules)
                confirmed = sell_confirm - timedelta(days=policy["holding_days"])
                if confirmed > cutoff.astimezone(SHANGHAI).date():
                    continue
                units = Decimal(str(policy["units"]))
                nav = Decimal(str(row.unit_nav))
                if not units.is_finite() or units <= 0 or not nav.is_finite() or nav <= 0:
                    continue
                with localcontext(ALLOCATION_CONTEXT):
                    cost = units * nav
                output[code] = dict(
                    units=str(units),
                    cost=str(cost),
                    confirm_date=confirmed.isoformat(),
                    available_date=confirmed.isoformat(),
                    nav_observation=dict(
                        fund_code=code,
                        nav_date=row.nav_date.isoformat(),
                        nav=str(nav),
                        observed_at=observed.isoformat(),
                    ),
                    nav_source=row.source,
                )
            except (KeyError, TypeError, ValueError, ArithmeticError):
                continue
        return output

    def _record_shadow_error(self, exc):
        """记录当前影子错误并尽力追加本地异常事件。"""
        self._shadow_error = f"{type(exc).__name__}: {exc}"
        path = self.root / "shadow.sqlite3"
        if path.is_file():
            try:
                with closing(sqlite3.connect(path, isolation_level=None)) as db:
                    db.execute("BEGIN IMMEDIATE")
                    marker = db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone()
                    if marker != ("shadow-v1",):
                        db.rollback()
                        return
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS shadow_live_events (id TEXT, status TEXT, detail TEXT, recorded_at TEXT)"
                    )
                    db.execute(
                        "INSERT INTO shadow_live_events VALUES (?, ?, ?, ?)",
                        ("session", "error", self._shadow_error, self.clock().isoformat()),
                    )
                    db.commit()
            except sqlite3.Error:
                pass

    def _run_shadow(
        self, cycle, account_id, method_id, *, fund_code=None, missing_decision_id=None
    ):
        """仅在冻结周期及有效截止内尝试各建议，逐项持久化异常。"""
        config = cycle.get("shadow_config", {})
        if not config.get("enabled") or self.clock() > datetime.fromisoformat(cycle["deadline"]):
            return
        from .shadow import ShadowStore, scenario_identity
        from .shadow_advice import prepare

        try:
            store = ShadowStore(self.root / "shadow.sqlite3", clock=self.clock)
            with closing(self.paper._connect()) as db:
                state = self.paper._load(db, account_id)
        except Exception as exc:
            self._record_shadow_error(exc)
            return
        selected = [
            a["intent"]
            for a in state.get("advices", [])
            if a["intent"]["execution_date"] == cycle["target_nav_date"]
            and (fund_code is None or a["intent"]["fund_code"] == fund_code)
        ]
        for intent in selected:
            code = intent["fund_code"]
            try:
                identity = scenario_identity(account_id, intent["request_id"], config["version"])
            except Exception as exc:
                self._record_shadow_error(exc)
                continue
            try:
                result = prepare(
                    store,
                    intent=intent,
                    strategy_account=account_id,
                    method_id=method_id,
                    snapshot_path=cycle["snapshot"],
                    snapshot_sha256=cycle["snapshot_sha256"],
                    rules=cycle.get("fund_rules", {}).get(code, self.funds[code].rules),
                    scenario_version=config["version"],
                    buy_amount=config["buy_amounts"].get(code),
                    sell_assumption=config["sell_assumptions"].get(code),
                    live_session=self,
                    **(
                        {"missing_decision_id": missing_decision_id}
                        if missing_decision_id is not None
                        else {}
                    ),
                )
                status, detail = result["status"], result["detail"]
            except Exception as exc:
                status, detail = "error", f"{type(exc).__name__}: {exc}"
            try:
                with closing(sqlite3.connect(store.path)) as db:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS shadow_live_events (id TEXT, status TEXT, detail TEXT, recorded_at TEXT)"
                    )
                    db.execute(
                        "INSERT INTO shadow_live_events VALUES (?, ?, ?, ?)",
                        (identity, status, detail, self.clock().isoformat()),
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS shadow_live_status (id TEXT PRIMARY KEY, account_id TEXT, fund_code TEXT, status TEXT, detail TEXT, updated_at TEXT, frozen_config TEXT)"
                    )
                    db.execute(
                        """INSERT INTO shadow_live_status VALUES (?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(id) DO UPDATE SET
                       status=CASE WHEN shadow_live_status.status='submitted' THEN shadow_live_status.status ELSE excluded.status END,
                       detail=CASE WHEN shadow_live_status.status='submitted' THEN shadow_live_status.detail ELSE excluded.detail END,
                       updated_at=excluded.updated_at""",
                        (
                            identity,
                            account_id,
                            code,
                            status,
                            detail,
                            self.clock().isoformat(),
                            json.dumps(config, ensure_ascii=False, sort_keys=True),
                        ),
                    )
                    db.commit()
            except Exception as exc:
                self._record_shadow_error(exc)

    def _recover_existing_shadow_associations(self):
        """只恢复已有订单对应的已验证建议，不创建新订单。"""
        path = self.root / "shadow.sqlite3"
        if not path.is_file():
            return
        try:
            from .shadow import ShadowStore
            from .shadow_advice import prepare

            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                tables = {
                    r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                if not {"shadow_advice", "requests"} <= tables:
                    return
                payloads = [
                    json.loads(row[0])
                    for row in db.execute(
                        "SELECT a.payload FROM shadow_advice a JOIN requests r ON r.account=a.id AND r.request=a.id"
                    )
                ]
            store = ShadowStore(path, clock=self.clock)
            for payload in payloads:
                try:
                    prepare(store, **payload, live_session=self)
                except Exception as exc:
                    self._record_shadow_error(exc)
        except Exception as exc:
            self._record_shadow_error(exc)

    def _record_expired_shadow_advice(self, *, strict=False):
        """为当前冻结周期的截止后建议留存诊断，不提交订单或创建场景。"""
        import stat

        from .shadow import scenario_identity

        try:
            cycle_path = self.root / "cycle-latest.json"
            if not cycle_path.is_file():
                if strict:
                    raise ValueError("冻结周期不存在")
                return
            cycle_bytes = cycle_path.read_bytes()
            cycle = json.loads(cycle_bytes)
            deadline = _instant(cycle["deadline"])
            if _instant(self.clock()) <= deadline:
                if strict:
                    raise ValueError("已有周期尚未超过截止时间")
                return
            config = cycle.get("shadow_config")
            # 最初的八字段周期早于影子配置和周期登记。仅在按原账户核对
            # 确实没有需追踪的买卖建议时，允许从这种旧周期过渡。
            legacy = set(cycle) == {
                "generated_at",
                "target_nav_date",
                "base_nav_date",
                "snapshot",
                "frequency_method_id",
                "deadline",
                "bootstrap",
                "sentiment_status",
            }
            if legacy and strict:
                self._cycle_registry_gate(cycle)
            elif not isinstance(config, dict) or type(config.get("enabled")) is not bool:
                if strict:
                    raise ValueError("冻结周期影子配置无法核验")
                return
            if not legacy and not config["enabled"]:
                return
            target = cycle["target_nav_date"]
            intents = []
            with closing(self.paper._connect()) as db:
                for account in ("frequency", "sentiment"):
                    state = self.paper._load(db, account)
                    for advice in state.get("advices", []):
                        intent = advice["intent"]
                        if (
                            intent["action"] in ("buy", "sell")
                            and intent["execution_date"] == target
                            and (legacy or _instant(intent["deadline"]) == deadline)
                        ):
                            intents.append((account, intent))
            if not intents:
                return
            if legacy:
                raise ValueError("旧周期含有买卖建议，冻结周期影子配置无法核验")
            from .paired_portfolio_protocol import _sync_ledger_directory

            diagnostic = dict(
                cycle_sha256=sha256(cycle_bytes).hexdigest(),
                frozen_config=config,
                intents=[
                    dict(account_id=account, intent=intent, status="unknown")
                    for account, intent in intents
                ],
                reason="shadow_database_unavailable",
            )
            with self.ledger.lock:
                records = self.ledger._read("shadow_missing_diagnostics")
                matches = [
                    r for r in records if r.get("cycle_sha256") == diagnostic["cycle_sha256"]
                ]
                if len(matches) > 1 or (matches and matches[0] != diagnostic):
                    raise ValueError("shadow missing diagnostic conflict")
                shadow_path = self.root / "shadow.sqlite3"
                try:
                    expected_file = os.lstat(shadow_path)
                except FileNotFoundError:
                    expected_file = None
                if matches or expected_file is None:
                    if not matches:
                        self.ledger._append("shadow_missing_diagnostics", diagnostic)
                    diagnostic_path = self.ledger.root / "shadow_missing_diagnostics.jsonl"
                    fd = os.open(diagnostic_path, os.O_RDONLY | os.O_NOFOLLOW)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    _sync_ledger_directory(self.ledger)
                    return
            shadow_path = self.root / "shadow.sqlite3"
            if not hasattr(os, "O_NOFOLLOW") or not stat.S_ISREG(expected_file.st_mode):
                raise ValueError("existing shadow database required")
            fd = os.open(shadow_path, os.O_RDONLY | os.O_NOFOLLOW)
            with (
                closing(os.fdopen(fd, "rb")) as pinned,
                closing(
                    sqlite3.connect(
                        shadow_path.absolute().as_uri() + "?mode=rw", uri=True, isolation_level=None
                    )
                ) as db,
            ):

                def check_file():
                    current = os.lstat(shadow_path)
                    opened = os.fstat(pinned.fileno())

                    def identity(s):
                        return s.st_dev, s.st_ino

                    if (
                        not stat.S_ISREG(current.st_mode)
                        or identity(current) != identity(expected_file)
                        or identity(opened) != identity(expected_file)
                    ):
                        raise ValueError("shadow database identity changed")

                check_file()
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone() != (
                    "shadow-v1",
                ):
                    raise ValueError("dedicated shadow database required")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS shadow_live_status (id TEXT PRIMARY KEY, account_id TEXT, fund_code TEXT, status TEXT, detail TEXT, updated_at TEXT, frozen_config TEXT)"
                )
                tables = {
                    r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                for account, intent in intents:
                    identity = scenario_identity(account, intent["request_id"], config["version"])
                    row = db.execute(
                        "SELECT account_id, fund_code, status, detail, frozen_config FROM shadow_live_status WHERE id=?",
                        (identity,),
                    ).fetchone()
                    prior = None
                    if row:
                        if (
                            row[0] != account
                            or row[1] != intent["fund_code"]
                            or json.loads(row[4]) != config
                        ):
                            raise ValueError("existing shadow status identity conflict")
                        prior = (row[2], row[3])
                    if prior and prior[0] in ("submitted", "expired_unsubmitted", "unknown"):
                        continue
                    saved = (
                        db.execute(
                            "SELECT status, detail FROM shadow_advice WHERE id=?", (identity,)
                        ).fetchone()
                        if "shadow_advice" in tables
                        else None
                    )
                    order = db.execute(
                        "SELECT order_id FROM requests WHERE account=? AND request=?",
                        (identity, identity),
                    ).fetchone()
                    if order:
                        status, detail = "unknown", "existing order requires verified association"
                    elif saved and saved[0] not in (
                        "prepared",
                        "dependency_verification_pending",
                        "failed",
                        "expired",
                        "missing_sell_assumption",
                        "missing_buy_amount",
                        "fund_closed",
                    ):
                        status, detail = "unknown", f"existing advice status: {saved[0]}"
                    else:
                        status = "expired_unsubmitted"
                        previous = saved or prior
                        detail = (
                            f"previous status: {previous[0]}; {previous[1]}"
                            if previous
                            else "no shadow preparation before deadline"
                        )
                    db.execute(
                        "INSERT OR REPLACE INTO shadow_live_status VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            identity,
                            account,
                            intent["fund_code"],
                            status,
                            detail,
                            self.clock().isoformat(),
                            json.dumps(config, ensure_ascii=False, sort_keys=True),
                        ),
                    )
                check_file()
                db.commit()
                check_file()
        except Exception as exc:
            if strict:
                raise
            self._record_shadow_error(exc)

    def _advance_existing_shadow(self, history, *, record_equity=True):
        """只推进已存在的影子订单；缺失影子库时不创建。"""
        path = self.root / "shadow.sqlite3"
        if path.is_file():
            try:
                from .shadow import ShadowStore

                shadow = ShadowStore(path, clock=self.clock)
                if record_equity:
                    shadow.advance(self._paper_history(history))
                else:
                    shadow.advance(self._paper_history(history), record_equity=False)
            except Exception as exc:
                self._record_shadow_error(exc)

    def _shadow_report(self, rows, *, unavailable_funds=None):
        """只读列出影子场景假设、状态与账户，不接入主账户统计。"""
        try:
            with self.ledger.lock:
                missing_diagnostics = self.ledger._read("shadow_missing_diagnostics")
        except Exception as exc:
            return {
                "accounts": [],
                "scenarios": [],
                "missing_database_diagnostics": [],
                "error": f"{type(exc).__name__}: {exc}",
            }
        path = self.root / "shadow.sqlite3"
        if not path.is_file():
            return {
                "accounts": [],
                "scenarios": [],
                "missing_database_diagnostics": missing_diagnostics,
                "error": getattr(self, "_shadow_error", None),
            }
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                marker = db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone()
                if marker != ("shadow-v1",):
                    raise ValueError("invalid shadow database")
                tables = {
                    r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                accounts = []
                for account_id, raw in db.execute("SELECT id, state FROM accounts ORDER BY id"):
                    try:
                        state = json.loads(raw)
                        if state.get("account_id") != account_id:
                            raise ValueError("shadow account identity mismatch")
                        accounts.append(
                            PaperStore._report_state(
                                state, rows, self.clock(), unavailable_funds=unavailable_funds
                            )
                            if unavailable_funds
                            else PaperStore._report_state(state, rows, self.clock())
                        )
                    except Exception as exc:
                        accounts.append(
                            {
                                "account_id": account_id,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                scenarios = []
                if "shadow_live_status" in tables:
                    scenarios = [
                        dict(
                            zip(
                                (
                                    "id",
                                    "account_id",
                                    "fund_code",
                                    "status",
                                    "detail",
                                    "updated_at",
                                    "frozen_config",
                                ),
                                row,
                            )
                        )
                        for row in db.execute("SELECT * FROM shadow_live_status ORDER BY id")
                    ]
                if "shadow_advice" in tables:
                    advice_rows = list(
                        db.execute(
                            "SELECT id, payload, status, detail, updated_at FROM shadow_advice"
                        )
                    )
                    assumptions = {r[0]: json.loads(r[1]) for r in advice_rows}
                    known = {row["id"]: row for row in scenarios}
                    for identity, payload, status, detail, updated_at in advice_rows:
                        if identity in known and status == "submitted":
                            known[identity].update(
                                status=status, detail=detail, updated_at=updated_at
                            )
                        if identity not in known:
                            frozen = json.loads(payload)
                            scenarios.append(
                                dict(
                                    id=identity,
                                    account_id=frozen["strategy_account"],
                                    fund_code=frozen["intent"]["fund_code"],
                                    status=status,
                                    detail=detail,
                                    updated_at=updated_at,
                                    frozen_config="{}",
                                )
                            )
                else:
                    assumptions = {}
                for row in scenarios:
                    row["assumptions"] = assumptions.get(row["id"])
                    row["frozen_config"] = json.loads(row["frozen_config"])
                    row["order_status"] = "unknown"
                    try:
                        from types import SimpleNamespace

                        from .paper import AdviceIntent, FundRules
                        from .shadow_advice import find_verified_order

                        identity = row["id"]
                        advice = db.execute(
                            "SELECT payload, status, detail FROM shadow_advice WHERE id=?",
                            (identity,),
                        ).fetchone()
                        if not advice or advice[1] != "submitted":
                            continue
                        payload = json.loads(advice[0])
                        intent = AdviceIntent.model_validate(payload["intent"])
                        order_id = find_verified_order(
                            db,
                            store=SimpleNamespace(paper=PaperStore),
                            scenario_id=identity,
                            payload=advice[0],
                            strategy_account=payload["strategy_account"],
                            intent=intent,
                            scenario_version=payload["scenario_version"],
                            snapshot_sha256=payload["snapshot_sha256"],
                            method_id=payload["method_id"],
                            rules=FundRules.model_validate(payload["rules"]),
                            buy_amount=payload["buy_amount"],
                            sell_assumption=payload["sell_assumption"],
                        )
                        if (
                            order_id is None
                            or advice[2] != order_id
                            or row["account_id"] != payload["strategy_account"]
                            or row["fund_code"] != intent.fund_code
                        ):
                            continue
                        state = PaperStore._load(db, identity)
                        order = next(o for o in state["orders"] if o["order_id"] == order_id)
                        request_row = db.execute(
                            "SELECT payload FROM requests WHERE account=? AND request=?",
                            (identity, identity),
                        ).fetchone()
                        request_payload = json.loads(request_row[0])
                        if set(request_payload) != {
                            "fund_code",
                            "side",
                            "execution_date",
                            "rules",
                            "amount",
                            "units",
                            "prediction_id",
                        }:
                            continue
                        if any(
                            request_payload[k] != order.get(k)
                            for k in (
                                "fund_code",
                                "side",
                                "execution_date",
                                "rules",
                                "amount",
                                "prediction_id",
                            )
                        ):
                            continue
                        if intent.action == "buy":
                            if (
                                request_payload["units"] is not None
                                or request_payload["amount"] != payload["buy_amount"]
                            ):
                                continue
                        elif request_payload["amount"] is not None or request_payload[
                            "units"
                        ] != str(payload["sell_assumption"]["units"]):
                            continue
                        status = order["status"]
                        allowed = {
                            "buy": {"pending", "executed", "confirmed"},
                            "sell": {"pending", "executed", "awaiting_payment", "paid"},
                        }
                        if status not in allowed[intent.action]:
                            continue

                        def finite(value, *, positive=False, maximum=None):
                            number = Decimal(str(value))
                            return (
                                number.is_finite()
                                and (number > 0 if positive else number >= 0)
                                and (maximum is None or number < maximum)
                            )

                        if not finite(
                            order["amount"] if intent.action == "buy" else order["units"],
                            positive=True,
                        ):
                            continue
                        timestamps = [_instant(order["submitted_at"])]
                        if status != "pending":
                            timestamps.extend(
                                [
                                    _instant(order["nav_observed_at"]),
                                    _instant(order["executed_recorded_at"]),
                                ]
                            )
                            if not all(order.get(k) is not None for k in ("nav", "units", "fee")):
                                continue
                            if (
                                not finite(order["nav"], positive=True)
                                or not finite(order["units"], positive=True)
                                or not finite(order["fee"])
                            ):
                                continue
                            if intent.action == "sell":
                                if not finite(order["proceeds"]) or not order.get("allocations"):
                                    continue
                                if any(
                                    not finite(a[k], positive=(k == "units_exact"))
                                    for a in order["allocations"]
                                    for k in (
                                        "units_exact",
                                        "gross_exact",
                                        "fee_exact",
                                        "net_exact",
                                    )
                                ):
                                    continue
                                if any(
                                    not finite(a["fee_rate"], maximum=Decimal(1))
                                    for a in order["allocations"]
                                ):
                                    continue
                        if status != "pending":
                            from .paper import _close, _day, _offset

                            rules = FundRules.model_validate(order["rules"])
                            execution_day = _day(order["execution_date"])
                            if (
                                _instant(order["nav_observed_at"]) < _close(execution_day)
                                or _instant(order["nav_observed_at"])
                                <= _instant(order["submitted_at"])
                                or _day(order["confirm_date"])
                                != _offset(execution_day, rules.confirmation_sessions, rules)
                            ):
                                continue
                            if intent.action == "buy":
                                with localcontext(ALLOCATION_CONTEXT):
                                    amount = Decimal(order["amount"])
                                    net = amount / (1 + rules.purchase_fee_rate)
                                    if Decimal(order["fee"]) != amount - net or Decimal(
                                        order["units"]
                                    ) != net / Decimal(order["nav"]):
                                        continue
                            else:
                                from .shadow_sell_feedback import sell_feedback

                                feedback = sell_feedback(
                                    state,
                                    identity,
                                    self.clock(),
                                    self.clock().astimezone(SHANGHAI).date(),
                                    None,
                                    {},
                                )
                                sales = [
                                    sale
                                    for sale in feedback["sales"]
                                    if sale["order_id"] == order_id
                                ]
                                lifecycle_errors = {
                                    "initial_time_unknown",
                                    "initial_nav_unknown_or_invalid",
                                    "sale_time_unknown",
                                    "sale_allocation_or_time_unknown",
                                    "holding_conservation_unknown",
                                }
                                if (
                                    {
                                        "initial_lot_unknown",
                                        "initial_time_unknown",
                                        "initial_amount_unknown",
                                    }.intersection(feedback["reasons"])
                                    or lifecycle_errors.intersection(feedback["price_reasons"])
                                    or len(sales) != 1
                                    or sales[0]["status"] != status
                                ):
                                    continue
                        if status in ("confirmed", "awaiting_payment", "paid"):
                            timestamps.append(_instant(order["confirmed_recorded_at"]))
                        if status == "paid":
                            timestamps.append(_instant(order["paid_recorded_at"]))
                        if status in ("confirmed", "awaiting_payment", "paid") and timestamps[
                            -1 if status != "paid" else -2
                        ].astimezone(SHANGHAI).date() < _day(order["confirm_date"]):
                            continue
                        if status == "paid" and (
                            _day(order["payment_date"])
                            != _offset(
                                _day(order["execution_date"]),
                                rules.redemption_payment_sessions,
                                rules,
                            )
                            or timestamps[-1].astimezone(SHANGHAI).date()
                            < _day(order["payment_date"])
                        ):
                            continue
                        if timestamps != sorted(timestamps) or timestamps[-1] > _instant(
                            self.clock()
                        ):
                            continue
                        row["order_status"] = status
                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                        ArithmeticError,
                        StopIteration,
                        sqlite3.Error,
                    ):
                        pass
                return {
                    "accounts": accounts,
                    "scenarios": scenarios,
                    "missing_database_diagnostics": missing_diagnostics,
                    "error": getattr(self, "_shadow_error", None),
                }
        except (sqlite3.Error, ValueError, OSError) as exc:
            return {
                "accounts": [],
                "scenarios": [],
                "missing_database_diagnostics": missing_diagnostics,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _refresh_daily_supervision(
        self, market_path, history, *, sources=None, failures=None, batch=None
    ):
        """对建议关联的既有买单保存反馈，不产生交易或覆盖声明。"""
        from .daily_supervision import refresh as save_feedback
        from .shadow import ShadowStore

        self._daily_errors = []
        try:
            if sources is None:
                market_path = Path(market_path).resolve(strict=True)
                payload = market_path.read_bytes()
                digest = sha256(payload).hexdigest()
                manifest = json.loads((self.root / "market-latest.json").read_bytes())
                if (
                    (self.root / manifest["path"]).resolve() != market_path
                    or manifest["sha256"] != digest
                    or history.to_csv(index=False).encode() != payload
                ):
                    raise ValueError("supervision market snapshot mismatch")
                source = {"path": str(market_path), "sha256": digest}
                sources = {code: source for code in self.funds}
                failures = {}
            else:
                failures = failures or {}
                source = batch["manifest"]
                for code, item in sources.items():
                    path = Path(item["path"]).resolve(strict=True)
                    payload = path.read_bytes()
                    if sha256(payload).hexdigest() != item["sha256"]:
                        raise ValueError(f"supervision snapshot hash mismatch: {code}")
                    observed = validate_history(
                        pd.read_csv(
                            BytesIO(payload),
                            dtype={"fund_code": str},
                            float_precision="round_trip",
                            keep_default_na=False,
                        ),
                        self.clock(),
                    )
                    if self._paper_history(observed) != self._paper_history(
                        history[history.fund_code == code]
                    ):
                        raise ValueError(f"supervision snapshot content mismatch: {code}")
        except Exception as exc:
            self._daily_errors.append(
                {"account_id": None, "buy_order_id": None, "error": f"{type(exc).__name__}: {exc}"}
            )
            return
        stores = [("strategy", self.paper, ["frequency", "sentiment"])]
        shadow_path = self.root / "shadow.sqlite3"
        if shadow_path.is_file():
            try:
                shadow = ShadowStore(shadow_path, clock=self.clock).paper
                stores.append(("shadow", shadow, shadow.accounts()))
            except Exception as exc:
                self._daily_errors.append(
                    {
                        "account_id": None,
                        "buy_order_id": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        day = self.clock().astimezone(SHANGHAI).date()
        for kind, store, account_ids in stores:
            for account_id in account_ids:
                try:
                    with closing(store._connect()) as db:
                        db.execute("BEGIN")
                        state = store._load(db, account_id)
                        requests = dict(
                            db.execute(
                                "SELECT request, order_id FROM requests WHERE account=?",
                                (account_id,),
                            ).fetchall()
                        )
                    orders = {o["order_id"]: o for o in state["orders"]}
                    pairs = []
                    for advice in state.get("advices", []):
                        intent = advice["intent"]
                        order = orders.get(requests.get(intent["request_id"]))
                        if (
                            intent["action"] == "buy"
                            and order is not None
                            and order["side"] == "buy"
                            and order["fund_code"] == intent["fund_code"]
                            and order["prediction_id"] == intent["prediction_id"]
                        ):
                            pairs.append(
                                (
                                    order["order_id"],
                                    order["fund_code"],
                                    date.fromisoformat(order["execution_date"]),
                                )
                            )
                except Exception as exc:
                    self._record_daily_failure(store, kind, account_id, None, source, exc)
                    continue
                if kind == "shadow":
                    initial = state.get("initial_holding")
                    shadow_code = initial.get("fund_code") if initial else None
                    if shadow_code in failures:
                        self._record_shadow_sell_failure(
                            store,
                            account_id,
                            initial.get("initial_holding_id"),
                            source,
                            ValueError(
                                f"NAV collection failed for {shadow_code}: {failures[shadow_code]}"
                            ),
                            fund_code=shadow_code,
                        )
                    else:
                        self._refresh_shadow_sell(
                            store, account_id, history, day, sources.get(shadow_code, source)
                        )
                for buy_id, code, execution_day in pairs:
                    if code in failures or code not in sources:
                        self._record_daily_failure(
                            store,
                            kind,
                            account_id,
                            buy_id,
                            source,
                            ValueError(
                                f"NAV collection failed for {code}: {failures.get(code, 'source unavailable')}"
                            ),
                            fund_code=code,
                        )
                        continue
                    fund_source = sources[code]
                    candidates = history[(history.fund_code == code) & (history.nav_date <= day)]
                    dates = [day]
                    if not candidates.empty:
                        latest_day = candidates.nav_date.max()
                        if execution_day <= latest_day < day:
                            dates.insert(0, latest_day)
                    for valuation_day in dates:
                        try:
                            rows = candidates[candidates.nav_date == valuation_day]
                            nav = None
                            if len(rows) == 1:
                                row = rows.iloc[0]
                                nav = dict(
                                    fund_code=code,
                                    nav_date=valuation_day.isoformat(),
                                    nav=str(row.unit_nav),
                                    observed_at=pd.Timestamp(row.observed_at).isoformat(),
                                    source=row.source,
                                )
                            save_feedback(
                                store,
                                account_id,
                                buy_id,
                                valuation_day,
                                nav,
                                None,
                                source=fund_source,
                            )
                        except Exception as exc:
                            self._record_daily_failure(
                                store, kind, account_id, buy_id, fund_source, exc
                            )

    def _refresh_shadow_sell(self, store, account_id, history, day, source):
        """核对已冻结卖出场景，为初始持仓保存实际时点的观察。"""
        from .shadow import scenario_identity
        from .shadow_sell_supervision import refresh as save_sell

        holding_id = None
        try:
            with closing(store._connect()) as db:
                db.execute("BEGIN")
                state = store._load(db, account_id)
                if (
                    state.get("policy", {}).get("kind") != "shadow"
                    or state.get("account_id") != account_id
                ):
                    raise ValueError("invalid shadow account identity")
                if not state.get("initial_holding"):
                    tables = {
                        row[0]
                        for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                    }
                    frozen_row = (
                        db.execute(
                            "SELECT payload FROM shadow_advice WHERE id=?", (account_id,)
                        ).fetchone()
                        if "shadow_advice" in tables
                        else None
                    )
                    if frozen_row and json.loads(frozen_row[0])["intent"]["action"] == "sell":
                        raise ValueError("sell initial holding unavailable")
                    return
                initial = state["initial_holding"]
                holding_id = initial["initial_holding_id"]
                if holding_id != account_id:
                    raise ValueError("initial holding identity mismatch")
                saved = db.execute(
                    "SELECT payload FROM scenarios WHERE id=?", (account_id,)
                ).fetchone()
                frozen = db.execute(
                    "SELECT payload FROM shadow_advice WHERE id=?", (account_id,)
                ).fetchone()
                verified = db.execute(
                    "SELECT payload_sha256, proof, verified_at FROM shadow_advice_verified WHERE id=?",
                    (account_id,),
                ).fetchone()
                if (
                    not saved
                    or not frozen
                    or not verified
                    or verified[0] != sha256(frozen[0].encode()).hexdigest()
                ):
                    raise ValueError("verified sell scenario identity unavailable")
                scenario, advice = json.loads(saved[0]), json.loads(frozen[0])
                intent = advice["intent"]
                proof = json.loads(verified[1])
                prediction, cycle = proof["prediction"], proof["cycle"]
                if (
                    proof["original_advice"]["intent"] != intent
                    or prediction["prediction_id"] != intent["prediction_id"]
                    or prediction["fund_code"] != intent["fund_code"]
                    or prediction["method_id"] != advice["method_id"]
                    or prediction["target_nav_date"] != intent["execution_date"]
                    or _instant(prediction["deadline"]) != _instant(intent["deadline"])
                    or prediction["data_snapshot_sha256"] != advice["snapshot_sha256"]
                    or cycle["snapshot_sha256"] != advice["snapshot_sha256"]
                    or cycle["target_nav_date"] != intent["execution_date"]
                    or _instant(cycle["deadline"]) != _instant(intent["deadline"])
                    or _instant(verified[2]) > _instant(intent["deadline"])
                ):
                    raise ValueError("verified sell proof mismatch")
                if (
                    intent["action"] != "sell"
                    or intent["fund_code"] != initial["fund_code"]
                    or scenario["action"] != "sell"
                    or scenario["fund_code"] != intent["fund_code"]
                    or scenario["advice_id"] != intent["prediction_id"]
                    or scenario["execution_date"] != intent["execution_date"]
                    or _instant(scenario["cutoff"]) != _instant(intent["deadline"])
                    or scenario["probability"] != intent["probability"]
                    or scenario["rules"] != advice["rules"]
                    or account_id
                    != scenario_identity(
                        advice["strategy_account"], intent["request_id"], advice["scenario_version"]
                    )
                ):
                    raise ValueError("frozen sell advice mismatch")
                expected_identity = dict(
                    strategy_account=advice["strategy_account"],
                    advice_request_id=intent["request_id"],
                    scenario_version=advice["scenario_version"],
                    snapshot_sha256=advice["snapshot_sha256"],
                    method_id=advice["method_id"],
                )
                if scenario["identity"] != expected_identity or any(
                    initial.get(k) != v for k, v in scenario["initial"].items()
                ):
                    raise ValueError("initial holding assumptions mismatch")
                assumption = advice["sell_assumption"]
                for key in ("units", "cost", "confirm_date", "available_date", "nav_source"):
                    if str(initial[key]) != str(assumption[key]):
                        raise ValueError("frozen initial holding mismatch")
                original_nav = assumption["nav_observation"]
                if (
                    initial["fund_code"] != original_nav["fund_code"]
                    or initial["nav_date"] != str(original_nav["nav_date"])
                    or Decimal(initial["nav"]) != Decimal(str(original_nav["nav"]))
                    or _instant(initial["observed_at"]) != _instant(original_nav["observed_at"])
                ):
                    raise ValueError("frozen initial NAV mismatch")
                if scenario.get("distribution_mode") != assumption.get("distribution_mode"):
                    raise ValueError("frozen distribution mode mismatch")

                def check_request(connection, account_state):
                    requests = connection.execute(
                        "SELECT request, payload, order_id FROM requests WHERE account=? ORDER BY request",
                        (account_id,),
                    ).fetchall()
                    orders = account_state.get("orders", [])
                    internal = account_state.get("advices", [])
                    if len(internal) > 1:
                        raise ValueError("ambiguous shadow sell advice")
                    if internal:
                        inner = internal[0]["intent"]
                        if (
                            inner.get("request_id") != account_id
                            or inner.get("action") != "sell"
                            or inner.get("fund_code") != intent["fund_code"]
                            or inner.get("prediction_id") != intent["prediction_id"]
                            or inner.get("execution_date") != intent["execution_date"]
                            or _instant(inner.get("deadline")) != _instant(intent["deadline"])
                            or inner.get("probability") != intent["probability"]
                        ):
                            raise ValueError("shadow sell advice identity mismatch")
                    if not requests:
                        if orders:
                            raise ValueError("sell order without request identity")
                        return requests
                    if len(requests) != 1 or requests[0][0] != account_id or len(orders) != 1:
                        raise ValueError("sell request identity mismatch")
                    request = json.loads(requests[0][1])
                    order = orders[0]
                    if (
                        order.get("order_id") != requests[0][2]
                        or request.get("fund_code") != intent["fund_code"]
                        or request.get("side") != "sell"
                        or request.get("prediction_id") != intent["prediction_id"]
                        or request.get("execution_date") != intent["execution_date"]
                        or request.get("rules") != advice["rules"]
                        or Decimal(str(request.get("units"))) != Decimal(str(assumption["units"]))
                        or _instant(order["submitted_at"]) < _instant(verified[2])
                        or _instant(order["submitted_at"]) > _instant(intent["deadline"])
                        or order.get("fund_code") != request["fund_code"]
                        or order.get("side") != "sell"
                        or order.get("rules") != request["rules"]
                        or order.get("prediction_id") != request["prediction_id"]
                        or order.get("execution_date") != request["execution_date"]
                        or Decimal(str(order.get("units"))) != Decimal(str(request["units"]))
                    ):
                        raise ValueError("sell request and order mismatch")
                    return requests

                expected_requests = check_request(db, state)
                expected_initial = json.loads(json.dumps(initial))
                expected_advices = json.loads(json.dumps(state.get("advices", [])))
                verified_rows = dict(
                    scenario=saved[0],
                    advice=frozen[0],
                    verification=list(verified),
                    requests=expected_requests,
                )
                expected_digest = sha256(
                    json.dumps(
                        verified_rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                    ).encode()
                ).hexdigest()

            def transaction_guard(db, locked_state):
                current_scenario = db.execute(
                    "SELECT payload FROM scenarios WHERE id=?", (account_id,)
                ).fetchone()
                current_advice = db.execute(
                    "SELECT payload FROM shadow_advice WHERE id=?", (account_id,)
                ).fetchone()
                current_verified = db.execute(
                    "SELECT payload_sha256, proof, verified_at FROM shadow_advice_verified WHERE id=?",
                    (account_id,),
                ).fetchone()
                if not current_scenario or not current_advice or not current_verified:
                    raise ValueError("verified sell identity unavailable under write lock")
                if (
                    locked_state.get("account_id") != account_id
                    or locked_state.get("policy", {}).get("kind") != "shadow"
                    or locked_state.get("initial_holding") != expected_initial
                    or locked_state.get("advices", []) != expected_advices
                ):
                    raise ValueError("sell account identity changed before write")
                current_requests = check_request(db, locked_state)
                rows = dict(
                    scenario=current_scenario[0],
                    advice=current_advice[0],
                    verification=list(current_verified),
                    requests=current_requests,
                )
                digest = sha256(
                    json.dumps(
                        rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                    ).encode()
                ).hexdigest()
                if digest != expected_digest:
                    raise ValueError("verified sell identity changed before write")
                return {
                    "algorithm": "sha256-canonical-json-v1",
                    "scenario_id": account_id,
                    "initial_holding_id": holding_id,
                    "sha256": digest,
                }

            code = initial["fund_code"]
            candidates = history[(history.fund_code == code) & (history.nav_date <= day)]
            dates = [day]
            if not candidates.empty:
                latest = candidates.nav_date.max()
                if latest < day:
                    dates.insert(0, latest)
            for valuation_day in dates:
                try:
                    rows = candidates[candidates.nav_date == valuation_day]
                    nav = None
                    if len(rows) == 1:
                        row = rows.iloc[0]
                        nav = dict(
                            fund_code=code,
                            nav_date=valuation_day.isoformat(),
                            nav=str(row.unit_nav),
                            observed_at=pd.Timestamp(row.observed_at).isoformat(),
                            source=row.source,
                        )
                    save_sell(
                        store,
                        account_id,
                        holding_id,
                        valuation_day,
                        nav,
                        None,
                        source=source,
                        transaction_guard=transaction_guard,
                    )
                except Exception as exc:
                    self._record_shadow_sell_failure(store, account_id, holding_id, source, exc)
        except Exception as exc:
            self._record_shadow_sell_failure(store, account_id, holding_id, source, exc)

    def _record_shadow_sell_failure(
        self, store, account_id, holding_id, source, exc, *, fund_code=None
    ):
        """独立记录影子卖出监督错误。"""
        error = dict(
            kind="shadow_sell",
            account_id=account_id,
            initial_holding_id=holding_id,
            error=f"{type(exc).__name__}: {exc}",
            recorded_at=self.clock().isoformat(),
            source=source,
        )
        if fund_code is not None:
            error["fund_code"] = fund_code
        self._daily_errors.append(error)
        try:
            with closing(sqlite3.connect(store.path)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS shadow_sell_supervision_failures (account_id TEXT, initial_holding_id TEXT, recorded_at TEXT, error TEXT, source_json TEXT)"
                )
                db.execute(
                    "INSERT INTO shadow_sell_supervision_failures VALUES (?, ?, ?, ?, ?)",
                    (
                        account_id,
                        holding_id,
                        error["recorded_at"],
                        error["error"],
                        json.dumps(source, sort_keys=True),
                    ),
                )
                db.commit()
        except sqlite3.Error:
            pass

    def _record_daily_failure(
        self, store, kind, account_id, buy_id, source, exc, *, fund_code=None
    ):
        """按批次保留反馈失败；账本不可写时保留当前报告错误。"""
        error = dict(
            kind=kind,
            account_id=account_id,
            buy_order_id=buy_id,
            error=f"{type(exc).__name__}: {exc}",
            recorded_at=self.clock().isoformat(),
            source=source,
        )
        if fund_code is not None:
            error["fund_code"] = fund_code
        self._daily_errors.append(error)
        try:
            with closing(sqlite3.connect(store.path)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS daily_supervision_failures (kind TEXT, account_id TEXT, buy_order_id TEXT, recorded_at TEXT, error TEXT, source_json TEXT)"
                )
                db.execute(
                    "INSERT INTO daily_supervision_failures VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        kind,
                        account_id,
                        buy_id,
                        error["recorded_at"],
                        error["error"],
                        json.dumps(source, sort_keys=True),
                    ),
                )
                db.commit()
        except sqlite3.Error:
            pass

    def _daily_supervision_report(self):
        """只读复算各批次反馈；未核验的快照显示未知。"""
        from .daily_supervision import _read_account_snapshots, verify_snapshot, verify_source

        result = {
            "enabled": self.settings.daily_supervision_enabled,
            "strategy": [],
            "shadow": [],
            "shadow_sell": [],
            "errors": list(getattr(self, "_daily_errors", [])),
        }
        paths = [("strategy", self.paper.path, ["frequency", "sentiment"])]
        shadow_path = self.root / "shadow.sqlite3"
        if shadow_path.is_file():
            try:
                with closing(
                    sqlite3.connect(shadow_path.resolve().as_uri() + "?mode=ro", uri=True)
                ) as db:
                    if db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone() != (
                        "shadow-v1",
                    ):
                        raise ValueError("invalid shadow database")
                    ids = [r[0] for r in db.execute("SELECT id FROM accounts")]
                paths.append(("shadow", shadow_path, ids))
            except (ValueError, sqlite3.Error, OSError) as exc:
                result["errors"].append({"kind": "shadow", "error": str(exc)})
        for label, path, ids in paths:
            modes = [(label, "buy")]
            if label == "shadow":
                modes.append(("shadow_sell", "shadow_sell"))
            for output_key, mode in modes:
                identity_key = "buy_order_id" if mode == "buy" else "initial_holding_id"
                for account_id in ids:
                    try:
                        snapshots = _read_account_snapshots(
                            mode, path, account_id, tolerate_invalid=True
                        )["snapshots"]
                    except Exception as exc:
                        result["errors"].append(
                            {
                                "kind": output_key,
                                "account_id": account_id,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                        continue
                    latest, conflicts = {}, set()
                    for item in snapshots:
                        identity, valuation = item["record_identity"], item["record_valuation_date"]
                        group = (identity, valuation)
                        try:
                            date.fromisoformat(valuation)
                            when = _instant(item["captured_at"])
                            version = item["version"]
                            if (
                                not isinstance(version, int)
                                or isinstance(version, bool)
                                or version < 1
                            ):
                                raise ValueError("invalid supervision version")
                            prior = latest.get(group)
                            if (
                                prior is not None
                                and when == prior[0]
                                and version == prior[1]["version"]
                                and item != prior[1]
                            ):
                                conflicts.add(group)
                            if prior is None or (when, version) > (prior[0], prior[1]["version"]):
                                latest[group] = (when, item)
                        except Exception as exc:
                            conflicts.add(group)
                            result["errors"].append(
                                {
                                    "kind": output_key,
                                    "account_id": account_id,
                                    identity_key: identity,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                    for (identity, valuation), (_, item) in latest.items():
                        check = verify_snapshot(mode, item, account_id)
                        if (identity, valuation) in conflicts:
                            check = {"verified": False, "reason": "conflicting supervision version"}
                        source_status = verify_source(item.get("inputs", {}).get("source"))
                        if check["verified"] and source_status != "verified":
                            reason = (
                                "source_hash_mismatch"
                                if source_status == "hash_mismatch"
                                else "source_unavailable"
                            )
                            check = {"verified": False, "reason": reason}
                        if not check["verified"]:
                            result["errors"].append(
                                {
                                    "kind": output_key,
                                    "account_id": account_id,
                                    identity_key: identity,
                                    "valuation_date": valuation,
                                    "error": check["reason"],
                                }
                            )
                            feedback = {
                                identity_key: identity,
                                "account_id": account_id,
                                "valuation_date": valuation,
                                "final_profit_exact": None,
                                "provisional_price_direction": "unknown",
                                "reasons": ["snapshot_unverified"],
                            }
                            entry = dict(
                                account_id=account_id,
                                version=item["version"],
                                captured_at=item["captured_at"],
                                source=None,
                                verified=False,
                                verification_scope="calculation_and_source_consistency",
                                source_status=source_status,
                                verification_error=check["reason"],
                                result=feedback,
                            )
                            if mode == "shadow_sell":
                                entry.update(
                                    initial_holding_id=identity,
                                    execution_status="unknown",
                                    advice=[],
                                )
                            result[output_key].append(entry)
                            continue
                        entry = dict(
                            account_id=account_id,
                            version=item["version"],
                            captured_at=item["captured_at"],
                            source=item["inputs"].get("source"),
                            verified=True,
                            verification_scope="calculation_and_source_consistency",
                            source_status=source_status,
                            result=item["result"],
                        )
                        if mode == "shadow_sell":
                            captured_state = item["inputs"]["state"]
                            sales = [
                                o
                                for o in captured_state.get("orders", [])
                                if o.get("side") == "sell"
                            ]
                            status = (
                                sales[0].get("status", "unknown")
                                if len(sales) == 1
                                else ("awaiting_order" if not sales else "unknown")
                            )
                            entry.update(
                                initial_holding_id=identity,
                                execution_status=status,
                                advice=captured_state.get("advices", []),
                            )
                        result[output_key].append(entry)
        return result

    def _advice_daily_report(self, rows, *, unavailable_funds=None):
        """在项目锁内复核账户、影子和监督记录后构造建议视图。"""
        from .advice_daily_view import build_advice_view
        from .daily_supervision import read_account_snapshots

        def fingerprint(value):
            return sha256(
                json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
            ).hexdigest()

        try:
            with self.lock:
                with self.ledger.lock:
                    accounts = {
                        account: read_account_snapshots(
                            self.paper.path, account, include_requests=True
                        )
                        for account in ("frequency", "sentiment")
                    }
                    daily = self._daily_supervision_report()
                    shadow = (
                        self._shadow_report(rows, unavailable_funds=unavailable_funds)
                        if unavailable_funds
                        else self._shadow_report(rows)
                    )
                    view = build_advice_view(
                        accounts, {"daily_supervision": daily, "shadow": shadow}
                    )
                    for item in view["strategy"] + view["shadow"]:
                        for observation in item.get("observations", []):
                            feedback = observation.get("result") or {}
                            if feedback.get("final_profit_exact") is not None:
                                feedback["final_profit_exact"] = None
                                feedback.setdefault("reasons", []).append(
                                    "coverage_verification_unavailable"
                                )
                    current_accounts = {
                        account: read_account_snapshots(
                            self.paper.path, account, include_requests=True
                        )
                        for account in ("frequency", "sentiment")
                    }
                    current_daily = self._daily_supervision_report()
                    current_shadow = (
                        self._shadow_report(rows, unavailable_funds=unavailable_funds)
                        if unavailable_funds
                        else self._shadow_report(rows)
                    )
                    if fingerprint([accounts, daily, shadow]) != fingerprint(
                        [current_accounts, current_daily, current_shadow]
                    ):
                        raise ValueError("account, shadow or supervision changed")
                    shadow_error = shadow.get("error")
                    affected = None
                    cycle_path = self.root / "cycle-latest.json"
                    try:
                        cycle = json.loads(cycle_path.read_bytes())
                        config = cycle["shadow_config"]
                        if not isinstance(config, dict) or type(config.get("enabled")) is not bool:
                            raise ValueError("invalid shadow configuration")
                        if config["enabled"]:
                            date.fromisoformat(cycle["target_nav_date"])
                            _instant(cycle["deadline"])
                        if config["enabled"] and not (self.root / "shadow.sqlite3").is_file():
                            affected = {
                                (account, advice["intent"]["request_id"])
                                for account, snapshot in accounts.items()
                                for advice in snapshot["state"].get("advices", [])
                                if advice["intent"].get("action") in ("buy", "sell")
                                and advice["intent"].get("execution_date")
                                == cycle["target_nav_date"]
                                and _instant(advice["intent"]["deadline"])
                                == _instant(cycle["deadline"])
                            }
                            if affected:
                                shadow_error = shadow_error or "shadow database unavailable"
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        shadow_error = (
                            shadow_error
                            or f"frozen shadow configuration unknown: {type(exc).__name__}"
                        )
                        affected = None
                    if shadow_error:
                        view["errors"].append(f"影子场景数据不可用: {shadow_error}")
                        view["shadow"] = []
                        for item in view["strategy"]:
                            if item.get("action") in ("buy", "sell") and (
                                affected is None
                                or (item["account_id"], item["request_id"]) in affected
                            ):
                                item["shadow_statuses"] = [
                                    dict(status="unknown", detail="影子数据不可用")
                                ]
                        return dict(status="partial", **view)
                    return dict(status="available", **view)
        except Exception as exc:
            return dict(
                status="unknown",
                strategy=[],
                shadow=[],
                supervision_enabled=False,
                errors=[f"{type(exc).__name__}: {exc}"],
            )

    # 报告交接规范行情行与来源、结算案例、方法和已核验的交易批次。
    def write_report(
        self,
        history,
        *,
        error=None,
        supervision_context=None,
        unavailable_funds=None,
        refresh_batch=None,
    ):
        unavailable_funds = frozenset(unavailable_funds or ())
        if history is None:
            try:
                _, history = self._history()
            except (OSError, ValueError):
                history = None
        rows = self._paper_history(history) if history is not None else []
        from .dashboard_history import build_market_history
        from .workflow_proof_audit import audit_proven_workflow
        from .workflow_trade_audit import audit_workflow

        market_history = build_market_history(
            []
            if history is None
            else [(history.to_csv(index=False).encode(), "write_report/history-normalized.csv")],
            now=self.clock(),
            fund_codes=tuple(self.funds),
        )
        market_history["input_representation"] = "normalized_csv"
        if history is None:
            market_history["status"] = "unknown"
        trade_audits = {}
        for account_id in ("frequency", "sentiment"):
            try:
                trade_audits[account_id] = (
                    audit_proven_workflow(self, account_id)
                    if account_id == "sentiment"
                    else audit_workflow(self, account_id)
                )
            except Exception as exc:
                trade_audits[account_id] = dict(
                    status="unknown", error=f"{type(exc).__name__}: {exc}", batches=[]
                )
        accounts = [
            self.paper.report(k, rows, unavailable_funds=unavailable_funds)
            if unavailable_funds
            else self.paper.report(k, rows)
            for k in self.paper.accounts()
        ]
        warnings = [
            "模拟费用/到账按配置规则；当前收益未包含未处理的分红拆分。",
            "晚间申请按未来开放日未知净值成交，不获得买入前的预测日涨跌。",
        ]
        if unavailable_funds:
            warnings.append("最大回撤来自已有权益曲线；本次部分行情未追加曲线。")
        if history is not None:
            for code, frame in history.groupby("fund_code"):
                warnings.extend(self.funds[code].assumptions)
        supervision_error = error
        try:
            with self.ledger.lock:
                names = {m["method_id"]: m["name"] for m in self.ledger.records("methods")}
                predictions = self.ledger.records("predictions")
                evaluated = self.ledger.forecast_report()
                observations = self.ledger.records("settlement_observations")
                observation_integrity = self.ledger.settlement_observation_integrity()
            cases = {case["forecast"]["prediction_id"]: case for case in evaluated["cases"]}
            pending_observations = {}
            for observation in observations:
                case = cases.get(observation["prediction_id"])
                if case is None:
                    raise ValueError("结算观察关联的预测不存在")
                reason = observation["reason"]
                previous = case["latest_outcome"] or {}
                candidate = observation["candidate"]
                changed_legacy = reason == "legacy_comparison_unknown" and any(
                    candidate.get(field) != previous.get(field)
                    for field in (
                        "status",
                        "base_nav",
                        "target_nav",
                        "actual_return",
                        "event_flags",
                        "event_status",
                    )
                )
                if reason in {"nav_version_order_unknown", "parser_reevaluation"} or changed_legacy:
                    pending_observations.setdefault(observation["prediction_id"], []).append(
                        {
                            "observation_id": observation["observation_id"],
                            "reason": reason,
                            "prior_outcome_id": observation["prior_outcome_id"],
                            "registration_id": observation["registration_id"],
                            "recorded_at": observation["recorded_at"],
                            "candidate": candidate,
                            "candidate_verification": "record_integrity_only",
                        }
                    )
            scores = {**evaluated["score"], "method_names": names}
            if observation_integrity["status"] == "legacy_unknown":
                if observation_integrity["legacy_count"]:
                    error = "；".join(filter(None, [error, "历史结算观察缺少独立锚，完整性待核验"]))
                else:
                    warnings.append("结算观察锚状态待核验；整个账本回滚的检测状态未知。")
            if any(case["feedback_status"] == "unknown" for case in cases.values()):
                error = "；".join(filter(None, [error, "预测结算解析环境不可核验"]))
                supervision_error = error
            if pending_observations:
                details = []
                for key, items in pending_observations.items():
                    case = cases[key]
                    prediction = case["forecast"]
                    previous = case["latest_outcome"] or {}
                    for item in items:
                        details.append(
                            f"{prediction['fund_code']} {prediction['target_nav_date']} "
                            f"原净值 {previous.get('target_nav')}，"
                            f"候选净值 {item['candidate'].get('target_nav')}，"
                            f"原因 {item['reason']}"
                        )
                error = "；".join(
                    filter(None, [error, f"基金净值候选差异待核验：{'；'.join(details)}"])
                )
        except Exception as exc:
            # 核验失败时仅显示独立取得的预测信息和账户进度。
            # 评分与结果统一设为 unknown，避免沿用上次成功报告。
            error = "；".join(
                filter(None, [error, f"预测结算核验失败：{type(exc).__name__}: {exc}"])
            )
            supervision_error = error
            try:
                predictions = self.ledger.records("predictions")
            except Exception:
                predictions = []
            try:
                names = {m["method_id"]: m["name"] for m in self.ledger.records("methods")}
            except Exception:
                names = {}
            cases = {}
            pending_observations = {}
            observation_integrity = {"status": "unknown", "whole_ledger_rollback": "unknown"}
            scores = {"groups": {}, "method_names": names, "status": "unknown"}
        if error:
            warnings.append(error)
        forecasts = [
            {
                "prediction_id": p["prediction_id"],
                "method_id": p["method_id"],
                "fund_code": p["fund_code"],
                "base_nav_date": p["base_nav_date"],
                "target_nav_date": p["target_nav_date"],
                "deadline": p["deadline"],
                "group": cases.get(p["prediction_id"], {}).get("group"),
                "correct": cases.get(p["prediction_id"], {}).get("correct"),
                "latest_outcome": deepcopy(cases.get(p["prediction_id"], {}).get("latest_outcome")),
                "p_up": p["p_up"],
                "method": names.get(p["method_id"], p["method_id"]),
                "issued_at": p["issued_at"],
                "information_cutoff": p.get("information_cutoff"),
                "rationale": p.get("rationale"),
                "status": (
                    "unknown"
                    if p["prediction_id"] not in cases
                    or cases[p["prediction_id"]]["feedback_status"] == "unknown"
                    else (cases[p["prediction_id"]]["latest_outcome"] or {}).get(
                        "status", "pending"
                    )
                ),
                "raw_status": (
                    (cases[p["prediction_id"]]["latest_outcome"] or {}).get("status", "pending")
                    if p["prediction_id"] in cases
                    else "unknown"
                ),
                "verification": (
                    cases[p["prediction_id"]]["settlement_verification"]
                    if p["prediction_id"] in cases
                    else {"status": "unknown", "registration_order_status": "unknown"}
                ),
                "actual_return": (
                    (cases[p["prediction_id"]]["latest_outcome"] or {}).get("actual_return")
                    if p["prediction_id"] in cases
                    and cases[p["prediction_id"]]["feedback_status"] != "unknown"
                    else None
                ),
                "pending_settlement_observations": pending_observations.get(p["prediction_id"], []),
            }
            for p in predictions
        ]
        report = {
            "generated_at": self.clock().isoformat(),
            "status": "data_error" if error else "provisional",
            "error": error,
            "cycle_status": self._cycle_status(),
            "warnings": list(dict.fromkeys(warnings)),
            "accounts": accounts,
            "shadow": (
                self._shadow_report(rows, unavailable_funds=unavailable_funds)
                if unavailable_funds
                else self._shadow_report(rows)
            ),
            "daily_supervision": self._daily_supervision_report(),
            "forecasts": forecasts,
            "forecast_cases": deepcopy(list(cases.values())),
            "forecast_cases_status": "unknown"
            if scores.get("status") == "unknown"
            else "available",
            "market_history": market_history,
            "trade_audits": trade_audits,
            "prediction_scores": scores,
            "settlement_observation_integrity": observation_integrity,
            "market_data": []
            if history is None
            else [
                {
                    "fund_code": code,
                    "name": self.funds[code].name,
                    "latest_nav_date": str(frame.nav_date.max()),
                    "observed_at": frame.loc[frame.nav_date == frame.nav_date.max(), "observed_at"]
                    .max()
                    .isoformat(),
                }
                for code, frame in history.groupby("fund_code")
            ],
        }
        if refresh_batch is not None:
            report["refresh_batch"] = refresh_batch
            current = {row["fund_code"]: row for row in report["market_data"]}
            market_data = []
            for result in refresh_batch["results"]:
                code = result["fund_code"]
                if result["usable_for_settlement"] and code in current:
                    market_data.append({**current[code], "status": "available"})
                else:
                    market_data.append(
                        dict(
                            fund_code=code,
                            name=self.funds[code].name,
                            latest_nav_date=None,
                            observed_at=None,
                            status="failed",
                            error=result.get("failure") or result.get("handoff"),
                        )
                    )
            report["market_data"] = market_data
        report["daily_supervision"] = deepcopy(report["daily_supervision"])
        for category in ("strategy", "shadow", "shadow_sell"):
            for observation in report["daily_supervision"].get(category, []):
                feedback = observation.get("result") or {}
                if feedback.get("final_profit_exact") is not None:
                    feedback["final_profit_exact"] = None
                    feedback.setdefault("reasons", []).append("coverage_verification_unavailable")
        report["advice_view"] = (
            self._advice_daily_report(rows, unavailable_funds=unavailable_funds)
            if unavailable_funds
            else self._advice_daily_report(rows)
        )
        attempt = supervision_context.get("started_at") if supervision_context else None
        before = supervision_context.get("before") if supervision_context else None

        def observation_key(entry):
            result = entry.get("result") or {}
            identity = result.get("buy_order_id") or result.get("initial_holding_id")
            date_value = result.get("valuation_date")
            version = entry.get("version")
            if (
                not entry.get("account_id")
                or not identity
                or not date_value
                or type(version) is not int
            ):
                return None
            return (entry["account_id"], identity, date_value, version)

        prior_keys = set()
        if isinstance(before, dict):
            for category in ("strategy", "shadow", "shadow_sell"):
                prior_keys.update(observation_key(x) for x in before.get(category, []))
        time_valid = bool(attempt and _instant(attempt) <= _instant(report["generated_at"]))
        view = report["advice_view"]
        view["report_generated_at"] = report["generated_at"]
        view["supervision_attempted_at"] = attempt
        partial_market = bool(supervision_context and supervision_context.get("partial_market"))
        current_errors = report["daily_supervision"].get("errors", [])
        prior_errors = before.get("errors", []) if isinstance(before, dict) else []
        supervision_errors = list(current_errors) + list(prior_errors)

        def scoped(entry):
            return isinstance(entry, dict) and any(
                entry.get(key)
                for key in ("fund_code", "account_id", "buy_order_id", "initial_holding_id")
            )

        global_error = bool(supervision_error and not partial_market) or any(
            not scoped(entry) for entry in supervision_errors
        )
        view["supervision_status"] = (
            "failed"
            if global_error
            else "partial"
            if attempt and (partial_market or supervision_errors)
            else "attempted"
            if attempt
            else "not_run"
        )

        def applies(entry, item, category):
            if not scoped(entry):
                return True
            kind = entry.get("kind")
            if kind in ("strategy", "shadow", "shadow_sell") and (
                (category == "strategy") != (kind == "strategy")
            ):
                return False
            fund = entry.get("fund_code")
            if fund and item.get("fund_code") and fund != item["fund_code"]:
                return False
            account = entry.get("account_id")
            item_account = (
                item.get("scenario_id") if category == "shadow" else item.get("account_id")
            )
            if account and item_account and account != item_account:
                return False
            buy_id = entry.get("buy_order_id")
            ids = {x.get("buy_order_id") for x in item.get("buy_lot_allocations", [])}
            ids.update(
                (observation.get("result") or {}).get("buy_order_id")
                for observation in item.get("observations", [])
            )
            if item.get("action") == "buy" and isinstance(item.get("order"), dict):
                ids.add(item["order"].get("order_id"))
            ids.discard(None)
            if buy_id and ids and buy_id not in ids:
                return False
            holding = entry.get("initial_holding_id")
            if holding and item.get("scenario_id") and holding != item["scenario_id"]:
                return False
            return True

        items = [("strategy", item) for item in view.get("strategy", [])]
        items += [("shadow", item) for item in view.get("shadow", [])]
        for category, item in items:
            observations = item.get("observations", [])
            dated = [
                x
                for x in observations
                if isinstance(x.get("result"), dict)
                and isinstance(x["result"].get("valuation_date"), str)
            ]
            latest = max(dated, key=lambda x: x["result"]["valuation_date"], default=None)
            item["latest_observation_date"] = latest["result"]["valuation_date"] if latest else None
            current = []
            verification_errors = []
            invalid_time = False
            for observation in observations:
                if not attempt or not observation.get("captured_at"):
                    continue
                try:
                    captured = _instant(observation["captured_at"])
                    if not time_valid or captured > _instant(report["generated_at"]):
                        invalid_time = True
                        continue
                    key = observation_key(observation)
                    if captured >= _instant(attempt) and key not in prior_keys:
                        if key is None or observation.get("verified") is not True:
                            verification_errors.append(
                                observation.get("verification_error")
                                or observation.get("source_status")
                                or "observation_identity_or_verification_unknown"
                            )
                        else:
                            current.append(observation)
                except (ValueError, TypeError):
                    invalid_time = True
            item["observation_update_status"] = (
                "unknown"
                if global_error
                or (
                    unavailable_funds
                    and (not item.get("fund_code") or item["fund_code"] in unavailable_funds)
                )
                or any(applies(entry, item, category) for entry in supervision_errors)
                or invalid_time
                or bool(verification_errors)
                or (attempt and (not time_valid or not isinstance(before, dict)))
                else "not_run"
                if not attempt
                else "updated"
                if any(isinstance(x.get("result", {}).get("nav"), dict) for x in current)
                else "not_updated"
            )
            item["observation_update_reasons"] = verification_errors
        atomic_json(self.root / "report.json", report)
        return report
