"""前向频率基线：复用行情校验、频率推理和 Ledger 保存预测与结果。

register_forward_method 固化计算源码；issue_frequency 使用显式基金、目标日、截止
和快照登记预测，在独立批次锁内复用已有记录；settle_previous 使用新行情结算旧预测。
settle_previous_registered 显式接收逐基金登记身份，以固定批次请求键调用带来源绑定的
结算入口；该新入口尚需前向运行编排显式接入，不把调用者批次名认证为来源证明。
追加预测前复用同一方法定义核对当前磁盘源码，部分批次同时核对快照、截止和期限。
新预测使用固定字节快照的规范净值解析器，方法快照包含解析器源码。
完整批次返回原记录；源码比较描述磁盘文件的一致性。
本文件或 ledger.py 源码变化会产生新频率方法身份；旧未完成批次须保持旧方法及源码，
不能以新源码补写；已完成批次继续返回原预测。
可选 reject_late 在逐条追加时要求账本核对固定截止，供 live 周期防止跨截止登记。
调用者提供独立的 Ledger 根目录及真实获取时间，负责选择目标日和取得净值。本模块
不联网、不推断估值日历、不生成舆情判断；批次失败可能留下已成功登记的记录，重试复用。
"""

import json
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from filelock import FileLock

from . import experiment, frequency, nav_snapshot_csv
from . import ledger as ledger_module
from .ledger import Ledger, validate_history
from .models import Forecast, ForecastInput, Method, Outcome, method_content_id


def _protocol(fund_codes: list[str], lookback_dates: int) -> str:
    if (
        not fund_codes
        or len(set(fund_codes)) != len(fund_codes)
        or any(len(x) != 6 or not x.isdecimal() for x in fund_codes)
    ):
        raise ValueError("基金列表无效")
    if type(lookback_dates) is not int or lookback_dates < 1:
        raise ValueError("窗口长度无效")
    return json.dumps(
        {"fund_codes": sorted(fund_codes), "lookback_dates": lookback_dates}, sort_keys=True
    )


def _method_definition(fund_codes: list[str], lookback_dates: int) -> dict:
    """读取当前磁盘源码和协议，供登记与追加预测共同核对。"""
    protocol = _protocol(fund_codes, lookback_dates)
    files = {
        Path(m.__file__).name: Path(m.__file__).read_text()
        for m in (frequency, experiment, ledger_module, nav_snapshot_csv)
    }
    files["forward.py"] = Path(__file__).read_text()
    files["protocol.json"] = protocol
    return dict(
        name="pooled_recent_up_frequency",
        hypothesis="近期上涨频率作为非舆情基线",
        files=files,
        parent_method_id=None,
    )


def register_forward_method(
    ledger: Ledger, *, fund_codes: list[str], lookback_dates: int = 252
) -> Method:
    """固化频率及其依赖源码，须在信息截止前调用。"""
    return ledger.add_method(**_method_definition(fund_codes, lookback_dates))


def issue_frequency(
    ledger: Ledger,
    snapshot: Path,
    *,
    fund_codes: list[str],
    target_nav_date: date,
    information_cutoff: datetime,
    deadline: datetime,
    method_id: str,
    expected_base_date: date,
    lookback_dates: int = 252,
    reject_late: bool = False,
) -> list[Forecast]:
    """按显式日期登记频率基线；重复的基金、日期、方法返回原预测。"""
    protocol = _protocol(fund_codes, lookback_dates)
    now = ledger.clock()
    if information_cutoff.tzinfo is None or deadline.tzinfo is None or now.tzinfo is None:
        raise ValueError("时间必须带时区")
    if information_cutoff > now or information_cutoff > deadline:
        raise ValueError("截止时间无效")
    if target_nav_date <= now.astimezone(ZoneInfo("Asia/Shanghai")).date():
        raise ValueError("目标日期必须晚于登记日期")
    if expected_base_date >= target_nav_date:
        raise ValueError("基础日期必须早于目标日期")
    with FileLock(str(ledger.root / "forward-batch.lock")):
        methods = {x["method_id"]: Method.model_validate(x) for x in ledger.records("methods")}
        if method_id not in methods or methods[method_id].recorded_at > information_cutoff:
            raise ValueError("方法不存在或晚于截止时间")
        if methods[method_id].files.get("protocol.json") != protocol:
            raise ValueError("基金集合或窗口与方法协议不一致")
        prior = {
            x["fund_code"]: Forecast.model_validate(x)
            for x in ledger.records("predictions")
            if x["mode"] == "forward"
            and x["method_id"] == method_id
            and x["target_nav_date"] == target_nav_date.isoformat()
            and x["fund_code"] in fund_codes
        }
        if any(x.base_nav_date != expected_base_date for x in prior.values()):
            raise ValueError("基础日期与已有预测不一致")
        if len(prior) == len(fund_codes):
            return [prior[f] for f in fund_codes]
        method = methods[method_id]
        definition = method.model_dump(include={"name", "hypothesis", "files", "parent_method_id"})
        if method_content_id(**definition) != method_id:
            raise ValueError("方法内容与身份哈希不一致")
        if definition != _method_definition(fund_codes, lookback_dates):
            raise ValueError("当前源码与登记方法不一致，须登记新方法后生成预测")
        payload = Path(snapshot).read_bytes()
        digest = sha256(payload).hexdigest()
        if any(
            x.data_snapshot_sha256 != digest
            or x.information_cutoff != information_cutoff
            or x.deadline != deadline
            for x in prior.values()
        ):
            raise ValueError("快照、信息截止或期限与已有预测不一致")
        parsed = nav_snapshot_csv.parse_nav_snapshot_csv(payload, now=now)
        history = parsed["history"]
        if set(history.fund_code) != set(fund_codes):
            raise ValueError("净值快照基金必须与指定列表一致")
        if (history.observed_at > pd.Timestamp(information_cutoff)).any():
            raise ValueError("净值获取时间晚于截止时间")
        if (history.nav_date >= target_nav_date).any():
            raise ValueError("快照包含目标日或之后的净值")
        if not history.groupby("fund_code").nav_date.max().eq(expected_base_date).all():
            raise ValueError("最新净值日期与预期基础日期不一致")
        result = frequency.predict_frequency(
            history, lookback_dates=lookback_dates, information_cutoff=information_cutoff
        )
        requests = [
            ForecastInput(
                fund_code=p["fund_code"],
                base_nav_date=p["base_nav_date"],
                target_nav_date=target_nav_date,
                information_cutoff=information_cutoff,
                deadline=deadline,
                p_up=p["p_up"],
                method_id=method_id,
                data_snapshot_sha256=digest,
                rationale="近期上涨频率基线；未使用舆情",
            )
            for p in result["predictions"]
            if p["fund_code"] not in prior
        ]
        for request in requests:
            prior[request.fund_code] = ledger.add_forecast(
                request, snapshot=Path(snapshot), reject_late=reject_late
            )
        return [prior[f] for f in fund_codes]


def settle_previous(
    ledger: Ledger, history: pd.DataFrame, *, before_target_date: date
) -> list[Outcome]:
    """结算目标日在指定日期之前且行情包含对应基金的预测；缺失目标净值保持 pending。"""
    data = validate_history(history, ledger.clock())
    available = set(data.fund_code)
    with FileLock(str(ledger.root / "forward-batch.lock")):
        return [
            ledger.settle(x["prediction_id"], data)
            for x in ledger.records("predictions")
            if x["mode"] == "forward"
            and date.fromisoformat(x["target_nav_date"]) < before_target_date
            and x["fund_code"] in available
        ]


def settle_previous_registered(
    ledger: Ledger,
    registrations: dict[str, str],
    *,
    batch_id: str,
    before_target_date: date,
) -> list[dict]:
    """按基金登记结算；批次名仅作为调用者的稳定重试身份。"""
    if (
        not isinstance(registrations, dict)
        or any(
            not isinstance(code, str)
            or len(code) != 6
            or not code.isascii()
            or not code.isdecimal()
            or not isinstance(registration, str)
            or len(registration) != 64
            or any(c not in "0123456789abcdef" for c in registration)
            for code, registration in registrations.items()
        )
        or not isinstance(batch_id, str)
        or not batch_id.strip()
        or batch_id != batch_id.strip()
        or not isinstance(before_target_date, date)
        or isinstance(before_target_date, datetime)
    ):
        raise ValueError("invalid registered settlement batch")
    with FileLock(str(ledger.root / "forward-batch.lock")):
        results = []
        for row in ledger.records("predictions"):
            code = row["fund_code"]
            if (
                row["mode"] != "forward"
                or date.fromisoformat(row["target_nav_date"]) >= before_target_date
                or code not in registrations
            ):
                continue
            request = json.dumps(
                [batch_id, row["prediction_id"]],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            results.append(
                ledger.settle_registered(
                    row["prediction_id"],
                    registrations[code],
                    request_id=sha256(request).hexdigest(),
                )
            )
        return results
