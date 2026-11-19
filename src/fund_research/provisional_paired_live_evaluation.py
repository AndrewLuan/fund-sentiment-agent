# 功能概述：读取受控配对模拟账户的已保存净值批次，形成带缺失日期的本地比较。
# 主要职责：evaluate_saved_paired 持有项目锁及单一 SQLite 快照，核验协议及
# 控制绑定，按北京时间选择每天最近批次，并在返回前复核原件、版本及回执；
# expected_observation_dates 依据冻结交易日历构造已到期日期，额外保留实际批次日。
# 代码库关系：复用 provisional_paired_control、provisional_paired_refresh 的持久化
# 证明及 provisional_paired_evaluation 的共同价格估值；不接入 CLI 或主账户胜率。
# 输入输出与副作用：接受现有 LiveSession、绑定数据库路径及可选 as_of，返回内存报告；
# 使用账本锁、主账户和配对库写保留锁，配对连接只读查询并回滚，不修改账户。
# 交易日历为协议声明，来源真实性、独立时间和公司行为覆盖沿用原评价层的未知状态。

from datetime import timedelta
from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from . import provisional_paired_control as control
from . import provisional_paired_evaluation as evaluation
from . import provisional_paired_refresh as refresh
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from . import trusted_model_bytes
from . import versioned_nav_store as versions
from .paper import _close, _instant, _session
from .provisional_comparison_policy import ProvisionalComparisonPolicy

_ZONE = ZoneInfo("Asia/Shanghai")


def expected_observation_dates(policy, *, as_of, recorded_dates=()):
    """统计已到期开放日；启动日收盘前已启动时纳入，另展示实际记录日。"""
    policy = ProvisionalComparisonPolicy.model_validate(policy)
    today = _instant(as_of).astimezone(_ZONE).date()
    start = policy.start_at.astimezone(_ZONE).date()
    limit = min(today - timedelta(days=1), policy.end_date)
    dates = set()
    day = (
        start if _instant(policy.start_at) <= _instant(_close(start)) else start + timedelta(days=1)
    )
    while day <= limit:
        if any(_session(day, fund.rules) for fund in policy.funds.values()):
            dates.add(day.isoformat())
        day += timedelta(days=1)
    for raw in recorded_dates:
        day = evaluation._day(raw)
        if start <= day <= min(today, policy.end_date):
            dates.add(day.isoformat())
    return sorted(dates)


def _verified_observation(session, item, funds, now):
    observed = _instant(item["observed_at"])
    if (
        observed > now
        or observed.astimezone(_ZONE).date().isoformat() != item["valuation_date"]
        or _instant(item["assembled_at"]) > observed
    ):
        raise ValueError("saved batch observation time invalid")
    digest = item["manifest"]["sha256"]
    manifest = paired._read_json(
        trusted_model_bytes.read_bytes(session.root / "nav-captures" / item["batch_id"], digest)
    )
    batch = {
        "batch_id": item["batch_id"],
        "manifest": item["manifest"],
        "results": manifest["results"],
    }
    saved, _, coverage, provenance = refresh._read_batch(session, batch, funds, observed)
    if (
        saved["assembled_at"] != item["assembled_at"]
        or coverage != item["coverage"]
        or provenance != item["provenance"]
    ):
        raise ValueError("saved batch NAV proof mismatch")
    day = evaluation._day(item["valuation_date"])
    _, _, reasons = evaluation._history(coverage, funds, day, observed)
    _, _, legacy_reasons = evaluation._history(
        coverage, funds, day, observed, require_current_nav=False
    )
    if item["coverage_reasons"] not in (reasons, legacy_reasons) or item["coverage_complete"] != (
        not item["coverage_reasons"]
    ):
        raise ValueError("saved batch coverage proof mismatch")
    return {key: item[key] for key in ("valuation_date", "observed_at", "coverage", "accounts")}


def evaluate_saved_paired(session, path, *, as_of=None):
    """读取绑定库的一个快照，并对已保存且未晚于 as_of 的批次进行评价。"""
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check_ledger,
    ):
        now = _instant(session.clock())
        cutoff = now if as_of is None else _instant(as_of)
        if cutoff > now:
            raise ValueError("as_of cannot be in the future")
        with (
            cases._reserve_account(session) as reserved,
            refresh._database(path, session.clock) as (db, view, check),
        ):
            db.execute("PRAGMA query_only = ON")
            protocol_id = refresh._protocol(session, view, now)
            binding = control.verify_controlled_binding(
                session, path, protocol_id, reserved_account=reserved, db=db
            )
            if binding["timing_status"] != "before_start":
                raise ValueError("paired control binding was not established before start")
            identity = view["identity"]
            policy = ProvisionalComparisonPolicy.model_validate(identity["protocol"])
            batches = refresh._batch_rows(db, view["identity_sha256"])
            nav_ledger = {
                name: session.ledger._read(name)
                for name in (versions._EVENTS, versions._RECEIPTS, versions._ABORTS)
            }
            latest = {}
            for item in batches.values():
                observed = _instant(item["observed_at"])
                day = evaluation._day(item["valuation_date"])
                if (
                    observed.astimezone(_ZONE).date() != day
                    or observed < _instant(policy.start_at)
                    or observed > now
                    or item["protocol_id"] != protocol_id
                ):
                    raise ValueError("saved batch identity or time invalid")
                if observed > cutoff or day > policy.end_date:
                    continue
                previous = latest.get(day.isoformat())
                if previous is not None and _instant(previous["observed_at"]) == observed:
                    raise ValueError("ambiguous paired batches at the same time")
                if previous is None or observed > _instant(previous["observed_at"]):
                    latest[day.isoformat()] = item
            days = expected_observation_dates(policy, as_of=cutoff, recorded_dates=latest)
            observations, failures = [], {}
            for day, item in sorted(latest.items()):
                try:
                    observations.append(_verified_observation(session, item, policy.funds, now))
                except (KeyError, TypeError, ValueError, OSError, ArithmeticError) as exc:
                    failures[day] = f"{type(exc).__name__}: {exc}"
            result = evaluation.evaluate_paired_snapshots(
                identity=identity, expected_dates=days, observations=observations, as_of=cutoff
            )
            for point in result["points"]:
                if point["valuation_date"] in failures:
                    point["reasons"] = ["saved_batch_verification_failed"]
                    point["verification_error"] = failures[point["valuation_date"]]
                if point["valuation_date"] in latest:
                    item = latest[point["valuation_date"]]
                    point["saved_batch_id"] = item["batch_id"]
                    if point["valuation_date"] not in failures:
                        point["nav_provenance"] = item["provenance"]
            result.update(
                input_authentication="local_controlled_records",
                expected_dates_authentication="frozen_fund_calendars",
                expected_dates_policy="prior_open_dates_and_recorded_dates",
                independent_time_authentication="unknown",
                protocol_id=protocol_id,
            )
            for observation in observations:
                day = observation["valuation_date"]
                try:
                    if (
                        _verified_observation(session, latest[day], policy.funds, now)
                        != observation
                    ):
                        raise ValueError("saved batch content changed")
                except (KeyError, TypeError, ValueError, OSError, ArithmeticError) as exc:
                    raise ValueError("saved batch changed during evaluation") from exc
            if any(session.ledger._read(name) != records for name, records in nav_ledger.items()):
                raise ValueError("NAV version ledger changed during evaluation")
            check_ledger()
            check()
            return result
