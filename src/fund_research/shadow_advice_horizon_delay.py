# 功能概述：记录固定期影子退出尚未提交时的实际观察和原因。
# 代码库关系：复用固定期限排程和 Ledger 追加，不决定或补造订单时间。
# 输入输出与副作用：按绑定、观察日和原因幂等追加诊断；未知原因保留 unknown。
# 诊断为本机观察，不构成独立时间或最终持久性认证。

from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_schedule as schedules
from .paper import _instant

_EVENTS = "shadow_advice_horizon_delay_observations"


def record_delay(session, binding_id, schedule, *, reason, detail=None):
    """用当前实际时钟记录当前失败；不能声明过去未观测运行的原因。"""
    common = {
        "binding_id": binding_id,
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "origin": "local_observation",
        "reason_authentication": "caller_declared",
    }
    try:
        if not isinstance(reason, str) or not reason or reason != reason.strip():
            raise ValueError("delay reason required")
        if detail is not None and not isinstance(detail, str):
            raise ValueError("delay detail must be text")
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            bound = bindings.read_binding(session, binding_id)
            if (
                bound.get("status") != "ready"
                or schedule.get("binding_id") != binding_id
                or schedule.get("status") != "scheduled"
            ):
                raise ValueError("delay schedule or binding unavailable")
            if _instant(schedule["observed_at"]) > now:
                raise ValueError("delay schedule observation is in future")
            current = schedules.schedule(session, binding_id)
            for name in (
                "status",
                "planned_exit_date",
                "first_submission_date",
                "phase",
                "would_be_delayed",
                "possible_execution_date",
            ):
                if current.get(name) != schedule.get(name):
                    raise ValueError("delay schedule changed during observation")
            identity = {
                "binding_id": binding_id,
                "fund_code": bound["event"]["identity"]["binding"]["fund_code"],
                "action": bound["event"]["identity"]["binding"]["action"],
                "observation_date": now.astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat(),
                "planned_exit_date": schedule["planned_exit_date"],
                "first_submission_date": schedule["first_submission_date"],
                "phase": schedule["phase"],
                "would_be_delayed": schedule["would_be_delayed"],
                "reason": reason,
                "detail": detail,
                "earlier_missed_run_cause": "unknown",
            }
            key = directories._digest(identity)
            rows = session.ledger._read(_EVENTS)
            matches = [row for row in rows if row.get("identity_sha256") == key]
            for row in matches:
                if (
                    row.get("identity") != identity
                    or row.get("event_sha256")
                    != directories._digest({k: v for k, v in row.items() if k != "event_sha256"})
                    or _instant(row["observed_at"]) > now
                ):
                    raise ValueError("delay observation invalid")
            if len(matches) > 1:
                raise ValueError("delay observation ambiguous")
            if matches:
                return {
                    **common,
                    "status": "existing",
                    "event": matches[0],
                    "prior_sync_authentication": "unknown",
                }
            event = {"identity": identity, "identity_sha256": key, "observed_at": now.isoformat()}
            event["event_sha256"] = directories._digest(event)
            session.ledger._append(_EVENTS, event)
            directories._sync_ledger_directory(session.ledger)
            check()
            after = _instant(session.clock())
            if after < now:
                raise ValueError("delay clock moved backwards")
            return {
                **common,
                "status": "recorded",
                "event": event,
                "observed_after_sync": after.isoformat(),
            }
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "delay_observation_unavailable",
            "detail": str(exc),
        }
