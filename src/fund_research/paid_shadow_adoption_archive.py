# 功能概述：在未来模拟窗口开始前登记并重验到账采用研究结果。
# 主要职责：freeze_assessment 固定当前评价投影和政策；read_assessment 重算案例并比较投影。
# 代码库关系：复用 adoption_projection 的同次评价快照和 local_event_proofs 的写后观察。
# 输入输出与副作用：持项目锁读取研究数据并向本机账本追加证明；不申请订单或切换主账户。
# 实际时间、来源真实性、非协作写入及跨进程最终持久性按返回状态披露。

import hashlib
import sqlite3
from copy import deepcopy
from pathlib import Path

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_policy as policies
from . import paid_shadow_adoption_projection as projection
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = (
    "paid_shadow_adoption_assessments",
    "paid_shadow_adoption_assessment_observations",
    "paid_shadow_adoption_assessment_finals",
)
_UNCERTAIN = set()


def _source():
    root = Path(__file__).parent
    names = ("paid_shadow_adoption_archive.py", "paid_shadow_adoption_projection.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def _result(status, **values):
    return {
        "status": status,
        **values,
        "scope": "independent_simulation_research",
        "main_strategy_authorized": False,
        "order_authorized": False,
        "independent_time_authentication": "unknown",
        "cross_process_completion_authentication": "unknown",
        "noncooperative_write_authentication": "unknown",
        "loaded_runtime_equivalence": "unknown",
    }


def read_assessment(session, assessment_id):
    """复核存证、原政策和当前案例投影，内容变化时返回未知。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, observations, finals = proofs._records(session.ledger, now, *_EVENTS)
            found = [item for item in events.values() if item["record_id"] == assessment_id]
            if not found:
                return _result("waiting", reason="assessment_unavailable")
            if len(found) != 1:
                raise ValueError("assessment_identity_ambiguous")
            event = found[0]
            identity = event["identity"]
            key = (
                str(session.ledger.root.resolve()),
                identity["policy_id"],
                identity["target_date"],
            )
            if (
                key in _UNCERTAIN
                or event["event_id"] not in observations
                or event["event_id"] not in finals
            ):
                return _result("unknown", reason="assessment_completion_unavailable")
            policy = policies.read_policy(session, identity["policy_id"])
            if (
                policy.get("status") != "locally_recorded"
                or policy["event"]["event_sha256"] != identity["policy_event_sha256"]
                or identity["source_hashes"] != _source()
                or directories._digest(identity["projection"]) != identity["projection_sha256"]
                or identity["projection"].get("policy_id") != identity["policy_id"]
                or identity["projection"].get("outcome") != "research_threshold_reached"
            ):
                raise ValueError("assessment_dependency_changed")
            future_start = _instant(identity["target_date"])
            if (
                _instant(identity["decision"]["deadline"]) != future_start
                or _instant(identity["assessment_observed_at"])
                > _instant(identity["decision"]["observed_at"])
                or _instant(identity["assessment_observed_at"])
                < _instant(policy["event"]["identity"]["plan"]["end_at"])
                or identity["fund_code"] != policy["event"]["identity"]["plan"]["action"]
            ):
                raise ValueError("assessment_time_or_scope_invalid")
            current = projection.capture_current_assessment(session, identity["policy_id"])
            if (
                current.get("status") != "observed"
                or current["assessment"]["outcome"] != "research_threshold_reached"
                or current["projection_sha256"] != identity["projection_sha256"]
                or current["projection"] != identity["projection"]
            ):
                raise ValueError("assessment_evidence_changed")
            check()
            return _result("locally_recorded", assessment_id=assessment_id, event=event)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return _result(
            "unknown", reason="assessment_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def freeze_assessment(session, policy_id, *, future_start):
    """实际研究达到门槛后，在新的模拟窗口之前保存一次评价快照。"""
    try:
        start = _instant(future_start)
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_EVENTS)
            matching = [
                item
                for item in events.values()
                if item["identity"]["policy_id"] == policy_id
                and _instant(item["identity"]["target_date"]) == start
            ]
            if len(matching) > 1:
                raise ValueError("assessment_identity_ambiguous")
            if matching:
                return read_assessment(session, matching[0]["record_id"])
            if now >= start:
                return _result("waiting", reason="future_window_started")
            policy = policies.read_policy(session, policy_id)
            if policy.get("status") != "locally_recorded":
                return _result("unknown", reason="policy_unavailable")
            policy = deepcopy(policy)
            plan = policy["event"]["identity"]["plan"]
            if start <= _instant(plan["end_at"]):
                return _result("waiting", reason="future_window_overlaps_evaluation")
            captured = projection.capture_current_assessment(session, policy_id)
            if captured.get("status") != "observed":
                return _result(
                    "waiting" if captured.get("status") == "waiting" else "unknown",
                    reason="assessment_unavailable",
                    assessment=captured,
                )
            captured = deepcopy(captured)
            assessed = captured["assessment"]
            if (
                assessed.get("policy_id") != policy_id
                or captured["projection"].get("policy_id") != policy_id
                or captured["projection"].get("outcome") != assessed.get("outcome")
                or directories._digest(captured["projection"]) != captured["projection_sha256"]
            ):
                raise ValueError("assessment_projection_identity_mismatch")
            if assessed.get("outcome") != "research_threshold_reached":
                return _result(
                    "waiting", reason="research_threshold_not_reached", assessment=assessed
                )
            observed = _instant(assessed["observed_at"])
            now = _instant(session.clock())
            if observed < _instant(plan["end_at"]) or observed > now or now >= start:
                return _result("waiting", reason="assessment_outside_future_window")
            source = _source()
            identity = {
                "policy_id": policy_id,
                "fund_code": plan["action"],
                "target_date": start.isoformat(),
                "decision": {"observed_at": now.isoformat(), "deadline": start.isoformat()},
                "policy_event_sha256": policy["event"]["event_sha256"],
                "assessment_observed_at": observed.isoformat(),
                "projection": captured["projection"],
                "projection_sha256": captured["projection_sha256"],
                "source_hashes": source,
            }

            def validate():
                check()
                current = policies.read_policy(session, policy_id)
                if (
                    current.get("status") != "locally_recorded"
                    or current["event"] != policy["event"]
                    or _source() != source
                ):
                    raise ValueError("assessment_dependency_changed")

            key = (str(session.ledger.root.resolve()), policy_id, start.isoformat())
            _UNCERTAIN.add(key)
            saved = proofs._save(session, *_EVENTS, identity, start, check, validate)
            if saved["status"] != "observed":
                return _result("unknown", reason="assessment_write_incomplete")
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded", assessment_id=saved["event"]["record_id"], event=saved["event"]
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return _result(
            "unknown", reason="assessment_freeze_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
