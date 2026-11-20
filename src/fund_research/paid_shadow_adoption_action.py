# 功能概述：在信号截止前冻结独立模拟的双臂动作。
# 主要职责：保存并重验采用研究、信号、政策及候选意图的身份。
# 代码库关系：复用 adoption_intent 与 local_event_proofs 的写后观察。
# 输入输出与副作用：追加本地证明；账户执行与独立时间认证保持未知。
import hashlib
import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_intent as intents
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = (
    "paid_shadow_adoption_actions",
    "paid_shadow_adoption_action_observations",
    "paid_shadow_adoption_action_finals",
)
_UNCERTAIN = set()


def _source():
    root = Path(__file__).parent
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("paid_shadow_adoption_action.py", "paid_shadow_adoption_intent.py")
    }


def _result(status, **values):
    return {
        "status": status,
        **values,
        "order_authorized": False,
        "main_strategy_authorized": False,
        "independent_time_authentication": "unknown",
        "loaded_runtime_equivalence": "unknown",
        "cross_process_completion_authentication": "unknown",
        "noncooperative_write_authentication": "unknown",
    }


def _dependencies(session, assessment_id, signal_id, *, historical=False):
    proposal = intents.propose_intent(
        session,
        assessment_id=assessment_id,
        signal_id=signal_id,
        historical=historical,
        include_evidence=True,
    )
    if proposal.get("status") != "proposed":
        raise ValueError("proposal_unavailable")
    evidence = proposal.pop("evidence")
    return {**evidence, "proposal": proposal}


def _validate_identity(identity):
    proposal = identity["dependencies"]["proposal"]
    for field, source in (
        ("assessment_id", "assessment_id"),
        ("signal_id", "signal_id"),
        ("fund_code", "fund_code"),
        ("target_date", "target_date"),
        ("prediction_id", "prediction_id"),
        ("nav_p_up", "nav_p_up"),
        ("baseline_action", "original_action"),
        ("candidate_action", "candidate_action"),
    ):
        if identity[field] != proposal[source]:
            raise ValueError("action_proposal_identity_mismatch")
    code = identity["fund_code"]
    target = identity["target_date"]
    nav = Decimal(identity["nav_p_up"])
    if (
        len(code) != 6
        or not code.isascii()
        or not code.isdigit()
        or date.fromisoformat(target).isoformat() != target
        or not nav.is_finite()
        or not 0 <= nav <= 1
        or identity["baseline_action"] not in {"buy", "sell"}
        or identity["candidate_action"] not in {"hold", identity["baseline_action"]}
        or identity["policy_id"] != identity["dependencies"]["assessment"]["identity"]["policy_id"]
        or _instant(identity["decision"]["deadline"]) != _instant(proposal["deadline"])
    ):
        raise ValueError("action_scope_invalid")


def read_action(session, action_id, *, historical=False):
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            events, observations, finals = proofs._records(
                session.ledger, _instant(session.clock()), *_EVENTS
            )
            found = [event for event in events.values() if event["record_id"] == action_id]
            if not found:
                return _result("waiting", reason="action_unavailable")
            if len(found) != 1:
                raise ValueError("action_identity_ambiguous")
            event = found[0]
            identity = event["identity"]
            key = (
                str(session.ledger.root.resolve()),
                identity["assessment_id"],
                identity["signal_id"],
            )
            if (
                key in _UNCERTAIN
                or event["event_id"] not in observations
                or event["event_id"] not in finals
            ):
                raise ValueError("action_completion_unavailable")
            expired = _instant(session.clock()) >= _instant(identity["decision"]["deadline"])
            if expired and not historical:
                raise ValueError("action_deadline_passed")
            if identity["source_hashes"] != _source() or identity["dependencies"] != _dependencies(
                session, identity["assessment_id"], identity["signal_id"], historical=historical
            ):
                raise ValueError("action_dependency_changed")
            _validate_identity(identity)
            check()
            return _result(
                "locally_recorded", action_id=action_id, event=event, execution_valid=not expired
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
            "unknown", reason="action_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def freeze_action(session, assessment_id, signal_id):
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_EVENTS)
            matching = [
                event
                for event in events.values()
                if event["identity"]["assessment_id"] == assessment_id
                and event["identity"]["signal_id"] == signal_id
            ]
            if len(matching) > 1:
                raise ValueError("action_identity_ambiguous")
            if matching:
                return read_action(session, matching[0]["record_id"])
            deps = _dependencies(session, assessment_id, signal_id)
            proposal = deps["proposal"]
            deadline = _instant(proposal["deadline"])
            now = _instant(session.clock())
            if now >= deadline:
                raise ValueError("action_deadline_passed")
            source = _source()
            identity = {
                "assessment_id": assessment_id,
                "signal_id": signal_id,
                "fund_code": proposal["fund_code"],
                "target_date": proposal["target_date"],
                "prediction_id": proposal["prediction_id"],
                "nav_p_up": proposal["nav_p_up"],
                "policy_id": deps["assessment"]["identity"]["policy_id"],
                "baseline_action": proposal["original_action"],
                "candidate_action": proposal["candidate_action"],
                "decision": {"observed_at": now.isoformat(), "deadline": deadline.isoformat()},
                "dependencies": deps,
                "source_hashes": source,
            }
            _validate_identity(identity)

            def validate():
                check()
                if (
                    _instant(session.clock()) >= deadline
                    or _source() != source
                    or _dependencies(session, assessment_id, signal_id) != deps
                ):
                    raise ValueError("action_dependency_changed")

            key = (str(session.ledger.root.resolve()), assessment_id, signal_id)
            _UNCERTAIN.add(key)
            saved = proofs._save(session, *_EVENTS, identity, deadline, check, validate)
            if saved["status"] != "observed":
                return _result("unknown", reason="action_write_incomplete")
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded", action_id=saved["event"]["record_id"], event=saved["event"]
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
            "unknown", reason="action_freeze_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
