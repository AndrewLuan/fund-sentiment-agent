"""事前固定配对策略跳过事项，并为既定基金顺序提供本机观察。"""

import json
from datetime import date
from zoneinfo import ZoneInfo

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_policy as mapping
from . import forward_cycle_registry as cycles
from . import paired_portfolio_protocol as directories
from . import provisional_paired_daily as daily
from . import provisional_trade_cases as cases
from .paper import _instant, _offset

_EVENTS = "fixed_horizon_paired_skip_events"
_OBSERVATIONS = "fixed_horizon_paired_skip_observations"
_FINALS = "fixed_horizon_paired_skip_final_observations"


def records(ledger, now):
    """核验已保存的跳过事件、观察与最终同步记录。"""
    events, observations, finals = evidence._records(ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)
    for event in events.values():
        ident = event["identity"]
        decision = ident["decision"]
        if (
            set(ident)
            != {
                "policy_id",
                "carrier_protocol_id",
                "fund_code",
                "target_date",
                "cycle_id",
                "cycle_sha256",
                "policy_event_sha256",
                "policy_final_sha256",
                "decision",
            }
            or set(decision) != {"reason", "deadline", "observed_at"}
            or not isinstance(decision["reason"], str)
            or not decision["reason"].strip()
            or not isinstance(ident["fund_code"], str)
            or len(ident["fund_code"]) != 6
            or not ident["fund_code"].isascii()
            or not ident["fund_code"].isdigit()
            or date.fromisoformat(ident["target_date"]).isoformat() != ident["target_date"]
            or _instant(event["recorded_at"]) >= _instant(decision["deadline"])
        ):
            raise ValueError("fixed skip event invalid")
    return events, observations, finals


def require_no_skip(ledger, now, *, policy_id, fund_code, target_date):
    """在持锁范围内拒绝与动作冲突的任何既有跳过事件。"""
    events, _, _ = records(ledger, now)
    if any(
        (row["identity"]["policy_id"], row["identity"]["fund_code"], row["identity"]["target_date"])
        == (policy_id, fund_code, str(target_date))
        for row in events.values()
    ):
        raise ValueError("fixed skip conflicts with action")


def freeze_skip(session, paired_path, *, policy_id, fund_code, target_date, reason):
    """在截止前固定一只基金的跳过，失败或超时后的记录保持 unknown。"""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("fixed skip reason required")
    target = date.fromisoformat(str(target_date))
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        policies, obs, finals = evidence._records(
            session.ledger,
            now,
            evidence._POLICIES,
            evidence._POLICY_OBSERVATIONS,
            evidence._POLICY_FINALS,
        )
        matches = [event for event in policies.values() if event["record_id"] == policy_id]
        if len(matches) != 1:
            raise ValueError("fixed policy unavailable")
        event = matches[0]
        final = finals.get(event["event_id"])
        if final is None or event["event_id"] not in obs:
            raise ValueError("fixed policy observation unavailable")
        identity = event["identity"]
        policy = mapping.FixedHorizonPairedPolicy.model_validate(identity["policy"])
        carrier_id = identity["carrier_protocol_id"]
        raw = (session.root / "cycle-latest.json").read_bytes()
        cycle = json.loads(raw)
        cycle_event = cycles.read_cycle(session.ledger, cycle["registry"]["cycle_id"])
        if fund_code not in policy.funds:
            raise ValueError("fund outside fixed policy")
        deadline = _instant(cycle["deadline"])
        if (
            cycle["target_nav_date"] != target.isoformat()
            or cycle_event["context"]["target_nav_date"] != target.isoformat()
            or _instant(cycle_event["context"]["deadline"]) != deadline
            or not _instant(policy.start_at) <= now < deadline
            or target > policy.end_date
            or _offset(
                now.astimezone(ZoneInfo(policy.timezone)).date(), 1, policy.funds[fund_code].rules
            )
            != target
        ):
            raise ValueError("fixed skip outside current cycle")
        action_events, _, _ = evidence._records(
            session.ledger,
            now,
            evidence._ACTIONS,
            evidence._ACTION_OBSERVATIONS,
            evidence._ACTION_FINALS,
        )
        if any(
            (x["identity"]["policy_id"], x["identity"]["fund_code"], x["identity"]["target_date"])
            == (policy_id, fund_code, target.isoformat())
            for x in action_events.values()
        ):
            raise ValueError("fixed action conflicts with skip")
        with (
            cases._reserve_account(session) as reserved,
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):

            def validate():
                current = _instant(session.clock())
                g = guard._read(db, current)
                guard._claim_matches(g, guard._claims(session.ledger, current).get(carrier_id))
                if (
                    session.settings.enabled is not True
                    or g is None
                    or g["state"] != "active"
                    or g["policy_record_id"] != policy_id
                    or g["policy_event_sha256"] != event["event_sha256"]
                    or g["policy_final_sha256"] != final["final_sha256"]
                    or g["identity"]["store_sha256"] != view["identity_sha256"]
                    or g["identity"]["executor_identity"] != guard.executor_identity()
                    or guard._activation(session.ledger, g, current) is None
                    or current >= deadline
                    or current < now
                    or (session.root / "cycle-latest.json").read_bytes() != raw
                    or cycles.read_cycle(session.ledger, cycle["registry"]["cycle_id"])
                    != cycle_event
                ):
                    raise ValueError("fixed skip dependencies unavailable")
                bound = guard._binding(session, paired_path, carrier_id, reserved, db, view, policy)
                if bound["binding"]["sha256"] != g["identity"]["carrier_binding_sha256"]:
                    raise ValueError("fixed skip carrier changed")
                if evidence._records(
                    session.ledger,
                    current,
                    evidence._POLICIES,
                    evidence._POLICY_OBSERVATIONS,
                    evidence._POLICY_FINALS,
                ) != (policies, obs, finals):
                    raise ValueError("fixed policy proof changed")
                if (
                    evidence._source_identity() != evidence._LOADED_SOURCE
                    or identity["source_identity"] != evidence._LOADED_SOURCE
                ):
                    raise ValueError("fixed source changed")
                if (
                    evidence._fixed_binding(session, policy, current, check)
                    != identity["evaluation"]
                ):
                    raise ValueError("fixed evaluation changed")
                current_actions, _, _ = evidence._records(
                    session.ledger,
                    current,
                    evidence._ACTIONS,
                    evidence._ACTION_OBSERVATIONS,
                    evidence._ACTION_FINALS,
                )
                if current_actions != action_events:
                    raise ValueError("fixed action records changed")
                check_pair()
                check()

            validate()
            ident = {
                "policy_id": policy_id,
                "carrier_protocol_id": carrier_id,
                "fund_code": fund_code,
                "target_date": target.isoformat(),
                "cycle_id": cycle["registry"]["cycle_id"],
                "cycle_sha256": directories._digest(cycle),
                "policy_event_sha256": event["event_sha256"],
                "policy_final_sha256": final["final_sha256"],
                "decision": {
                    "reason": reason,
                    "deadline": deadline.isoformat(),
                    "observed_at": now.isoformat(),
                },
            }
            prior, _, _ = records(session.ledger, now)
            for row in prior.values():
                old = row["identity"]
                if (old["policy_id"], old["fund_code"], old["target_date"]) == (
                    policy_id,
                    fund_code,
                    target.isoformat(),
                ):
                    ident["decision"]["observed_at"] = old["decision"]["observed_at"]
            result = evidence._save(
                session, _EVENTS, _OBSERVATIONS, _FINALS, ident, deadline, check, validate
            )
            return {
                **result,
                "independent_time_authentication": "unknown",
                "observation_durability_authentication": "unknown",
            }
