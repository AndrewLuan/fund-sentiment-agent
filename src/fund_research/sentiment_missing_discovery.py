"""发现既有缺证政策和决策，逐条交给原业务入口复验以支持中断恢复。"""

from . import sentiment_missing_decision as decisions
from . import sentiment_missing_policy as policies


def list_missing_records(session):
    """返回已有记录的身份及当前核验状态，不重放申请或修补证明。"""
    with session.lock, session.ledger.lock:
        now = policies._instant(session.clock())
        policy_events, _, _ = policies._all(session.ledger, now)
        decision_events, _, _ = decisions.proofs._records(
            session.ledger, now, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS
        )
        output = {"policies": [], "decisions": []}
        for events, key, reader in (
            (policy_events, "policies", policies.read_missing_policy),
            (decision_events, "decisions", decisions.read_missing_decision),
        ):
            for event in sorted(events.values(), key=lambda item: item["record_id"]):
                identity = event["identity"]
                row = {"record_id": event["record_id"], "status": "unknown"}
                if key == "decisions":
                    row.update(
                        cycle_id=identity["cycle_id"],
                        fund_code=identity["fund_code"],
                        target_date=identity["target_date"],
                    )
                try:
                    result = reader(session, event["record_id"])
                    row["status"] = result["status"]
                    if result.get("reason"):
                        row["reason"] = result["reason"]
                except (ValueError, OSError) as exc:
                    row["reason"] = str(exc)
                output[key].append(row)
        if policies._instant(session.clock()) < now:
            raise ValueError("missing-evidence discovery clock moved backwards")
        return output
