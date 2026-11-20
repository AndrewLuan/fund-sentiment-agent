# 功能概述：在审计方法变化后重新复核已确认的历史影子案例。
# 主要职责：发现旧方法的最新正负案例，调用原归档器追加当前方法版本并报告结果。
# 代码库关系：复用 shadow_counterfactual_archive 的版本链、时间校验和写后证明。
# 输入输出与副作用：只向独立研究账本追加实际复核版本；原记录与预测保持原样。

from . import paired_portfolio_protocol as directories
from . import shadow_counterfactual_archive as archive
from .paper import _instant


def _has_confirmed_stale_ancestor(event, events, confirmations, current):
    previous = event.get("previous_event_id")
    while previous:
        ancestor = events.get(previous)
        if ancestor is None:
            return False
        case = ancestor["case"]
        if previous not in confirmations or case.get("status") == "unknown":
            previous = ancestor.get("previous_event_id")
            continue
        return (
            case.get("status") == "observed"
            and case.get("binary_label") in (0, 1)
            and case.get("archive_method_sha256") != current
        )
    return False


def rearchive_stale(session):
    """逐项复核已确认旧方法案例；新确认时间用于之后的训练截止检查。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        try:
            now = _instant(session.clock())
            current = archive._source_hash()
            if current != archive._LOADED_SOURCE:
                raise ValueError("archive source changed after loading")
            latest, receipts, confirmations = archive._records(session.ledger, now)
            archive._sync_existing(session.ledger, (latest, receipts, confirmations), check)
            events = {event["event_id"]: event for event in session.ledger._read(archive._EVENTS)}
        except Exception as exc:
            return {
                "status": "unknown",
                "reason": "archive_discovery_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "items": [],
            }
        items = []
        for key, event in sorted(latest.items()):
            case = event["case"]
            stale = (
                case.get("status") == "observed"
                and case.get("binary_label") in (0, 1)
                and case.get("archive_method_sha256") != current
            )
            retry_unknown = case.get("status") == "unknown" and _has_confirmed_stale_ancestor(
                event, events, confirmations, current
            )
            incomplete_current = (
                case.get("status") == "observed"
                and case.get("archive_method_sha256") == current
                and (event["event_id"] not in receipts or event["event_id"] not in confirmations)
                and _has_confirmed_stale_ancestor(event, events, confirmations, current)
            )
            if not stale and not retry_unknown and not incomplete_current:
                continue
            event_id = event["event_id"]
            if stale and (event_id not in receipts or event_id not in confirmations):
                items.append(
                    {
                        "scenario_key": key,
                        "status": "waiting",
                        "reason": "prior_confirmation_unavailable",
                    }
                )
                continue
            try:
                result = archive.archive_scenario(
                    session,
                    scenario_key=key,
                    fresh_review=event_id in receipts and event_id not in confirmations,
                )
                body = result["event"]["case"]
                items.append(
                    {
                        "scenario_key": key,
                        "status": "observed" if body["status"] == "observed" else "unknown",
                        "prior_event_id": event_id,
                        "event_id": result["event"]["event_id"],
                        "case_status": body["status"],
                        "reason": body.get("reason"),
                        "created": result["created"],
                        "label_available_at": result["label_available_at"],
                    }
                )
            except Exception as exc:
                items.append(
                    {
                        "scenario_key": key,
                        "status": "unknown",
                        "reason": "rearchive_unavailable",
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )
        return {
            "status": "partial"
            if any(row["status"] == "unknown" for row in items)
            else "waiting"
            if any(row["status"] == "waiting" for row in items)
            else "observed",
            "method_sha256": current,
            "items": items,
            "formal_model_authorization": False,
        }
