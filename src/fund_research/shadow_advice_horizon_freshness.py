# 功能概述：比较影子建议的日度快照与最近已验证净值批次。
# 代码库关系：消费已有绑定、订单、快照和批次覆盖结果；由期限监督编排调用。
# 输入输出与副作用：纯计算，不获取净值、不修改快照或推断尚未发布的净值。

from datetime import date
from decimal import Decimal, InvalidOperation

from .paper import _close, _instant


def assess_freshness(item, timeline, batch, original, exit_order, *, control_order=None):
    """报告该场景相对最近可用批次的快照状态。"""
    common = {
        "scope": "latest_locally_verified_refresh_batch",
        "official_publication_completeness": "unknown",
        "intermediate_date_coverage": "unknown",
        "payment_authentication": "unverified_local_order_state",
        "raw_nav_association": "unknown",
    }
    try:
        if original is None:
            return {**common, "status": "unknown", "reason": "original_order_unavailable"}
        ended = (
            exit_order is not None and exit_order.get("status") == "paid"
            if item["action"] == "buy"
            else original.get("status") == "paid"
            and control_order is not None
            and control_order.get("status") == "paid"
        )
        if original.get("status") not in {"executed", "confirmed", "awaiting_payment", "paid"}:
            return {**common, "status": "waiting", "reason": "entry_not_executed"}
        if ended:
            common = {**common, "scope": "exit_date_local_verified_snapshot"}
            final_order = exit_order if item["action"] == "buy" else control_order
            nav_date = date.fromisoformat(final_order["execution_date"])
            coverage = None
        else:
            if batch.get("status") != "available":
                return {
                    **common,
                    "status": "unknown" if batch.get("status") == "unknown" else "waiting",
                    "reason": batch.get("reason", "refresh_batch_unavailable"),
                }
            coverage = batch["coverage"][item["fund_code"]]
            if coverage.get("status") != "available":
                reports = [
                    row
                    for row in batch.get("batch", {}).get("results", [])
                    if row.get("fund_code") == item["fund_code"]
                ]
                detail = reports[0] if len(reports) == 1 else None
                return {
                    **common,
                    "status": "waiting",
                    "reason": "fund_nav_unavailable",
                    "capture_detail": detail,
                }
            nav_date = date.fromisoformat(coverage["nav_date"])
        if nav_date < date.fromisoformat(item["target_date"]):
            return {
                **common,
                "status": "waiting",
                "reason": "entry_nav_not_available",
                "latest_nav_date": nav_date.isoformat(),
            }
        if timeline.get("status") == "unknown":
            return {
                **common,
                "status": "unknown",
                "reason": "daily_observation_unavailable",
                "latest_nav_date": nav_date.isoformat(),
            }
        rows = [
            row
            for row in timeline["observations"]
            if row.get("valuation_date") == nav_date.isoformat()
        ]
        if not rows:
            return {
                **common,
                "status": "waiting",
                "reason": "latest_nav_snapshot_missing",
                "latest_nav_date": nav_date.isoformat(),
            }
        rows = sorted(rows, key=lambda row: row["version"])
        if len({row["version"] for row in rows}) != len(rows) or any(
            _instant(after["captured_at"]) < _instant(before["captured_at"])
            for before, after in zip(rows, rows[1:])
        ):
            raise ValueError("daily snapshot version or time order invalid")
        latest = rows[-1]
        if latest.get("calculation_verified") is not True:
            return {
                **common,
                "status": "unknown",
                "reason": "daily_snapshot_unverified",
                "latest_nav_date": nav_date.isoformat(),
            }
        nav = latest.get("input_nav") if ended else latest["result"].get("nav")
        if not isinstance(nav, dict):
            return {
                **common,
                "status": "waiting",
                "reason": "daily_snapshot_without_nav",
                "latest_nav_date": nav_date.isoformat(),
            }
        if latest.get("source_file_integrity") != "verified":
            return {
                **common,
                "status": "unknown",
                "reason": "daily_source_unavailable",
                "latest_nav_date": nav_date.isoformat(),
            }
        if nav.get("fund_code") != item["fund_code"] or nav.get("nav_date") != nav_date.isoformat():
            raise ValueError("daily NAV identity mismatch")
        if ended:
            if (
                not _close(nav_date)
                <= _instant(nav["observed_at"])
                <= _instant(latest["captured_at"])
            ):
                raise ValueError("final snapshot NAV time invalid")
            if _instant(final_order["executed_recorded_at"]) > _instant(latest["captured_at"]):
                raise ValueError("final snapshot precedes exit execution")
            if Decimal(str(nav["nav"])) != Decimal(str(final_order["nav"])):
                return {
                    **common,
                    "status": "waiting",
                    "reason": "final_nav_revision_pending",
                    "latest_nav_date": nav_date.isoformat(),
                }
            return {
                **common,
                "status": "ended",
                "reason": "simulation_payments_completed_with_final_snapshot",
                "latest_nav_date": nav_date.isoformat(),
                "snapshot_captured_at": latest["captured_at"],
            }
        if latest.get("source_sha256") != coverage["source_sha256"]:
            return {
                **common,
                "status": "waiting",
                "reason": "latest_batch_snapshot_missing",
                "latest_nav_date": nav_date.isoformat(),
            }
        if Decimal(str(nav["nav"])) != Decimal(str(coverage["nav"])):
            return {
                **common,
                "status": "waiting",
                "reason": "daily_nav_revision_pending",
                "latest_nav_date": nav_date.isoformat(),
            }
        return {
            **common,
            "status": "current",
            "reason": None,
            "latest_nav_date": nav_date.isoformat(),
            "snapshot_captured_at": latest["captured_at"],
        }
    except (ValueError, KeyError, TypeError, AttributeError, InvalidOperation) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "freshness_unavailable",
            "detail": str(exc),
        }
