# 功能概述：核对影子建议在已取得净值日上的日度快照覆盖。
# 代码库关系：消费已验证刷新批次、期限绑定、模拟订单及日度快照；由期限监督编排调用。
# 输入输出与副作用：纯计算；只报告批次实际包含的日期及本机证据，不补造历史观察。

from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

from .paper import _close, _instant

_ZONE = ZoneInfo("Asia/Shanghai")


def assess_coverage(
    item, timeline, batch, original, exit_order, *, observed_at, control_order=None
):
    """比较持有期内实际取得的净值与当日已保存快照。"""
    common = {
        "scope": "dates_present_in_locally_verified_refresh_batch",
        "outside_batch_coverage": "unknown",
        "official_publication_completeness": "unknown",
        "raw_nav_association": "unknown",
        "order_authentication": "unverified_local_order_state",
        "exit_position_coverage": "unknown",
        "daily_completion": "unknown",
    }
    try:
        now = _instant(observed_at)
        if item["action"] not in {"buy", "sell"} or not isinstance(original, dict):
            raise ValueError("original order identity unavailable")
        if (
            original["order_id"] != item["order_id"]
            or original["fund_code"] != item["fund_code"]
            or original["side"] != item["action"]
            or original["prediction_id"] != item["prediction_id"]
            or original["execution_date"] != item["target_date"]
        ):
            raise ValueError("original order scope mismatch")
        if original.get("status") not in {"executed", "confirmed", "awaiting_payment", "paid"}:
            return {**common, "status": "waiting", "reason": "entry_not_executed", "dates": []}
        start = date.fromisoformat(original["execution_date"])
        submitted_at = _instant(original["submitted_at"])
        executed_at = _instant(original["executed_recorded_at"])
        if not submitted_at <= executed_at <= now:
            raise ValueError("original order execution time invalid")
        if batch.get("status") != "available":
            return {
                **common,
                "status": "unknown" if batch.get("status") == "unknown" else "waiting",
                "reason": batch.get("reason", "refresh_batch_unavailable"),
                "dates": [],
            }
        fund_coverage = batch["coverage"][item["fund_code"]]
        if fund_coverage.get("status") != "available":
            return {**common, "status": "waiting", "reason": "fund_nav_unavailable", "dates": []}
        history = [row for row in batch["history"] if row.get("fund_code") == item["fund_code"]]
        values = {}
        for row in history:
            day = date.fromisoformat(row["nav_date"])
            value = Decimal(str(row["nav"]))
            if day in values or not value.is_finite() or value <= 0:
                raise ValueError("batch NAV identity invalid")
            values[day] = value
        if not values:
            return {**common, "status": "waiting", "reason": "batch_history_empty", "dates": []}
        latest = date.fromisoformat(fund_coverage["nav_date"])
        if latest != max(values) or values[latest] != Decimal(str(fund_coverage["nav"])):
            raise ValueError("batch coverage and history differ")
        terminal = exit_order if item["action"] == "buy" else control_order
        end = latest
        end_basis = "latest_batch_nav"
        if terminal is not None:
            if terminal.get("status") in {"executed", "awaiting_payment", "paid"}:
                if (
                    terminal.get("fund_code") != item["fund_code"]
                    or terminal.get("side") != "sell"
                    or terminal.get("prediction_id") != item["prediction_id"]
                    or not isinstance(terminal.get("order_id"), str)
                    or not terminal["order_id"]
                ):
                    raise ValueError("exit order scope mismatch")
                if (
                    not _instant(terminal["submitted_at"])
                    <= _instant(terminal["executed_recorded_at"])
                    <= now
                ):
                    raise ValueError("exit order execution time invalid")
                exit_date = date.fromisoformat(terminal["execution_date"])
                if exit_date < start:
                    raise ValueError("exit precedes entry")
                end = min(end, exit_date)
                end_basis = "executed_exit_or_latest_batch_nav"
            elif terminal.get("status") != "pending":
                raise ValueError("exit order status unavailable")
        if end < start:
            return {
                **common,
                "status": "waiting",
                "reason": "entry_nav_not_available",
                "batch_history_start": min(values).isoformat(),
                "batch_history_end": latest.isoformat(),
                "dates": [],
            }
        expected = sorted(day for day in values if start <= day <= end)
        if not expected:
            return {
                **common,
                "status": "waiting",
                "reason": "window_history_unavailable",
                "batch_history_start": min(values).isoformat(),
                "batch_history_end": latest.isoformat(),
                "dates": [],
            }
        snapshots = timeline["observations"]
        output = []
        for day in expected:
            rows = [row for row in snapshots if row.get("valuation_date") == day.isoformat()]
            result = {"nav_date": day.isoformat(), "status": "missing"}
            if rows:
                try:
                    rows = sorted(rows, key=lambda row: row["version"])
                    if len({row["version"] for row in rows}) != len(rows) or any(
                        _instant(after["captured_at"]) < _instant(before["captured_at"])
                        for before, after in zip(rows, rows[1:])
                    ):
                        raise ValueError("snapshot version or time order invalid")
                    snapshot = rows[-1]
                    nav = snapshot["input_nav"]
                    captured = _instant(snapshot["captured_at"])
                    if (
                        snapshot.get("calculation_verified") is not True
                        or snapshot.get("source_file_integrity") != "verified"
                    ):
                        raise ValueError("snapshot or source unavailable")
                    if not isinstance(nav, dict):
                        result["status"] = "missing_nav"
                    else:
                        observed = _instant(nav["observed_at"])
                        value = Decimal(str(nav["nav"]))
                        if (
                            nav["fund_code"] != item["fund_code"]
                            or nav["nav_date"] != day.isoformat()
                            or not _close(day) <= observed <= captured <= now
                            or captured < executed_at
                            or not value.is_finite()
                            or value <= 0
                        ):
                            raise ValueError("snapshot NAV identity or time invalid")
                        result.update(
                            status="matched_value"
                            if value == values[day]
                            else "revision_or_conflict",
                            snapshot_captured_at=snapshot["captured_at"],
                            snapshot_source_sha256=snapshot.get("source_sha256"),
                            latest_snapshot_lag_days=(captured.astimezone(_ZONE).date() - day).days,
                        )
                except (ValueError, KeyError, TypeError, AttributeError, InvalidOperation) as exc:
                    result.update(status="unknown", reason=str(exc))
            output.append(result)
        counts = Counter(row["status"] for row in output)
        capture_timing = Counter(
            "same_calendar_day" if row["latest_snapshot_lag_days"] == 0 else "later_calendar_day"
            for row in output
            if "latest_snapshot_lag_days" in row
        )
        if timeline.get("status") == "unknown" or counts["unknown"]:
            status = "unknown"
        elif any(counts[key] for key in ("missing", "missing_nav", "revision_or_conflict")):
            status = "waiting"
        else:
            status = "observed"
        return {
            **common,
            "status": status,
            "batch_history_start": min(values).isoformat(),
            "batch_history_end": latest.isoformat(),
            "holding_start": start.isoformat(),
            "checked_through": end.isoformat(),
            "end_basis": end_basis,
            "counts": dict(counts),
            "latest_snapshot_capture_timing": dict(capture_timing),
            "dates": output,
        }
    except (ValueError, KeyError, TypeError, AttributeError, InvalidOperation) as exc:
        return {
            **common,
            "status": "unknown",
            "reason": "coverage_unavailable",
            "detail": str(exc),
            "dates": [],
        }
