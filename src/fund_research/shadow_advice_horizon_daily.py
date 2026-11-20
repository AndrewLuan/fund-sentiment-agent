# 功能概述：汇集单条影子建议的既有日度监督快照。
# 代码库关系：复用 daily_supervision 的账户读取、计算复核和来源文件哈希检查。
# 输入输出与副作用：只读返回逐版本结果；到账净利与原始净值关联留待独立审计。

from . import daily_supervision as daily
from . import shadow_advice_horizon_binding as bindings
from .paper import _instant


def _snapshot_belongs(snapshot, current, item):
    """交叉核对快照所含订单及假设持仓的稳定身份。"""
    try:
        inputs = snapshot["inputs"]
        state = inputs["state"]
        if state["account_id"] != item["scenario_id"]:
            return False
        before = [order for order in state["orders"] if order["order_id"] == item["order_id"]]
        actual = [order for order in current["orders"] if order["order_id"] == item["order_id"]]
        if len(before) != 1 or len(actual) != 1:
            return False
        keys = (
            "order_id",
            "side",
            "fund_code",
            "prediction_id",
            "execution_date",
            "submitted_at",
            "rules",
        )
        if any(before[0].get(key) != actual[0].get(key) for key in keys):
            return False
        if (
            before[0]["side"] != item["action"]
            or before[0]["fund_code"] != item["fund_code"]
            or before[0]["prediction_id"] != item["prediction_id"]
            or before[0]["execution_date"] != item["target_date"]
            or _instant(before[0]["submitted_at"]) != _instant(item["order_submitted_at"])
            or _instant(snapshot["captured_at"]) < _instant(before[0]["submitted_at"])
        ):
            return False
        amount_field = "amount" if item["action"] == "buy" else "units"
        if before[0].get(amount_field) != actual[0].get(amount_field):
            return False
        nav = inputs.get("nav")
        if nav is not None and (
            not isinstance(nav, dict) or nav.get("fund_code") != item["fund_code"]
        ):
            return False
        observed_nav = snapshot["result"].get("nav")
        if observed_nav is not None and (
            not isinstance(observed_nav, dict) or observed_nav.get("fund_code") != item["fund_code"]
        ):
            return False
        if item["action"] == "sell" and state.get("initial_holding") != current.get(
            "initial_holding"
        ):
            return False
        return True
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def observations(session, binding_id):
    """按已固定的建议身份列出其日度价格观察，保留全部版本。"""
    now = _instant(session.clock())
    binding = bindings.read_binding(session, binding_id)
    common = {
        "binding_id": binding_id,
        "scope": "local_shadow_simulation",
        "main_account_win_rate": "excluded",
        "paid_net_profit": "unknown",
        "raw_nav_association": "unknown",
        "independent_time_authentication": "unknown",
    }
    if binding["status"] != "ready":
        return {**common, "status": "unknown", "reason": "binding_unavailable", "observations": []}
    item = binding["event"]["identity"]["binding"]
    kind = "buy" if item["action"] == "buy" else "shadow_sell"
    identity = item["order_id"] if kind == "buy" else item["scenario_id"]
    try:
        view = daily._read_account_snapshots(
            kind, session.root / "shadow.sqlite3", item["scenario_id"], tolerate_invalid=True
        )
        rows = []
        for snapshot in view["snapshots"]:
            result = snapshot.get("result", {})
            key = "buy_order_id" if kind == "buy" else "initial_holding_id"
            if snapshot.get("record_identity") != identity:
                continue
            check = daily.verify_snapshot(kind, snapshot, item["scenario_id"])
            source = daily.verify_source(snapshot.get("inputs", {}).get("source"))
            source_record = snapshot.get("inputs", {}).get("source")
            if (
                result.get(key) != identity
                or _instant(snapshot["captured_at"]) > now
                or not _snapshot_belongs(snapshot, view["state"], item)
            ):
                check = {"verified": False, "reason": "snapshot_identity_or_time_mismatch"}
            public_result = {k: v for k, v in result.items() if k != "final_profit_exact"}
            rows.append(
                {
                    "valuation_date": snapshot.get("record_valuation_date"),
                    "version": snapshot["version"],
                    "captured_at": snapshot["captured_at"],
                    "fingerprint": snapshot["fingerprint"],
                    "calculation_verified": check["verified"],
                    "calculation_reason": check["reason"],
                    "source_file_integrity": source,
                    "source_sha256": source_record.get("sha256")
                    if isinstance(source_record, dict)
                    else None,
                    "input_nav": snapshot.get("inputs", {}).get("nav")
                    if check["verified"]
                    else None,
                    "result": public_result if check["verified"] else None,
                }
            )
        after = _instant(session.clock())
        final = bindings.read_binding(session, binding_id)
        if after < now or final["status"] != "ready" or final["event"] != binding["event"]:
            raise ValueError("binding or clock changed during supervision read")
        verified_count = sum(row["calculation_verified"] for row in rows)
        status = "waiting" if not rows else "observed" if verified_count == len(rows) else "unknown"
        return {
            **common,
            "status": status,
            "reason": "no_daily_snapshot"
            if not rows
            else "unverified_snapshot"
            if status == "unknown"
            else None,
            "action": item["action"],
            "origin": item["origin"],
            "observations": rows,
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {**common, "status": "unknown", "reason": str(exc), "observations": []}
