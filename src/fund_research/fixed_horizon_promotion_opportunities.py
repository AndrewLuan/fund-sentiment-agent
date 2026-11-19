"""构造固定期限双臂研究的完整基金和目标日机会网格。

project_opportunities 将调用方提供的动作和跳过观察映射到冻结日历；逐格保留
已执行、跳过、缺失、逾期和未知状态。它不读取账本或认证输入，运行时调用方
需要独立复核策略、动作、账户与观察证明。
"""

from . import fixed_horizon_paired_policy as mapping
from . import fixed_horizon_promotion as promotion


def project_opportunities(policy, *, actions, skips, result_verification):
    """对固定窗口中的每只基金和目标日生成一个调用方声明的状态。"""
    policy = mapping.FixedHorizonPairedPolicy.model_validate(policy)
    if result_verification not in {"verified", "unknown"}:
        raise ValueError("invalid action result verification")
    if not isinstance(actions, list) or not isinstance(skips, list):
        raise ValueError("invalid opportunity observations")
    expected = promotion._opportunity_grid(policy)
    if not expected:
        raise ValueError("empty opportunity window")
    observed, identifiers = {}, set()
    for kind, entries in (("action", actions), ("skip", skips)):
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("invalid opportunity observation")
            key = (entry["fund_code"], entry["target_date"])
            if key not in expected or key in observed:
                raise ValueError("opportunity outside window or duplicated")
            if kind == "action":
                status = entry.get("status")
                if status not in {"applied", "pending", "unknown", "expired"}:
                    raise ValueError("invalid opportunity action status")
                if status == "applied" and (
                    entry.get("observation_status") == "observed"
                    and result_verification == "verified"
                ):
                    outcome = "verified"
                elif status == "expired":
                    outcome = "late"
                else:
                    outcome = "unknown"
                identifier = entry.get("action_id")
            else:
                outcome = "skipped" if entry.get("observation_status") == "observed" else "unknown"
                identifier = entry.get("skip_id")
            if not isinstance(identifier, str) or not identifier or identifier in identifiers:
                raise ValueError("opportunity identity unavailable")
            identifiers.add(identifier)
            observed[key] = {
                "fund_code": key[0],
                "target_nav_date": key[1],
                "status": outcome,
                "kind": kind,
                "record_id": identifier,
                "reason": entry.get("reason") or entry.get("error"),
            }
    rows = [
        observed.get(key, {"fund_code": key[0], "target_nav_date": key[1], "status": "missing"})
        for key in sorted(expected)
    ]
    return {
        "schema": "fixed_horizon_promotion_opportunities_v2",
        "input_authentication": "caller_supplied",
        "expected_opportunities": len(rows),
        "opportunities": rows,
        "independent_time_authentication": "unknown",
        "formal_model_authorization": False,
        "execution_authorized": False,
    }
