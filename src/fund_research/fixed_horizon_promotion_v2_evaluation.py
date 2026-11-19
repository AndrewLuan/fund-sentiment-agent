"""只读组合通用 v2 配对政策、机会、案例及收益风险证据。

evaluate_promotion 保留完整基金和目标日分母，逐项复核固定动作、账户净值、
已到账批次和事前登记的评价身份。所有运行结果属于本机模拟研究，输入来源、
独立时间和历史数值上下文按各自证明状态报告；入口不更改主账户或策略。
"""

from copy import deepcopy
from datetime import date
from zoneinfo import ZoneInfo

from . import fixed_horizon_paired_cases as cases
from . import fixed_horizon_paired_discovery as discovery
from . import fixed_horizon_promotion as assessment
from . import fixed_horizon_promotion_opportunities as opportunities
from . import fixed_horizon_promotion_v2 as policies
from . import provisional_paired_live_evaluation as valuations
from . import provisional_paired_store as paired
from . import provisional_paired_terminal_evaluation as terminal
from .paper import _instant


def _case_inputs(audit, states, grid):
    verified = {
        (row["fund_code"], row["target_nav_date"]): row["record_id"]
        for row in grid["opportunities"]
        if row["status"] == "verified"
    }
    by_arm = {state["policy"]["arm"]: state for state in states.values()}
    if set(by_arm) != {"baseline", "candidate"} or set(audit["arms"]) != set(by_arm):
        raise ValueError("paired arms unavailable")
    result = {}
    for arm, state in by_arm.items():
        orders = {row["order_id"]: row for row in state["orders"]}
        if len(orders) != len(state["orders"]):
            raise ValueError("paired order identity duplicated")
        result[arm] = []
        for batch in audit["arms"][arm]["batches"]:
            buy = orders.get(batch["buy_order_id"])
            proof = batch.get("buy_proof") or {}
            if (
                buy is None
                or buy.get("side") != "buy"
                or buy.get("fund_code") != batch["fund_code"]
                or proof.get("kind") != "fixed_daily"
                or proof.get("order_id") != buy["order_id"]
                or verified.get((buy["fund_code"], buy["execution_date"])) != proof.get("action_id")
            ):
                raise ValueError("completed case action or opportunity unavailable")
            result[arm].append(
                {
                    "case_id": batch["buy_order_id"],
                    "fund_code": buy["fund_code"],
                    "target_nav_date": buy["execution_date"],
                    "status": batch["status"],
                    "net_profit": batch["ledger_profit_exact"],
                    "buy_amount": buy["amount"],
                }
            )
    return result


def _stable_audit(value):
    value = deepcopy(value)
    value.pop("observed_at", None)
    for arm in value.get("arms", {}).values():
        arm.pop("as_of", None)
    return value


def _stable_discovery(value):
    value = deepcopy(value)
    value.pop("observed_at", None)
    return value


def evaluate_promotion(session, paired_path, *, promotion_id, binding_id):
    """只读评价已事前绑定实现的 v2 双臂模拟研究。"""
    from . import fixed_horizon_promotion_evaluator_binding as bindings

    boundary = {
        "scope": "local_paired_simulation",
        "execution_authorized": False,
        "formal_model_authorization": False,
        "source_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "independent_time_authentication": "unknown",
        "transitive_dependency_authentication": "unknown",
        "runtime_source_equivalence": "unknown",
        "noncooperative_write_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        **policies.lots.local_lot_terms_boundary(),
    }
    try:
        with session.lock, session.ledger.lock:
            proof = policies.read_promotion(session, paired_path, promotion_id)
            implementation = bindings.read_binding(session, paired_path, binding_id)
            if proof.get("status") != "registered" or implementation.get("status") != "registered":
                return {
                    **boundary,
                    "status": "waiting",
                    "reason": "precommitted_evaluation_unavailable",
                }
            if implementation["binding"]["promotion_id"] != promotion_id:
                raise ValueError("evaluation binding policy mismatch")
            event = proof["event"]
            policy = event["identity"]["promotion"]
            bindings._automatic_lead(
                session,
                policy,
                _instant(session.clock()),
                implementation["binding"]["implementation"],
            )
            if _instant(session.clock()).astimezone(
                ZoneInfo("Asia/Shanghai")
            ).date() <= date.fromisoformat(policy["end_date"]):
                return {**boundary, "status": "waiting", "reason": "comparison_window_open"}
            before = paired.inspect(paired_path, clock=session.clock)
            listing = discovery.discover_fixed_paired(session)
            matches = [
                row
                for row in listing["carriers"]
                if row["carrier_protocol_id"] == policy["carrier_protocol_id"]
            ]
            if listing["registry_status"] != "verified" or len(matches) != 1:
                raise ValueError("fixed carrier discovery unavailable")
            carrier = matches[0]
            if (
                carrier["policy_id"] != policy["fixed_policy_id"]
                or carrier["state"] != "active"
                or carrier["binding_status"] != "ready"
                or carrier["executor_identity_status"] != "matching"
                or carrier["activity"] is None
            ):
                raise ValueError("fixed carrier or policy identity unavailable")
            activity = carrier["activity"]
            grid = opportunities.project_opportunities(
                policy["fixed_policy"],
                actions=activity["actions"],
                skips=activity["skips"],
                result_verification=activity["result_verification"],
            )
            audit = cases.audit_fixed_paired_cases(session, paired_path)
            if (
                audit["policy_id"] != policy["fixed_policy_id"]
                or audit["protocol_id"] != policy["carrier_protocol_id"]
            ):
                raise ValueError("fixed case audit identity changed")
            valuation_cutoff = _instant(session.clock())
            observed = valuations.evaluate_saved_paired(
                session, paired_path, as_of=valuation_cutoff
            )
            final = terminal.evaluate_paired_terminal(session, paired_path)
            if final.get("status") != "observed":
                return {
                    **boundary,
                    "status": "waiting",
                    "reason": "terminal_liquidation_unavailable",
                    "terminal": final,
                    "opportunity_coverage": grid,
                }
            inputs = _case_inputs(audit, before["accounts"], grid)
            result = assessment.assess_local_snapshot(
                policy,
                points=observed,
                terminal=final,
                cases_by_arm=inputs,
                opportunities=grid["opportunities"],
                now=session.clock(),
            )
            after = paired.inspect(paired_path, clock=session.clock)
            if any(
                before[key] != after[key] for key in ("identity", "identity_sha256", "accounts")
            ):
                raise ValueError("paired account changed during evaluation")
            if _stable_audit(cases.audit_fixed_paired_cases(session, paired_path)) != _stable_audit(
                audit
            ):
                raise ValueError("fixed case evidence changed during evaluation")
            if _stable_discovery(discovery.discover_fixed_paired(session)) != _stable_discovery(
                listing
            ):
                raise ValueError("opportunity evidence changed during evaluation")
            if (
                valuations.evaluate_saved_paired(session, paired_path, as_of=valuation_cutoff)
                != observed
            ):
                raise ValueError("valuation evidence changed during evaluation")
            if (
                policies.read_promotion(session, paired_path, promotion_id) != proof
                or bindings.read_binding(session, paired_path, binding_id) != implementation
            ):
                raise ValueError("promotion or evaluator binding changed")
            bindings._automatic_lead(
                session,
                policy,
                _instant(session.clock()),
                implementation["binding"]["implementation"],
            )
            return {
                **result,
                **boundary,
                "input_authentication": "local_controlled_records",
                "promotion_id": promotion_id,
                "evaluation_binding_id": binding_id,
                "opportunity_coverage": grid,
                "terminal": final,
            }
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        return {
            **boundary,
            "status": "unknown",
            "reason": "promotion_evidence_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        }
