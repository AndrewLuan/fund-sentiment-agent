# 功能概述：按已事前冻结的政策评价到账影子模型的逐建议动作。
# 主要职责：assess_policy 核验政策、观察窗口及案例覆盖，复用同例净收益比较和冻结门槛。
# 代码库关系：调用 paid_shadow_adoption_policy、paid_shadow_future_evaluation 和比较模块；
# 返回研究结果供后续独立模拟账户使用，策略登记与账户订单由其他入口处理。
# 输入输出与副作用：评价入口可能通过既有研究接口归档到账复核；不提交订单或切换主策略。

from collections import Counter
from decimal import Decimal

from . import paid_shadow_adoption_comparison as comparison
from . import paid_shadow_adoption_policy as policies
from . import paid_shadow_future as future
from . import paid_shadow_future_evaluation as evaluation
from .paper import _instant


def _result(status, **values):
    return {
        "status": status,
        **values,
        "scope": "paired_per_advice_research",
        "main_strategy_authorized": False,
        "order_authorized": False,
        "independent_time_authentication": "unknown",
        "portfolio_constraints_verified": False,
    }


def assess_policy(session, policy_id, *, include_evaluation=False):
    """在未来窗口结束后重验政策及到账覆盖，比较候选和原建议。"""
    try:
        with session.lock, session.ledger.lock:
            registered = policies.read_policy(session, policy_id)
            if registered.get("status") != "locally_recorded":
                return _result("unknown", reason="policy_unavailable", policy=registered)
            identity = registered["event"]["identity"]
            spec = future.FuturePlan.model_validate(identity["plan"])
            rules = policies.PolicyRequest.model_validate(identity["policy"])
            if _instant(session.clock()) < _instant(spec.end_at):
                return _result("waiting", reason="future_window_open")
            result = evaluation.evaluate(session, identity["policy_id"])
            zero_only = (
                result.get("status") == "waiting"
                and result.get("reason") == "no_paid_nonzero_pairs"
                and bool(result.get("outcomes"))
            )
            if result.get("status") != "observed" and not zero_only:
                return _result(
                    "waiting" if result.get("status") == "waiting" else "unknown",
                    reason="future_evaluation_unavailable",
                    evaluation=result,
                )
            view = result["coverage"]
            if (
                view.get("status") != "observed"
                or view.get("plan_id") != identity["policy_id"]
                or result.get("target") != spec.target
            ):
                raise ValueError("evaluation_scope_mismatch")
            rows = view["rows"]
            status_counts = Counter(row["status"] for row in rows)
            incomplete = {
                status: count
                for status, count in status_counts.items()
                if status
                not in {"paid_unverified", "other_action_observed", "no_advice_record_observed"}
            }
            if incomplete:
                return _result(
                    "waiting", reason="coverage_incomplete", status_counts=dict(status_counts)
                )
            paid = [row for row in rows if row["status"] == "paid_unverified"]
            by_binding = {row["binding_id"]: row for row in paid}
            if len(by_binding) != len(paid):
                raise ValueError("duplicate_paid_binding")
            pairs, outcomes = result["paired_cases"], result["outcomes"]
            accounted = [row["binding_id"] for row in pairs] + [
                row["binding_id"] for row in outcomes
            ]
            if len(set(accounted)) != len(accounted) or set(accounted) != set(by_binding):
                raise ValueError("paid_case_coverage_mismatch")
            if any(row.get("status") != "zero_outcome" for row in outcomes):
                return _result("waiting", reason="paid_review_incomplete", outcomes=outcomes)
            for row in pairs:
                source = by_binding[row["binding_id"]]
                if (
                    row.get("fund_code") != source.get("fund_code")
                    or row.get("target_date") != source.get("target_date")
                    or row.get("account_advice_status") != source.get("account_advice_status")
                    or _instant(row["label_observed_at"]) > _instant(result["observed_at"])
                ):
                    raise ValueError("paid_case_identity_or_time_mismatch")
            all_pairs = list(pairs)
            for outcome_row in outcomes:
                if Decimal(outcome_row["net_value_exact"]) != 0:
                    raise ValueError("zero_outcome_value_mismatch")
                source = by_binding[outcome_row["binding_id"]]
                signal = future.read_signal(session, source["signal_id"])
                signal_identity = signal.get("event", {}).get("identity", {})
                if (
                    signal.get("status") != "locally_recorded"
                    or signal_identity.get("plan_id") != identity["policy_id"]
                    or signal_identity.get("binding_id") != outcome_row["binding_id"]
                ):
                    raise ValueError("zero_outcome_signal_unavailable")
                all_pairs.append(
                    {
                        "binding_id": outcome_row["binding_id"],
                        "fund_code": source["fund_code"],
                        "target_date": source["target_date"],
                        "account_advice_status": source["account_advice_status"],
                        "action": spec.action,
                        "target": spec.target,
                        "model_probability": signal_identity["signal"]["model_probability"],
                        "net_value_exact": outcome_row["net_value_exact"],
                        "source_overlap": "unknown",
                    }
                )
            measured = comparison.compare_paid_actions(
                all_pairs, action=spec.action, threshold=rules.threshold
            )
            checked = policies.read_policy(session, policy_id)
            if (
                checked.get("status") != "locally_recorded"
                or checked.get("event") != registered["event"]
            ):
                raise ValueError("policy_changed_during_evaluation")
            if measured["status"] != "observed":
                return _result("waiting", reason="no_paired_cases", evaluation=result)
            enough = (
                measured["case_count"] >= rules.min_cases
                and measured["date_count"] >= rules.min_dates
            )
            gain = Decimal(measured["net_difference_equal_date_decimal"])
            threshold = Decimal(str(rules.min_net_improvement))
            outcome = (
                "insufficient_samples"
                if not enough
                else "research_threshold_reached"
                if gain > 0 and gain >= threshold
                else "research_threshold_not_reached"
            )
            source_counts = Counter(result["source_overlap_counts"])
            if outcomes:
                source_counts["unknown"] += len(outcomes)
            return _result(
                "observed",
                outcome=outcome,
                policy_id=policy_id,
                plan_id=identity["policy_id"],
                comparison=measured,
                status_counts=dict(status_counts),
                zero_outcome_count=len(outcomes),
                source_overlap_counts=dict(source_counts),
                zero_outcome_source_overlap="unknown" if outcomes else "not_applicable",
                blocked_advice_count=view["blocked_count"],
                absence_authentication=view["absence_authentication"],
                corporate_action_coverage=result["corporate_action_coverage"],
                observed_at=result["observed_at"],
                **({"evaluation_snapshot": result} if include_evaluation else {}),
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result(
            "unknown", reason="assessment_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
