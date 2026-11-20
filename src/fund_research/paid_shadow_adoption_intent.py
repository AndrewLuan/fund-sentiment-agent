# 功能概述：将已复核采用研究映射到后续建议的候选模拟意图。
# 主要职责：propose_intent 校验存证、政策、未来计划和信号的目标、模型与时序。
# 代码库关系：复用 adoption_archive、adoption_policy 与 paid_shadow_future 的现有证明。
# 输入输出与副作用：重验可能归档到账复核；只返回候选意图，不写订单或切换主策略。
# 现金、持仓、未来账户绑定及跨进程时间真实性由后续模拟执行层核验。

import sqlite3

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_archive as archives
from . import paid_shadow_adoption_comparison as comparison
from . import paid_shadow_adoption_policy as policies
from . import paid_shadow_future as future
from .paper import _instant


def _horizon_terms(plan_result):
    """比较期限和费用规则；窗口日期由各自的事前计划单独校验。"""
    policy = plan_result["event"]["identity"]["horizon_policy"]
    if not isinstance(policy, dict) or not {
        "schema_version",
        "start_at",
        "end_date",
        "funds",
        "holding_sessions",
        "exit_submission_cutoff",
    }.issubset(policy):
        raise ValueError("horizon_policy_unavailable")
    return {key: value for key, value in policy.items() if key not in {"start_at", "end_date"}}


def propose_intent(session, *, assessment_id, signal_id, historical=False, include_evidence=False):
    """对实际后续信号输出候选动作；未知、逾期和身份不符保留原因。"""
    common = {
        "scope": "independent_simulation_proposal",
        "order_authorized": False,
        "main_strategy_authorized": False,
        "portfolio_constraints_verified": False,
        "independent_time_authentication": "unknown",
    }
    try:
        with session.lock, session.ledger.lock:
            saved = archives.read_assessment(session, assessment_id)
            if saved.get("status") != "locally_recorded":
                return {**common, "status": "unknown", "reason": "assessment_unavailable"}
            event = saved["event"]
            identity = event["identity"]
            now = _instant(session.clock())
            events, _, finals = proofs._records(session.ledger, now, *archives._EVENTS)
            if events.get(event["event_id"]) != event or event["event_id"] not in finals:
                raise ValueError("assessment_final_unavailable")
            sync = [
                item
                for item in session.ledger._read(archives._EVENTS[2] + "_sync_observations")
                if item["event_id"] == event["event_id"]
            ]
            if len(sync) != 1:
                raise ValueError("assessment_sync_unavailable")
            policy = policies.read_policy(session, identity["policy_id"])
            if policy.get("status") != "locally_recorded":
                raise ValueError("adoption_policy_unavailable")
            old = future.FuturePlan.model_validate(policy["event"]["identity"]["plan"])
            rules = policies.PolicyRequest.model_validate(policy["event"]["identity"]["policy"])
            prior = future.read_plan(session, policy["event"]["identity"]["policy_id"])
            if (
                prior.get("status") != "locally_recorded"
                or prior["event"]["identity"]["plan"] != policy["event"]["identity"]["plan"]
            ):
                raise ValueError("evaluated_plan_unavailable")
            signal = future.read_signal(session, signal_id)
            if signal.get("status") != "locally_recorded":
                return {**common, "status": "unknown", "reason": "signal_unavailable"}
            signal_identity = signal["event"]["identity"]
            current = future.read_plan(session, signal_identity["plan_id"])
            if current.get("status") != "locally_recorded":
                raise ValueError("signal_plan_unavailable")
            spec = future.FuturePlan.model_validate(current["event"]["identity"]["plan"])
            payload = signal_identity["signal"]
            start = _instant(identity["target_date"])
            if (
                spec.model_id != old.model_id
                or spec.action != old.action
                or spec.target != old.target
                or _horizon_terms(current) != _horizon_terms(prior)
                or set(spec.fund_codes) != set(old.fund_codes)
                or signal_identity["fund_code"] not in spec.fund_codes
                or payload["model_id"] != spec.model_id
                or payload["target"] != spec.target
                or _instant(spec.start_at) < start
                or _instant(payload["information_cutoff"]) < start
                or _instant(sync[0]["observed_at"])
                >= _instant(signal_identity["decision"]["observed_at"])
            ):
                raise ValueError("future_signal_scope_or_time_mismatch")
            deadline = _instant(signal_identity["decision"]["deadline"])
            if _instant(session.clock()) >= deadline and not historical:
                return {**common, "status": "expired", "reason": "signal_deadline_passed"}
            probability = comparison._decimal(payload["model_probability"])
            nav_probability = comparison._decimal(payload["features"]["p_up"])
            threshold = comparison._decimal(rules.threshold)
            if not 0 <= probability <= 1 or not 0 <= nav_probability <= 1:
                raise ValueError("signal_probability_invalid")
            return {
                **common,
                "status": "proposed",
                "assessment_id": assessment_id,
                "signal_id": signal_id,
                "plan_id": signal_identity["plan_id"],
                "binding_id": signal_identity["binding_id"],
                "fund_code": signal_identity["fund_code"],
                "target_date": signal_identity["target_date"],
                "prediction_id": payload["prediction_id"],
                "original_action": spec.action,
                "candidate_action": spec.action if probability >= threshold else "hold",
                "probability": str(probability),
                "nav_p_up": str(nav_probability),
                "threshold": str(threshold),
                "deadline": deadline.isoformat(),
                **(
                    {
                        "evidence": {
                            "assessment": event,
                            "policy": policy["event"],
                            "signal": signal["event"],
                        }
                    }
                    if include_evidence
                    else {}
                ),
            }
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
        return {
            **common,
            "status": "unknown",
            "reason": "proposal_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        }
