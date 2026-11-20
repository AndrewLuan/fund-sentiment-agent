# 功能概述：为固定期限双臂模拟实验事前登记收益、风险及覆盖评价口径。
# 主要职责：register_promotion 复用固定策略和载体完成证明登记不可变协议；
# read_promotion 复验本地绑定；assess_local_snapshot 计算调用方提供数据的暂定建议；
# evaluate_promotion 读取已有配对评价并报告固定执行器案例接入状态。
# 代码库关系：复用 fixed_horizon_paired_evidence 的写后观察与事务锁、
# provisional_paired_live_evaluation 和 provisional_paired_terminal_evaluation。
# 输入输出与副作用：登记只向 Ledger 追加本地协议；评价不写账户或执行策略。
# 现金流、外部来源、公司行为及独立时钟按各自证据范围报告；历史结果不可回填。

import hashlib
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from zoneinfo import ZoneInfo

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_policy as mapping
from . import paired_portfolio_protocol as directories
from . import provisional_paired_daily as daily
from . import provisional_paired_live_evaluation as live_evaluation
from . import provisional_paired_terminal_evaluation as terminal_evaluation
from . import provisional_trade_cases as cases
from .paper import _instant, _offset, _session
from .provisional_comparison_policy import ProvisionalComparisonPolicy

_EVENTS = "fixed_horizon_promotion_events"
_OBSERVATIONS = "fixed_horizon_promotion_observations"
_FINALS = "fixed_horizon_promotion_final_observations"
_ZONE = ZoneInfo("Asia/Shanghai")


def _assessment_source():
    paths = (
        Path(__file__),
        Path(live_evaluation.__file__),
        Path(live_evaluation.evaluation.__file__),
    )
    if terminal_evaluation._source_hash() != terminal_evaluation._LOADED_SOURCE:
        raise ValueError("terminal evaluation implementation changed")
    return {
        "modules": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "terminal_source_sha256": terminal_evaluation._LOADED_SOURCE,
    }


_LOADED_ASSESSMENT_SOURCE = _assessment_source()


def _binding(session, paired_path, fixed_policy_id, reserved, db, view, now):
    assessment_identity = _assessment_source()
    if assessment_identity != _LOADED_ASSESSMENT_SOURCE:
        raise ValueError("promotion evaluation implementation changed")
    events, observations, finals = evidence._records(
        session.ledger,
        now,
        evidence._POLICIES,
        evidence._POLICY_OBSERVATIONS,
        evidence._POLICY_FINALS,
    )
    found = [event for event in events.values() if event["record_id"] == fixed_policy_id]
    if len(found) != 1:
        raise ValueError("fixed policy unavailable")
    event = found[0]
    observation, final = observations.get(event["event_id"]), finals.get(event["event_id"])
    if observation is None or final is None:
        raise ValueError("fixed policy completion unavailable")
    policy = mapping.FixedHorizonPairedPolicy.model_validate(event["identity"]["policy"])
    carrier_id = event["identity"]["carrier_protocol_id"]
    g = guard._read(db, now)
    if (
        g is None
        or g["state"] != "active"
        or g["policy_record_id"] != fixed_policy_id
        or g["policy_event_sha256"] != event["event_sha256"]
        or g["policy_final_sha256"] != final["final_sha256"]
        or g["identity"]["policy"] != event["identity"]["policy"]
        or g["identity"]["store_sha256"] != view["identity_sha256"]
        or g["identity"]["executor_identity"] != event["identity"]["executor_identity"]
        or guard.executor_identity() != g["identity"]["executor_identity"]
        or evidence._source_identity() != event["identity"]["source_identity"]
    ):
        raise ValueError("fixed carrier guard unavailable")
    guard._claim_matches(g, guard._claims(session.ledger, now).get(carrier_id))
    activation = guard._activation(session.ledger, g, now)
    if activation is None:
        raise ValueError("fixed carrier activation unavailable")
    binding = guard._binding(session, paired_path, carrier_id, reserved, db, view, policy)
    if (
        binding["timing_status"] != "before_start"
        or binding["binding"]["sha256"] != event["identity"]["carrier_binding_sha256"]
        or view["identity_sha256"] != event["identity"]["carrier_store_sha256"]
    ):
        raise ValueError("fixed carrier binding changed")
    carrier = ProvisionalComparisonPolicy.model_validate(binding["protocol"]["protocol"])
    # 门槛来自载体的事前冻结配置，日期组以不同目标日计数。
    limits = carrier.evaluation.model_dump(mode="json")
    limits.update(
        min_opportunities=carrier.evaluation.min_completed,
        min_opportunity_dates=max(carrier.evaluation.min_dates, carrier.min_groups),
        max_single_loss=str(carrier.max_single_loss),
    )
    return {
        "fixed_policy_id": fixed_policy_id,
        "policy_event_sha256": event["event_sha256"],
        "policy_final_sha256": final["final_sha256"],
        "guard_sha256": g["guard_sha256"],
        "guard_activation_sha256": activation["observation_sha256"],
        "carrier_protocol_id": carrier_id,
        "carrier_binding_sha256": binding["binding"]["sha256"],
        "carrier_store_sha256": view["identity_sha256"],
        "fixed_policy": policy.model_dump(mode="json"),
        "carrier_policy": carrier.model_dump(mode="json"),
        "executor_identity": event["identity"]["executor_identity"],
        "assessment_identity": assessment_identity,
        "liquidation": event["identity"]["liquidation"],
        "thresholds": limits,
        "opportunity_definition": "timely_fixed_decision_with_both_execution_proofs",
        "opportunity_independence_unit": "target_nav_date",
        "single_loss_scope": "candidate_completed_buy_batch",
        "excess_return_rule": "strictly_positive_and_meets_frozen_minimum",
        "scope": "local_paired_simulation",
    }


def _access(session, paired_path, fixed_policy_id, reserved, db, view):
    now = _instant(session.clock())
    return _binding(session, paired_path, fixed_policy_id, reserved, db, view, now)


def register_promotion(session, paired_path, *, fixed_policy_id):
    """基于已激活固定策略的原门槛，登记未来窗口的本地评价口径。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        with (
            cases._reserve_account(session) as reserved,
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            try:
                source = _access(session, paired_path, fixed_policy_id, reserved, db, view)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return {
                    "status": "waiting",
                    "reason": "fixed_policy_dependency_unavailable",
                    "detail": str(exc),
                    "execution_authorized": False,
                }
            policy = source["fixed_policy"]
            deadline = _instant(policy["start_at"])
            identity = {
                "policy_id": fixed_policy_id,
                "fund_code": "all",
                "target_date": policy["end_date"],
                "decision": {"observed_at": policy["frozen_at"], "deadline": policy["start_at"]},
                "promotion": source,
            }

            def validate():
                if _access(session, paired_path, fixed_policy_id, reserved, db, view) != source:
                    raise ValueError("promotion binding changed")
                check_pair()
                check()

            result = evidence._save(
                session, _EVENTS, _OBSERVATIONS, _FINALS, identity, deadline, check, validate
            )
            result.update(
                scope="local_paired_simulation",
                execution_authorized=False,
                formal_model_authorization=False,
                independent_time_authentication="unknown",
                final_observation_durability_authentication="unknown",
            )
            return result


def read_promotion(session, paired_path, promotion_id):
    """读取并复验已完成的事前晋升评价口径。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations, finals = evidence._records(
            session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS
        )
        found = [event for event in events.values() if event["record_id"] == promotion_id]
        if len(found) != 1:
            raise ValueError("promotion record unavailable")
        event = found[0]
        observation, final = observations.get(event["event_id"]), finals.get(event["event_id"])
        if observation is None or final is None:
            return {"status": "unknown", "reason": "promotion_observation_unavailable"}
        expected = event["identity"]["promotion"]
        with (
            cases._reserve_account(session) as reserved,
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            source = _access(session, paired_path, expected["fixed_policy_id"], reserved, db, view)
            if source != expected:
                raise ValueError("promotion binding changed")
            check_pair()
            check()
        if _instant(session.clock()) < now:
            raise ValueError("promotion clock moved backwards")
        return {
            "status": "registered",
            "event": event,
            "observation": observation,
            "final": final,
            "promotion": expected,
            "execution_authorized": False,
            "independent_time_authentication": "unknown",
            "final_observation_durability_authentication": "unknown",
        }


def _decimal(value):
    if isinstance(value, bool):
        raise ValueError("invalid metric")
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("invalid metric")
    return number


def _opportunity_grid(policy):
    """依据冻结基金日历构造每次可观察的基金和下一个开放日。"""
    start = _instant(policy.start_at)
    end = policy.end_date
    day = start.astimezone(_ZONE).date()
    result = set()
    while day <= end:
        cutoff = datetime.combine(day, policy.observation_cutoff, _ZONE)
        if _instant(cutoff) >= start:
            for code, fund in policy.funds.items():
                if _session(day, fund.rules):
                    target = _offset(day, 1, fund.rules)
                    if target <= end:
                        result.add((code, target.isoformat()))
        day += timedelta(days=1)
    return result


def assess_local_snapshot(promotion, *, points, terminal, cases_by_arm, opportunities, now):
    """按冻结门槛计算调用方数据的暂定建议；所有输入身份由调用方核验。"""
    result = {
        "status": "waiting",
        "reasons": [],
        "scope": "local_paired_simulation",
        "input_authentication": "caller_supplied",
        "execution_authorized": False,
        "formal_model_authorization": False,
        "source_authentication": "unknown",
        "corporate_action_coverage": "unknown",
        "independent_time_authentication": "unknown",
    }
    try:
        policy = mapping.FixedHorizonPairedPolicy.model_validate(promotion["fixed_policy"])
        limits = promotion["thresholds"]
        now = _instant(now)
        if now.astimezone(_ZONE).date() <= policy.end_date:
            result["reasons"] = ["comparison_window_open"]
            return result
        if (
            terminal.get("status") != "observed"
            or terminal.get("protocol_id") != promotion["carrier_protocol_id"]
        ):
            result["reasons"] = ["terminal_liquidation_unavailable"]
            return result
        if points.get("protocol_id") != promotion["carrier_protocol_id"]:
            raise ValueError("paired evaluation identity mismatch")
        rows = points["points"]
        if not isinstance(rows, list) or not rows or points["expected_dates"] != len(rows):
            raise ValueError("paired coverage unavailable")
        dates = [date.fromisoformat(x["valuation_date"]) for x in rows]
        if len(set(dates)) != len(dates):
            raise ValueError("duplicate observation date")
        carrier = live_evaluation.evaluation._parse_policy(promotion["carrier_policy"])
        generic = getattr(carrier, "schema_version", None) in {
            "generic_paired_carrier_v2",
            "generic_paired_carrier_v3",
        }
        carrier = carrier.model_copy(update={"start_at": policy.start_at})
        expected_dates = live_evaluation.expected_observation_dates(carrier, as_of=now)
        if sorted(day.isoformat() for day in dates) != expected_dates:
            raise ValueError("valuation window incomplete or outside scope")
        if any(row.get("status") not in {"comparable", "unknown"} for row in rows):
            raise ValueError("invalid valuation status")
        comparable = sum(x["status"] == "comparable" for x in rows)
        if (
            points["comparable_dates"] != comparable
            or points["unknown_dates"] != len(rows) - comparable
        ):
            raise ValueError("paired coverage inconsistent")
        unknown_fraction = Decimal(len(rows) - comparable) / Decimal(len(rows))
        if unknown_fraction > _decimal(limits["max_unknown_fraction"]):
            result["reasons"] = ["valuation_coverage_threshold_unmet"]
            return result
        if comparable != len(rows):
            result["reasons"] = ["complete_drawdown_unavailable"]
            return result
        drawdown = points.get("max_drawdown")
        if not isinstance(drawdown, dict) or any(
            arm not in drawdown for arm in ("baseline", "candidate")
        ):
            result["reasons"] = ["complete_drawdown_unavailable"]
            return result
        if not isinstance(opportunities, list):
            raise ValueError("opportunities unavailable")
        keys = [(x["fund_code"], x["target_nav_date"]) for x in opportunities]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate opportunity")
        expected_opportunities = _opportunity_grid(policy)
        if not expected_opportunities or set(keys) != expected_opportunities:
            raise ValueError("opportunity window incomplete or outside scope")
        if any(
            x.get("status") not in {"verified", "skipped", "missing", "unknown", "late"}
            for x in opportunities
        ):
            raise ValueError("invalid opportunity status")
        valid = [x for x in opportunities if x.get("status") == "verified"]
        opportunity_unknown = Decimal(len(keys) - len(valid)) / Decimal(len(keys))
        if opportunity_unknown > _decimal(limits["max_unknown_fraction"]):
            result["reasons"] = ["opportunity_coverage_threshold_unmet"]
            return result
        valid_dates = {x["target_nav_date"] for x in valid}
        valid_keys = {(x["fund_code"], x["target_nav_date"]) for x in valid}
        if (
            len(valid) < limits["min_opportunities"]
            or len(valid_dates) < limits["min_opportunity_dates"]
        ):
            result["reasons"] = ["opportunity_sample_threshold_unmet"]
            return result
        if not isinstance(cases_by_arm, dict) or set(cases_by_arm) != {"baseline", "candidate"}:
            raise ValueError("paired cases unavailable")
        losses = []
        arm_totals = {}
        for arm in ("baseline", "candidate"):
            arm_cases = cases_by_arm[arm]
            if not isinstance(arm_cases, list) or any(
                case.get("status") != "completed" for case in arm_cases
            ):
                result["reasons"] = ["paired_cases_unsettled_or_unknown"]
                return result
            if len(arm_cases) < limits["min_completed"]:
                result["reasons"] = ["completed_case_threshold_unmet"]
                return result
            ids = [case["case_id"] for case in arm_cases]
            if any(not isinstance(item, str) or not item for item in ids) or len(ids) != len(
                set(ids)
            ):
                raise ValueError("paired case identity unavailable or duplicated")
            if terminal["arms"][arm]["completed_buy_batches"] != len(arm_cases):
                raise ValueError("terminal case count mismatch")
            profits = [_decimal(case["net_profit"]) for case in arm_cases]
            amounts = [_decimal(case["buy_amount"]) for case in arm_cases]
            if any(amount <= 0 for amount in amounts):
                raise ValueError("invalid case buy amount")
            if generic:
                case_keys = [(case["fund_code"], case["target_nav_date"]) for case in arm_cases]
                if len(case_keys) != len(set(case_keys)) or any(
                    key not in valid_keys for key in case_keys
                ):
                    raise ValueError("completed case opportunity unavailable")
                if len({key[1] for key in case_keys}) < limits["min_dates"]:
                    result["reasons"] = ["completed_case_date_threshold_unmet"]
                    return result
            initial = _decimal(terminal["arms"][arm]["initial_cash"])
            if initial <= 0:
                raise ValueError("invalid initial cash")
            with localcontext() as context:
                context.prec = terminal_evaluation._precision([initial, *profits])
                total = sum(profits, Decimal(0))
                if generic:
                    terminal_arm = terminal["arms"][arm]
                    if (
                        terminal_arm.get("cash_context_assumption") != "decimal28_half_even"
                        or terminal_arm.get("historical_decimal_context_authentication")
                        != "unknown"
                        or total != _decimal(terminal_arm["ledger_batch_profit"])
                    ):
                        raise ValueError("terminal batch profit or cash replay unavailable")
                    adjustment = _decimal(terminal_arm["cash_rounding_adjustment"])
                    cash_profit = _decimal(terminal_arm["net_profit"])
                    context.prec = terminal_evaluation._precision(
                        [initial, *profits, adjustment, cash_profit]
                    )
                    if cash_profit != total + adjustment:
                        raise ValueError("terminal cash rounding adjustment mismatch")
                else:
                    cash_profit = total
                cash = initial + cash_profit
                context.prec = terminal_evaluation._precision([initial, cash, *profits])
                if cash_profit != _decimal(
                    terminal["arms"][arm]["net_profit"]
                ) or cash_profit / initial != _decimal(terminal["arms"][arm]["net_return"]):
                    raise ValueError("terminal case profit mismatch")
            arm_totals[arm] = total
            if arm == "candidate":
                losses.extend(zip(profits, amounts))
        excess = _decimal(terminal["candidate_minus_baseline_net_return"])
        returns = [
            _decimal(terminal["arms"][arm]["net_return"]) for arm in ("baseline", "candidate")
        ]
        with localcontext() as context:
            context.prec = terminal_evaluation._precision([*arm_totals.values(), *returns])
            if excess != returns[1] - returns[0]:
                raise ValueError("terminal net return mismatch")
        with localcontext() as context:
            context.prec = 50
            max_loss = max([Decimal(0), *(-profit / amount for profit, amount in losses)])
            loss_exceeded = any(
                -profit > _decimal(limits["max_single_loss"]) * amount for profit, amount in losses
            )
        candidate_dd = _decimal(drawdown["candidate"])
        if any(
            not Decimal(0) <= _decimal(drawdown[arm]) <= Decimal(1)
            for arm in ("baseline", "candidate")
        ):
            raise ValueError("invalid drawdown")
        result["metrics"] = {
            "excess_net_return": str(excess),
            "candidate_drawdown": str(candidate_dd),
            "max_single_loss": str(max_loss),
            "unknown_fraction": str(unknown_fraction),
            "expected_opportunities": len(expected_opportunities),
            "opportunity_unknown_fraction": str(opportunity_unknown),
            "valid_opportunities": len(valid),
            "distinct_opportunity_dates": len(valid_dates),
            "completed_by_arm": {arm: len(cases_by_arm[arm]) for arm in cases_by_arm},
        }
        if (
            excess <= 0
            or excess < _decimal(limits["min_excess_return"])
            or candidate_dd > _decimal(limits["max_drawdown"])
            or loss_exceeded
        ):
            result.update(status="threshold_unmet", reasons=["return_or_risk_threshold_unmet"])
        else:
            result.update(status="eligible", reasons=[])
        return result
    except (
        KeyError,
        ValueError,
        TypeError,
        InvalidOperation,
        ArithmeticError,
        AttributeError,
    ) as exc:
        result["reasons"] = [f"evaluation_inputs_unknown: {type(exc).__name__}: {exc}"]
        return result


def evaluate_promotion(session, paired_path, promotion_id):
    """读取已有配对评价；固定执行器逐笔案例适配完成前保持 waiting。"""
    try:
        proof = read_promotion(session, paired_path, promotion_id)
        if proof.get("status") != "registered":
            return {
                "status": "waiting",
                "reason": "promotion_proof_unavailable",
                "execution_authorized": False,
            }
        promotion = proof["promotion"]
        if _instant(session.clock()).astimezone(_ZONE).date() <= date.fromisoformat(
            promotion["fixed_policy"]["end_date"]
        ):
            return {
                "status": "waiting",
                "reason": "comparison_window_open",
                "execution_authorized": False,
            }
        points = live_evaluation.evaluate_saved_paired(session, paired_path)
        terminal = terminal_evaluation.evaluate_paired_terminal(session, paired_path)
        if read_promotion(session, paired_path, promotion_id) != proof:
            raise ValueError("promotion proof changed during evaluation")
        return {
            "status": "waiting",
            "reason": "fixed_executor_case_adapter_unavailable",
            "promotion_id": promotion_id,
            "scope": "local_paired_simulation",
            "paired_observation_status": "available"
            if points.get("protocol_id") == promotion["carrier_protocol_id"]
            else "unknown",
            "terminal_status": terminal.get("status", "unknown"),
            "execution_authorized": False,
            "formal_model_authorization": False,
            "source_authentication": "unknown",
            "corporate_action_coverage": "unknown",
            "independent_time_authentication": "unknown",
        }
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        return {
            "status": "unknown",
            "reason": "promotion_evidence_unavailable",
            "detail": str(exc),
            "execution_authorized": False,
        }
