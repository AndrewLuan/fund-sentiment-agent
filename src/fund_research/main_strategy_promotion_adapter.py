# 功能概述：只读核对主模拟账户策略计划与固定期限配对研究的晋升证据。
# 主要职责：重读事前计划、评价器和两臂账本，按主计划与配对计划的严格门槛评分。
# 代码库关系：复用配对评价、机会投影、净值、到账案例和终点评价；不写账户或事件。
# 输入输出与副作用：仅接收计划与评价器记录 ID，保留本机观察和独立来源未知的边界。

import hashlib
from copy import deepcopy
from decimal import Decimal, getcontext, localcontext
from pathlib import Path

from . import fixed_horizon_paired_cases as cases
from . import fixed_horizon_paired_discovery as discovery
from . import fixed_horizon_promotion as assessment
from . import fixed_horizon_promotion_evaluator_binding as bindings
from . import fixed_horizon_promotion_opportunities as opportunities
from . import fixed_horizon_promotion_v2 as policies
from . import fixed_horizon_promotion_v2_evaluation as runtime
from . import main_strategy_policy as plans
from . import main_strategy_policy_v2 as plans_v2
from . import main_strategy_sizing_v2 as sizing
from . import paired_portfolio_protocol as directories
from . import paper
from . import provisional_paired_live_evaluation as valuations
from . import provisional_paired_store as paired
from . import provisional_paired_terminal_evaluation as terminal
from .paper import _instant

_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _number(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("nonfinite evaluation value")
    return result


def _strict_limits(frozen, main):
    """保留两套事前门槛中更严格的每项，供既有评分器复用。"""
    result = deepcopy(frozen)
    for target, name in (
        ("min_completed", "min_completed_per_arm"),
        ("min_dates", "min_completed_dates_per_arm"),
        ("min_opportunities", "min_opportunities"),
        ("min_opportunity_dates", "min_opportunity_dates"),
    ):
        result[target] = max(frozen[target], main[name])
    result["min_excess_return"] = str(
        max(_number(frozen["min_excess_return"]), _number(main["min_excess_net_return"]))
    )
    for name in ("max_drawdown", "max_single_loss", "max_unknown_fraction"):
        result[name] = str(min(_number(frozen[name]), _number(main[name])))
    return result


def _check_identity(main, promotion, binding, plan_proof):
    fixed = promotion["fixed_policy"]
    candidate = main["candidate"]
    account_record = plan_proof["event"]["identity"]["account"]
    account = account_record["policy"]
    if (
        main["promotion_id"] != binding["promotion_id"]
        or main["fixed_policy_id"] != promotion["fixed_policy_id"]
        or main["carrier_protocol_id"] != promotion["carrier_protocol_id"]
        or candidate["nav_method_id"] != fixed["nav_method_id"]
        or candidate["model_id"] != fixed["model_id"]
        or candidate["model_sha256"] != fixed["model_sha256"]
        or candidate["model_completion_sha256"]
        != promotion["evaluation"]["model_completion_sha256"]
        or candidate["holding_sessions"] != fixed["holding_sessions"]
        or candidate["minimum_probability"] != fixed["min_fixed_horizon_probability"]
        or candidate["unavailable_signal"] != fixed["unavailable_buy_fallback"]
        or candidate["probability_target"] != fixed["probability_target"]
        or candidate["mapping"] != "fixed_horizon_probability_buy_gate_v1"
        or fixed["candidate_mapping"] != "fixed_horizon_probability_buy_gate_experimental"
        or candidate["other_actions"] != fixed["sell_and_hold_rule"]
        or main["baseline_mapping"] != "nav_threshold_v1"
        or account["allocation"] != "initial_cash_equal_sleeves"
        or set(account["funds"]) != set(fixed["funds"])
        or account["buy_threshold"] != fixed["buy_threshold"]
        or account["sell_threshold"] != fixed["sell_threshold"]
        or set(account["rules"]) != set(fixed["funds"])
        or any(account["rules"][code] != fund["rules"] for code, fund in fixed["funds"].items())
    ):
        raise ValueError("main strategy and paired policy differ")
    carrier = promotion["carrier_policy"]
    if carrier.get("schema_version") != "generic_paired_carrier_v3":
        raise ValueError("paired exact sizing rule not frozen")
    reserve = carrier.get("cash_reserve", "0")
    if carrier.get("schema_version") == "generic_paired_carrier_v3" and _number(
        carrier["initial_cash"]
    ) != _number(account_record["initial_cash"]):
        raise ValueError("paired frozen initial cash differs from main account")
    _equal_sleeve_budget(account_record["initial_cash"], fixed["funds"], reserve, carrier)
    start = _instant(fixed["start_at"])
    if not (
        _instant(plan_proof["final_sync_observation"]["observed_at"]) < start
        and _instant(binding["promotion_final_sync_observed_at"]) < start
    ):
        raise ValueError("strategy or promotion was not frozen before comparison")


def _stable_terminal(value):
    value = deepcopy(value)
    value.pop("observed_at", None)
    return value


def _stable_valuation(value):
    value = deepcopy(value)
    value.pop("observed_at", None)
    return value


def _equal_sleeve_budget(initial_cash, funds, cash_reserve="0", carrier=None):
    """比较主账户和配对账户在初始现金充足时的分基金买入额度。"""
    initial = _number(initial_cash)
    reserve = _number(cash_reserve)
    budgets = [_number(item["initial_budget"]) for item in funds.values()]
    if initial <= 0 or reserve < 0 or not budgets or any(value <= 0 for value in budgets):
        raise ValueError("main or paired initial budget unavailable")
    if (getcontext().prec, getcontext().rounding) != (
        paper.ALLOCATION_CONTEXT.prec,
        paper.ALLOCATION_CONTEXT.rounding,
    ):
        raise ValueError("main allocation decimal context unavailable")
    with localcontext() as context:
        context.prec = terminal._precision([initial, reserve, *budgets])
        if sum(budgets, reserve) != initial:
            raise ValueError("paired fund budgets differ from main initial cash")
    with localcontext(paper.ALLOCATION_CONTEXT):
        expected = sizing.equal_sleeve_cap(initial, len(budgets))
        cash = initial
        for code in sorted(funds):
            amount = sizing.exact_order_amount(expected, cash)
            if _number(funds[code]["initial_budget"]) != amount:
                raise ValueError("paired fund amounts differ from main equal sleeves")
            cash -= amount
        if cash != reserve:
            raise ValueError("paired cash reserve differs from equal sleeve trajectory")
        if carrier is not None and carrier.get("schema_version") == "generic_paired_carrier_v3":
            if (
                _number(carrier["equal_sleeve_cap"]) != expected
                or carrier["sizing_rule"] != sizing.RULE
            ):
                raise ValueError("paired sizing rule differs from main")
    return initial


def _check_initial_cash(snapshot, main, promotion):
    initial = _equal_sleeve_budget(
        main["event"]["identity"]["account"]["initial_cash"],
        promotion["fixed_policy"]["funds"],
        promotion["carrier_policy"].get("cash_reserve", "0"),
        promotion["carrier_policy"],
    )
    states = list(snapshot["accounts"].values())
    if (
        len(states) != 2
        or {state["policy"]["arm"] for state in states} != {"baseline", "candidate"}
        or any(_number(state["initial_cash"]) != initial for state in states)
    ):
        raise ValueError("paired account initial cash differs from main account")


def _baseline_loss(cases, max_loss):
    losses = [(_number(row["net_profit"]), _number(row["buy_amount"])) for row in cases]
    if any(amount <= 0 for _, amount in losses):
        raise ValueError("baseline buy amount unavailable")
    with localcontext() as context:
        context.prec = max(
            terminal._precision([max_loss, *(v for pair in losses for v in pair)]),
            len(max_loss.as_tuple().digits)
            + max((len(amount.as_tuple().digits) for _, amount in losses), default=1)
            + 2,
        )
        exceeded = any(-profit > max_loss * amount for profit, amount in losses)
        maximum = max([Decimal(0), *(-profit / amount for profit, amount in losses)])
    return exceeded, maximum


def _evaluate_main_strategy(session, paired_path, *, plan_id, binding_id, allow_started):
    """复验本机研究数据；开始后模式只供既有资格读取器调用。"""
    boundary = {
        "status": "waiting",
        "scope": "local_paired_simulation",
        "execution_authorized": False,
        "main_execution_integration": "waiting",
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "noncooperative_write_authentication": "unknown",
        "adapter_frozen_before_comparison_authentication": "unknown",
        "runtime_source_equivalence": "unknown",
        "historical_decimal_context_authentication": "unknown",
        "frozen_main_fund_iteration_order_authentication": "unknown",
        **policies.lots.local_lot_terms_boundary(),
    }
    try:
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            if source != _LOADED_SOURCE:
                raise ValueError("strategy adapter source changed")
            legacy_events, _, _ = plans._records(session.ledger, now)
            v2_events, _, _ = plans_v2._records(session.ledger, now)
            old = any(event["record_id"] == plan_id for event in legacy_events.values())
            new = any(event["record_id"] == plan_id for event in v2_events.values())
            if old == new:
                return {**boundary, "reason": "strategy_plan_unavailable_or_ambiguous"}
            reader = plans_v2.read_main_strategy_plan if new else plans.read_main_strategy_plan
            plan_proof = reader(session, plan_id)
            if plan_proof.get("status") != "waiting" or "event" not in plan_proof:
                return {**boundary, "reason": "strategy_plan_unavailable"}
            main = plan_proof["event"]["identity"]["plan"]
            if main.get("sizing_rule") != sizing.RULE:
                return {**boundary, "reason": "main_execution_sizing_not_frozen"}
            if not new or main.get("evaluation_binding_id") != binding_id:
                return {**boundary, "reason": "main_evaluator_binding_not_frozen"}
            if now >= _instant(main["start_at"]) and not allow_started:
                return {**boundary, "reason": "strategy_window_started"}
            carrier_id, promotion_id = main["carrier_protocol_id"], main["promotion_id"]
            path = Path(paired_path)
            expected_path = session.root / "provisional-paired" / f"{carrier_id}.sqlite3"
            if path.is_symlink() or not path.is_file() or path.resolve() != expected_path.resolve():
                raise ValueError("paired database path unavailable")
            initial_stat = path.stat()
            proof = policies.read_promotion(session, path, promotion_id)
            implementation = bindings.read_binding(session, path, binding_id)
            if proof.get("status") != "registered" or implementation.get("status") != "registered":
                return {**boundary, "reason": "paired_policy_or_evaluator_unavailable"}
            promotion = proof["promotion"]
            binding = implementation["binding"]
            _check_identity(main, promotion, binding, plan_proof)
            if list(session.funds) != sorted(promotion["fixed_policy"]["funds"]):
                raise ValueError("main and paired fund iteration order differs")
            if _instant(implementation["final_sync_observation"]["observed_at"]) >= _instant(
                promotion["fixed_policy"]["start_at"]
            ):
                raise ValueError("evaluator binding was not frozen before comparison")
            bindings._automatic_lead(session, promotion, now, binding["implementation"])
            paired_result = runtime.evaluate_promotion(
                session, path, promotion_id=promotion_id, binding_id=binding_id
            )
            if paired_result.get("input_authentication") != "local_controlled_records":
                return {**boundary, "reason": "paired_evaluation_not_locally_verified"}
            if paired_result.get("status") not in {"eligible", "threshold_unmet"}:
                return {**boundary, "reason": "paired_evaluation_incomplete"}
            before = paired.inspect(path, clock=session.clock)
            _check_initial_cash(before, plan_proof, promotion)
            listing = discovery.discover_fixed_paired(session)
            matches = [
                row for row in listing["carriers"] if row["carrier_protocol_id"] == carrier_id
            ]
            if listing["registry_status"] != "verified" or len(matches) != 1:
                raise ValueError("paired discovery unavailable")
            carrier = matches[0]
            if (
                carrier["policy_id"] != main["fixed_policy_id"]
                or carrier["state"] != "active"
                or carrier["binding_status"] != "ready"
                or carrier["executor_identity_status"] != "matching"
                or not isinstance(carrier["activity"], dict)
            ):
                raise ValueError("paired activity unavailable")
            activity = carrier["activity"]
            if activity.get("result_verification") != "verified":
                raise ValueError("paired action evidence unavailable")
            grid = opportunities.project_opportunities(
                promotion["fixed_policy"],
                actions=activity["actions"],
                skips=activity["skips"],
                result_verification=activity["result_verification"],
            )
            if grid != paired_result["opportunity_coverage"]:
                raise ValueError("paired opportunity projection differs")
            if any(
                row["status"] in {"unknown", "missing", "late"} for row in grid["opportunities"]
            ):
                return {**boundary, "reason": "opportunity_evidence_incomplete"}
            audit = cases.audit_fixed_paired_cases(session, path)
            if audit["policy_id"] != main["fixed_policy_id"] or audit["protocol_id"] != carrier_id:
                raise ValueError("paired case identity differs")
            cutoff = _instant(session.clock())
            points = valuations.evaluate_saved_paired(session, path, as_of=cutoff)
            final = terminal.evaluate_paired_terminal(session, path)
            if final.get("status") != "observed":
                return {**boundary, "reason": "paired_settlement_incomplete"}
            if any(
                _number(final["arms"][arm]["initial_cash"])
                != _number(plan_proof["event"]["identity"]["account"]["initial_cash"])
                for arm in ("baseline", "candidate")
            ):
                raise ValueError("terminal initial cash differs from main account")
            if _stable_terminal(final) != _stable_terminal(paired_result["terminal"]):
                raise ValueError("paired terminal evidence differs")
            inputs = runtime._case_inputs(audit, before["accounts"], grid)
            strict = deepcopy(promotion)
            strict["thresholds"] = _strict_limits(promotion["thresholds"], main["evaluation"])
            calculated = assessment.assess_local_snapshot(
                strict,
                points=points,
                terminal=final,
                cases_by_arm=inputs,
                opportunities=grid["opportunities"],
                now=session.clock(),
            )
            if calculated.get("status") not in {"eligible", "threshold_unmet"}:
                return {
                    **boundary,
                    "reason": "strict_evaluation_incomplete",
                    "assessment": calculated,
                }
            baseline_dd = _number(points["max_drawdown"]["baseline"])
            max_loss = _number(strict["thresholds"]["max_single_loss"])
            baseline_exceeded, baseline_loss = _baseline_loss(inputs["baseline"], max_loss)
            failed = (
                paired_result["status"] == "threshold_unmet"
                or calculated["status"] == "threshold_unmet"
                or baseline_dd > _number(strict["thresholds"]["max_drawdown"])
                or baseline_exceeded
            )
            after = paired.inspect(path, clock=session.clock)
            if any(
                before[key] != after[key] for key in ("identity", "identity_sha256", "accounts")
            ):
                raise ValueError("paired account changed")
            if runtime._stable_audit(
                cases.audit_fixed_paired_cases(session, path)
            ) != runtime._stable_audit(audit):
                raise ValueError("paired case evidence changed")
            if runtime._stable_discovery(
                discovery.discover_fixed_paired(session)
            ) != runtime._stable_discovery(listing):
                raise ValueError("paired opportunities changed")
            if valuations.evaluate_saved_paired(session, path, as_of=cutoff) != points:
                raise ValueError("paired valuations changed")
            if _stable_terminal(
                terminal.evaluate_paired_terminal(session, path)
            ) != _stable_terminal(final):
                raise ValueError("paired settlement changed")
            if (
                reader(session, plan_id) != plan_proof
                or policies.read_promotion(session, path, promotion_id) != proof
                or bindings.read_binding(session, path, binding_id) != implementation
                or list(session.funds) != sorted(promotion["fixed_policy"]["funds"])
                or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != source
            ):
                raise ValueError("strategy or evaluation identity changed")
            end = _instant(session.clock())
            last_stat = path.stat()
            if (
                end < now
                or (end >= _instant(main["start_at"]) and not allow_started)
                or (initial_stat.st_dev, initial_stat.st_ino)
                != (last_stat.st_dev, last_stat.st_ino)
            ):
                raise ValueError("strategy time or paired database identity changed")
            input_digest = directories._digest(
                {
                    "schema": "main_strategy_evaluation_input_snapshot_v1",
                    "paired_identity": before["identity"],
                    "paired_identity_sha256": before["identity_sha256"],
                    "accounts": before["accounts"],
                    "audit": runtime._stable_audit(audit),
                    "valuation": _stable_valuation(points),
                    "opportunities": grid,
                    "cases_by_arm": inputs,
                    "terminal": _stable_terminal(final),
                }
            )
            return {
                **boundary,
                "status": "threshold_unmet" if failed else "eligible",
                "reason": "main_strategy_thresholds_unmet"
                if failed
                else "main_strategy_research_eligible",
                "input_authentication": "local_controlled_records",
                "calculation_input_authentication": calculated["input_authentication"],
                "opportunity_projection_input_authentication": grid["input_authentication"],
                "revalidation_scope": "local_plan_policy_evaluator_opportunities_cases_nav_terminal",
                "adapter_precommit_observation": "local_ledger_records",
                "adapter_source_sha256": source,
                "input_snapshot_sha256": input_digest,
                "plan_id": plan_id,
                "promotion_id": promotion_id,
                "evaluation_binding_id": binding_id,
                "thresholds": strict["thresholds"],
                "metrics": calculated["metrics"],
                "baseline_drawdown": str(baseline_dd),
                "baseline_max_single_loss": str(baseline_loss),
                "opportunity_coverage": grid,
                "terminal": final,
            }
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        return {
            **boundary,
            "reason": "evidence_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        }


def evaluate_main_strategy(session, paired_path, *, plan_id, binding_id):
    """在计划开始前只读评估，结果只适用于本机模拟研究。"""
    return _evaluate_main_strategy(
        session, paired_path, plan_id=plan_id, binding_id=binding_id, allow_started=False
    )


def _verify_existing_evaluation(session, paired_path, *, plan_id, binding_id):
    """只供已完成资格的读取器重算；此结果不创建资格或授权订单。"""
    return _evaluate_main_strategy(
        session, paired_path, plan_id=plan_id, binding_id=binding_id, allow_started=True
    )
