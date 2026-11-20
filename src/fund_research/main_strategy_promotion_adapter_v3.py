# 功能概述：独立核对新版未来主策略与配对模拟评价。
# 主要职责：复用既有机会、到账案例、风险和严格门槛计算，绑定事前计划身份。
# 代码库关系：使用 main_strategy_policy_v3 和既有配对评价模块；旧适配器保持原样。
# 输入输出与副作用：只读本机记录，结果用于模拟研究；执行、外部来源和时钟认证不由本模块提供。

import hashlib
import importlib
from copy import deepcopy
from pathlib import Path

from . import fixed_horizon_paired_cases as cases
from . import fixed_horizon_paired_discovery as discovery
from . import fixed_horizon_promotion as assessment
from . import fixed_horizon_promotion_evaluator_binding as bindings
from . import fixed_horizon_promotion_opportunities as opportunities
from . import fixed_horizon_promotion_v2 as policies
from . import fixed_horizon_promotion_v2_evaluation as runtime
from . import main_strategy_lock_state as locks
from . import main_strategy_policy as legacy
from . import main_strategy_policy_v3 as plans
from . import main_strategy_promotion_adapter as common
from . import main_strategy_sizing_v2 as sizing
from . import paired_portfolio_protocol as directories
from . import provisional_paired_live_evaluation as valuations
from . import provisional_paired_store as paired
from . import provisional_paired_terminal_evaluation as terminal
from .paper import _instant

_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def implementation_identity():
    """冻结本适配器及实际复用的本机模块和加载函数。"""
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _LOADED_SOURCE:
        raise ValueError("main strategy v3 adapter source changed")
    qualification = importlib.import_module(".main_strategy_eligibility_v3", package=__package__)
    modules = (
        common,
        plans,
        assessment,
        bindings,
        opportunities,
        policies,
        runtime,
        cases,
        discovery,
        valuations,
        paired,
        terminal,
        sizing,
        directories,
        qualification,
        locks,
    )
    sources = {}
    for module in modules:
        path = Path(module.__file__)
        if path.is_symlink() or not path.is_file():
            raise ValueError("main strategy v3 adapter dependency unavailable")
        sources[module.__name__.rsplit(".", 1)[-1]] = hashlib.sha256(path.read_bytes()).hexdigest()
    functions = {
        "adapter.evaluate": evaluate_main_strategy,
        "adapter.read_existing": _verify_existing_evaluation,
        "adapter.core": _evaluate_main_strategy,
        "adapter.boundary": _boundary,
        "qualification.record": qualification.record_main_strategy_eligibility,
        "qualification.read": qualification.read_main_strategy_eligibility,
        "qualification.inspect_locked": qualification.inspect_eligibility_locked,
        "qualification.require_session_locks": locks.require_session_locks,
        "plan.read": plans.read_main_strategy_plan,
        "policy.read": policies.read_promotion,
        "binding.read": bindings.read_binding,
        "promotion.evaluate": runtime.evaluate_promotion,
        "opportunity.project": opportunities.project_opportunities,
        "cases.audit": cases.audit_fixed_paired_cases,
        "discovery.read": discovery.discover_fixed_paired,
        "valuation.evaluate": valuations.evaluate_saved_paired,
        "terminal.evaluate": terminal.evaluate_paired_terminal,
        "assessment.calculate": assessment.assess_local_snapshot,
        "common.identity": common._check_identity,
        "common.initial_cash": common._check_initial_cash,
        "common.strict_limits": common._strict_limits,
        "common.baseline_loss": common._baseline_loss,
        "common.terminal": common._stable_terminal,
        "common.valuation": common._stable_valuation,
    }
    return {
        "schema": "main_strategy_promotion_adapter_v3",
        "module_sha256": _LOADED_SOURCE,
        "modules": sources,
        "functions": {
            name: legacy._function_identity(function) for name, function in functions.items()
        },
        "runtime_memory_authentication": "unknown",
    }


def _boundary(reason, **extra):
    return {
        "status": "waiting",
        "reason": reason,
        **extra,
        "scope": "local_paired_simulation",
        "execution_authorized": False,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
        "runtime_memory_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
        "noncooperative_write_authentication": "unknown",
        "historical_decimal_context_authentication": "unknown",
    }


def _evaluate_main_strategy(session, paired_path, *, plan_id, binding_id, allow_started):
    """读取本机实际计划及两臂证据；开始后模式只供既有资格只读复核。"""
    try:
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            source = implementation_identity()
            plan = plans.read_main_strategy_plan(session, plan_id)
            if plan.get("status") != "waiting" or not isinstance(plan.get("event"), dict):
                return _boundary("strategy_plan_unavailable")
            frozen = plan["event"]["identity"]
            if frozen.get("adapter_identity") != source:
                raise ValueError("v3 adapter identity differs from frozen plan")
            main = frozen["plan"]
            if (
                main.get("schema_version") != "main_strategy_plan_v3"
                or main.get("sizing_rule") != sizing.RULE
            ):
                raise ValueError("v3 sizing rule unavailable")
            # 配对执行器当前将一元作为最低买入额度；计划必须冻结相同门槛。
            if common._number(main["minimum_buy_amount"]) != common._number("1"):
                raise ValueError("main and paired minimum purchase amount differ")
            if main.get("evaluation_binding_id") != binding_id:
                raise ValueError("v3 evaluation binding differs")
            if now >= _instant(main["start_at"]) and not allow_started:
                return _boundary("strategy_window_started")
            carrier_id, promotion_id = main["carrier_protocol_id"], main["promotion_id"]
            path = Path(paired_path)
            expected = session.root / "provisional-paired" / f"{carrier_id}.sqlite3"
            if path.is_symlink() or not path.is_file() or path.resolve() != expected.resolve():
                raise ValueError("paired database path unavailable")
            initial_stat = path.stat()
            proof = policies.read_promotion(session, path, promotion_id)
            binding_proof = bindings.read_binding(session, path, binding_id)
            if proof.get("status") != "registered" or binding_proof.get("status") != "registered":
                return _boundary("paired_policy_or_evaluator_unavailable")
            promotion, binding = proof["promotion"], binding_proof["binding"]
            common._check_identity(main, promotion, binding, plan)
            signal_rule = main["signal_rule"]
            if signal_rule["mode"] == "rolling_exact_model_v1" and (
                not signal_rule.get("shadow_plan_id")
                or signal_rule["shadow_plan_id"] != promotion["fixed_policy"].get("shadow_plan_id")
            ):
                raise ValueError("main and paired shadow signal plans differ")
            if list(session.funds) != sorted(promotion["fixed_policy"]["funds"]):
                raise ValueError("main and paired fund iteration order differs")
            if _instant(binding_proof["final_sync_observation"]["observed_at"]) >= _instant(
                promotion["fixed_policy"]["start_at"]
            ):
                raise ValueError("evaluator binding was not frozen before comparison")
            bindings._automatic_lead(session, promotion, now, binding["implementation"])
            paired_result = runtime.evaluate_promotion(
                session, path, promotion_id=promotion_id, binding_id=binding_id
            )
            if paired_result.get("input_authentication") != "local_controlled_records":
                return _boundary("paired_evaluation_not_locally_verified")
            if paired_result.get("status") not in {"eligible", "threshold_unmet"}:
                return _boundary("paired_evaluation_incomplete")
            before = paired.inspect(path, clock=session.clock)
            common._check_initial_cash(before, plan, promotion)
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
                return _boundary("opportunity_evidence_incomplete")
            audit = cases.audit_fixed_paired_cases(session, path)
            if audit["policy_id"] != main["fixed_policy_id"] or audit["protocol_id"] != carrier_id:
                raise ValueError("paired case identity differs")
            cutoff = _instant(session.clock())
            points = valuations.evaluate_saved_paired(session, path, as_of=cutoff)
            final = terminal.evaluate_paired_terminal(session, path)
            if final.get("status") != "observed":
                return _boundary("paired_settlement_incomplete")
            if any(
                common._number(final["arms"][arm]["initial_cash"])
                != common._number(frozen["account"]["initial_cash"])
                for arm in ("baseline", "candidate")
            ):
                raise ValueError("terminal initial cash differs from main account")
            if common._stable_terminal(final) != common._stable_terminal(paired_result["terminal"]):
                raise ValueError("paired terminal evidence differs")
            inputs = runtime._case_inputs(audit, before["accounts"], grid)
            strict = deepcopy(promotion)
            strict["thresholds"] = common._strict_limits(
                promotion["thresholds"], main["evaluation"]
            )
            calculated = assessment.assess_local_snapshot(
                strict,
                points=points,
                terminal=final,
                cases_by_arm=inputs,
                opportunities=grid["opportunities"],
                now=session.clock(),
            )
            if calculated.get("status") not in {"eligible", "threshold_unmet"}:
                return _boundary("strict_evaluation_incomplete", assessment=calculated)
            baseline_dd = common._number(points["max_drawdown"]["baseline"])
            baseline_exceeded, baseline_loss = common._baseline_loss(
                inputs["baseline"], common._number(strict["thresholds"]["max_single_loss"])
            )
            failed = (
                paired_result["status"] == "threshold_unmet"
                or calculated["status"] == "threshold_unmet"
                or baseline_dd > common._number(strict["thresholds"]["max_drawdown"])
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
            if common._stable_terminal(
                terminal.evaluate_paired_terminal(session, path)
            ) != common._stable_terminal(final):
                raise ValueError("paired settlement changed")
            if (
                plans.read_main_strategy_plan(session, plan_id) != plan
                or policies.read_promotion(session, path, promotion_id) != proof
                or bindings.read_binding(session, path, binding_id) != binding_proof
                or list(session.funds) != sorted(promotion["fixed_policy"]["funds"])
                or implementation_identity() != source
            ):
                raise ValueError("strategy or evaluation identity changed")
            end, last_stat = _instant(session.clock()), path.stat()
            if (
                end < now
                or (end >= _instant(main["start_at"]) and not allow_started)
                or (initial_stat.st_dev, initial_stat.st_ino)
                != (last_stat.st_dev, last_stat.st_ino)
            ):
                raise ValueError("strategy time or paired database identity changed")
            digest = directories._digest(
                {
                    "schema": "main_strategy_evaluation_input_snapshot_v1",
                    "paired_identity": before["identity"],
                    "paired_identity_sha256": before["identity_sha256"],
                    "accounts": before["accounts"],
                    "audit": runtime._stable_audit(audit),
                    "valuation": common._stable_valuation(points),
                    "opportunities": grid,
                    "cases_by_arm": inputs,
                    "terminal": common._stable_terminal(final),
                }
            )
            return {
                **_boundary(
                    "main_strategy_thresholds_unmet"
                    if failed
                    else "main_strategy_research_eligible"
                ),
                "status": "threshold_unmet" if failed else "eligible",
                "input_authentication": "local_controlled_records",
                "calculation_input_authentication": calculated["input_authentication"],
                "opportunity_projection_input_authentication": grid["input_authentication"],
                "adapter_source_sha256": source["module_sha256"],
                "input_snapshot_sha256": digest,
                "plan_id": plan_id,
                "promotion_id": promotion_id,
                "evaluation_binding_id": binding_id,
                "thresholds": strict["thresholds"],
                "metrics": calculated["metrics"],
                "baseline_drawdown": str(baseline_dd),
                "baseline_max_single_loss": str(baseline_loss),
                "deployment_signal_mode": main["signal_rule"]["mode"],
                "candidate_signal_activation": (
                    "disabled_baseline"
                    if main["signal_rule"]["mode"] == "disabled_baseline"
                    else "awaiting_future_action_evidence"
                ),
                "opportunity_coverage": grid,
                "terminal": final,
            }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        AttributeError,
        ImportError,
    ) as exc:
        return _boundary("evidence_unavailable", detail=f"{type(exc).__name__}: {exc}")


def evaluate_main_strategy(session, paired_path, *, plan_id, binding_id):
    return _evaluate_main_strategy(
        session, paired_path, plan_id=plan_id, binding_id=binding_id, allow_started=False
    )


def _verify_existing_evaluation(session, paired_path, *, plan_id, binding_id):
    return _evaluate_main_strategy(
        session, paired_path, plan_id=plan_id, binding_id=binding_id, allow_started=True
    )
