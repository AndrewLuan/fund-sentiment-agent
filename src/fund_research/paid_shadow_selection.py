# 功能概述：从事前冻结的到账影子开发评价选择候选或频率基线。
# 主要职责：select_candidate 在训练截止后重验输入、逐折基线和共同案例，按冻结策略登记选择；
# read_selection 只读核对选择事件、原计划、评价、时间及结果，不执行模型训练。
# 代码库关系：复用 paid_shadow_freeze、现有候选策略校验、日期等权指标和 local_event_proofs。
# 输入输出与副作用：在周期及账本锁下追加本机事件；候选失败逐项保留，未知来源或基线冲突不选择。
# 返回的模型授权、独立时间和跨进程完成认证保持未知或关闭，未来对照须另行登记。

import hashlib
from datetime import timedelta
from pathlib import Path

from . import (
    experiment,
    shadow_trade_learning,
    shadow_trade_training,
    trade_candidate_selection,
    trade_learning,
)
from . import local_event_proofs as proofs
from . import paid_shadow_freeze as freeze
from . import paid_shadow_selection_v1 as verifier_v1
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = (
    "paid_shadow_selections",
    "paid_shadow_selection_observations",
    "paid_shadow_selection_finals",
)
_UNCERTAIN = set()


def _source():
    return {
        "selection_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "selection_policy_sha256": hashlib.sha256(
            Path(trade_candidate_selection.__file__).read_bytes()
        ).hexdigest(),
        "metric_sha256": hashlib.sha256(Path(experiment.__file__).read_bytes()).hexdigest(),
        "folds_sha256": hashlib.sha256(
            Path(shadow_trade_learning.__file__).read_bytes()
        ).hexdigest(),
        "features_sha256": hashlib.sha256(Path(trade_learning.__file__).read_bytes()).hexdigest(),
        "environment": shadow_trade_training._environment(),
        "loaded_runtime_equivalence": "unknown",
    }


def _result(status, **values):
    return {
        "status": status,
        **values,
        "formal_model_authorization": False,
        "independent_time_authentication": "unknown",
        "cross_process_completion_authentication": "unknown",
        "completion_durability_authentication": "unknown",
        "main_account_win_rate": "excluded",
    }


def _choose(spec, evaluation):
    """为当前登记复用固定 v1 选择规则。"""
    return verifier_v1.choose_v1(spec, evaluation)


def _read(session, selection_id):
    now = _instant(session.clock())
    events, observations, finals = proofs._records(session.ledger, now, *_EVENTS)
    matches = [event for event in events.values() if event["record_id"] == selection_id]
    if not matches:
        return _result("waiting", reason="selection_unavailable")
    if len(matches) != 1:
        raise ValueError("selection_identity_ambiguous")
    event = matches[0]
    if (str(session.ledger.root.resolve()), event["identity"]["plan_id"]) in _UNCERTAIN:
        return _result("unknown", reason="selection_write_uncertain", event=event)
    event_id = event["event_id"]
    sync = [
        row
        for row in session.ledger._read(_EVENTS[2] + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if event_id not in observations or event_id not in finals or len(sync) != 1:
        return _result("unknown", reason="selection_completion_unavailable", event=event)
    return _result(
        "locally_recorded",
        selection_id=selection_id,
        event=event,
        observation=observations[event_id],
        final=finals[event_id],
        sync_observation=sync[0],
    )


def read_selection(session, selection_id):
    """只读重算冻结选择，历史记录的独立时间与持久完成状态保持未知。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            result = _read(session, selection_id)
            if result["status"] != "locally_recorded":
                return result
            identity = result["event"]["identity"]
            plan = freeze.read_plan(session, identity["plan_id"])
            evaluation = freeze.read_evaluation(session, identity["evaluation_id"])
            if (
                plan.get("status") != "locally_recorded"
                or evaluation.get("status") != "locally_recorded"
                or plan["event"]["event_sha256"] != identity["plan_event_sha256"]
                or evaluation["event"]["event_sha256"] != identity["evaluation_event_sha256"]
            ):
                raise ValueError("selection_dependencies_unavailable")
            spec = plan["event"]["identity"]["plan"]
            evaluation_identity = evaluation["event"]["identity"]
            if (
                evaluation_identity["plan_id"] != identity["plan_id"]
                or identity["fund_code"] != spec["action"]
                or identity["target_date"] != spec["training_cutoff"]
                or identity["frozen_research_source"] != plan["event"]["identity"]["source"]
                or _instant(identity["decision"]["observed_at"])
                <= _instant(spec["training_cutoff"])
            ):
                raise ValueError("selection_scope_or_time_invalid")
            if (
                identity["choice_sha256"] != directories._digest(identity["choice"])
                or identity.get("verifier") != verifier_v1.identity()
                or verifier_v1.choose_v1(spec, evaluation_identity["evaluation"])
                != identity["choice"]
            ):
                raise ValueError("selection_result_changed")
            check()
            return result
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
            "unknown", reason="selection_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def select_candidate(session, *, plan_id, evaluation_id, write_budget_seconds=600):
    """截止后按原计划选择；已存在选择复用原身份，未知项持续保留。"""
    if type(write_budget_seconds) is not int or not 1 <= write_budget_seconds <= 86400:
        raise ValueError("invalid selection write budget")
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_EVENTS)
            matches = [
                event for event in events.values() if event["identity"].get("plan_id") == plan_id
            ]
            if matches:
                if len(matches) != 1 or matches[0]["identity"]["evaluation_id"] != evaluation_id:
                    return _result("unknown", reason="selection_identity_conflict")
                return read_selection(session, matches[0]["record_id"])
            plan = freeze.read_plan(session, plan_id)
            evaluated = freeze.read_evaluation(session, evaluation_id)
            if (
                plan.get("status") != "locally_recorded"
                or evaluated.get("status") != "locally_recorded"
            ):
                return _result(
                    "unknown",
                    reason="selection_dependencies_unavailable",
                    plan_status=plan.get("status"),
                    evaluation_status=evaluated.get("status"),
                )
            spec = plan["event"]["identity"]["plan"]
            evaluation_identity = evaluated["event"]["identity"]
            if evaluation_identity["plan_id"] != plan_id:
                return _result("unknown", reason="evaluation_plan_mismatch")
            if now <= _instant(spec["training_cutoff"]):
                return _result("waiting", reason="training_cutoff_not_passed")
            source = _source()
            verifier = verifier_v1.identity()
            choice = _choose(spec, evaluation_identity["evaluation"])
            observed = _instant(session.clock())
            deadline = observed + timedelta(seconds=write_budget_seconds)
            identity = {
                "policy_id": plan_id,
                "fund_code": spec["action"],
                "target_date": spec["training_cutoff"],
                "decision": {"observed_at": observed.isoformat(), "deadline": deadline.isoformat()},
                "plan_id": plan_id,
                "plan_event_sha256": plan["event"]["event_sha256"],
                "evaluation_id": evaluation_id,
                "evaluation_event_sha256": evaluated["event"]["event_sha256"],
                "choice": choice,
                "choice_sha256": directories._digest(choice),
                "source": source,
                "verifier": verifier,
                "frozen_research_source": plan["event"]["identity"]["source"],
            }

            def validate():
                check()
                if (
                    _source() != source
                    or verifier_v1.identity() != verifier
                    or freeze.read_plan(session, plan_id).get("event") != plan["event"]
                    or freeze.read_evaluation(session, evaluation_id).get("event")
                    != evaluated["event"]
                ):
                    raise ValueError("selection_dependency_changed")

            key = (str(session.ledger.root.resolve()), plan_id)
            _UNCERTAIN.add(key)
            saved = proofs._save(session, *_EVENTS, identity, deadline, check, validate)
            if saved["status"] != "observed":
                return _result(
                    "unknown", reason="selection_write_incomplete", event=saved.get("event")
                )
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded",
                selection_id=saved["event"]["record_id"],
                event=saved["event"],
                sync_observation=saved["final_sync_observation"],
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
            "unknown", reason="selection_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
