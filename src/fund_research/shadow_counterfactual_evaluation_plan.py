"""事前登记固定期限影子模型的独立未来评价协议。

冻结原影子计划、准时模型完成凭证、基金日历和入选规则、未来窗口、训练日期
等权频率基线与覆盖口径。登记期间复用 Ledger 锁、模型只读核验、账户保留锁及
写后回执；无模型或依赖变化时等待，完成后不创建信号、交易、标签或收益提醒。
最终记录同步后的实际观察须早于开始；最后一层观察记录的持久化仍无法独立认证。
评价事件须晚于或等于影子计划与模型各自的完成观察，旧记录缺该证明保持未知。
评价网格和模型表现由后续独立入口生成；独立时钟及完成凭证持久化认证未知。
"""

import hashlib
import math
import uuid
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
from exchange_calendars.errors import CalendarError
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sklearn.dummy import DummyClassifier

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import shadow_counterfactual_model_load as model_load
from . import shadow_counterfactual_model_registry as models
from . import shadow_counterfactual_protocol as plans
from . import shadow_counterfactual_training as training
from . import trusted_model_bytes
from .paper import FundRules, _instant, _offset, _session

_EVENTS = "shadow_counterfactual_evaluation_plans"
_RECEIPTS = "shadow_counterfactual_evaluation_plan_receipts"
_COMPLETIONS = "shadow_counterfactual_evaluation_plan_completions"
_FINALIZATIONS = "shadow_counterfactual_evaluation_plan_finalizations"
_SYNC_OBSERVATIONS = "shadow_counterfactual_evaluation_plan_sync_observations"
_UNCERTAINTIES = "shadow_counterfactual_evaluation_plan_uncertainties"
_ZONE = ZoneInfo("Asia/Shanghai")
_POLICY_UNSPECIFIED = object()


class FutureEvaluationProtocol(BaseModel):
    """评价日期为观察窗口开始至目标净值日截止，均以北京时间解释。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["shadow_counterfactual_future_evaluation_v1"] = (
        "shadow_counterfactual_future_evaluation_v1"
    )
    plan_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    start_at: AwareDatetime
    end_target_date: date
    coverage: Literal["all_expected_open_fund_windows_then_qualified_nav_predictions"] = (
        "all_expected_open_fund_windows_then_qualified_nav_predictions"
    )
    scoring: Literal["paired_settled_nonzero_fixed_horizon_brier_equal_target_dates"] = (
        "paired_settled_nonzero_fixed_horizon_brier_equal_target_dates"
    )
    source_overlap: Literal["preserve_and_report_independent_subset"] = (
        "preserve_and_report_independent_subset"
    )

    @model_validator(mode="after")
    def valid_window(self):
        if self.start_at.astimezone(_ZONE).date() > self.end_target_date:
            raise ValueError("invalid future evaluation window")
        return self


def _source_identity():
    paths = (
        Path(__file__),
        Path(model_load.__file__),
        Path(plans.__file__),
        Path(training.__file__),
    )
    return {
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "model_runtime": models._source_identity(),
    }


_LOADED_SOURCE = _source_identity()


def _baseline(samples, cutoff):
    """从模型固定的训练案例重算逐目标日等权正例频率。"""
    if not isinstance(samples, list) or not samples:
        raise ValueError("baseline samples unavailable")
    seen = set()
    for row in samples:
        day = date.fromisoformat(row["target_nav_date"])
        if (
            day.isoformat() != row["target_nav_date"]
            or type(row["label"]) is not int
            or row["label"] not in (0, 1)
            or _instant(row["label_available_at"]) >= cutoff
            or row["case_id"] in seen
        ):
            raise ValueError("invalid baseline sample")
        seen.add(row["case_id"])
    labels = np.asarray([row["label"] for row in samples], dtype=int)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("baseline requires both classes")
    counts = Counter(row["target_nav_date"] for row in samples)
    weights = np.asarray([1 / counts[row["target_nav_date"]] for row in samples])
    classifier = DummyClassifier(strategy="prior").fit(
        np.zeros((len(samples), 1)), labels, sample_weight=weights
    )
    probability = float(classifier.predict_proba([[0]])[0, list(classifier.classes_).index(1)])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("invalid baseline probability")
    return {
        "probability": probability,
        "weighting": "equal_target_dates",
        "n_cases": len(samples),
        "n_target_dates": len(counts),
        "sample_sha256": directories._digest(samples),
    }


def _dependencies(session, protocol):
    """调用方持有周期与账本锁；读取当前可认证的计划和模型。"""
    plan = plans.read_plan(session, protocol.plan_id)
    if (
        plan["timing_status"] != "before_start"
        or plan["current_configuration_status"] != "matching"
        or plan["current_source_status"] != "matching"
    ):
        raise ValueError("shadow plan unavailable")
    policy = plans.parse_protocol(plan["protocol"])
    plan_completed_at = plan["confirmation"]["confirmed_at"]
    plan_completion_sha256 = plan["confirmation"]["confirmation_sha256"]
    if plans._automatic(plan["protocol"]):
        completed = [
            row
            for row in session.ledger._read(plans._AUTOMATIC_COMPLETIONS)
            if row["event_id_ref"] == plan["event_id"]
        ]
        if len(completed) != 1:
            raise ValueError("shadow plan completion unavailable")
        plan_completed_at = completed[0]["observed_at"]
        plan_completion_sha256 = completed[0]["completion_sha256"]
    if (
        _instant(protocol.start_at) < _instant(policy.start_at)
        or protocol.end_target_date > policy.end_date
    ):
        raise ValueError("evaluation window outside shadow plan")
    inspected = model_load.inspect_counterfactual_model(session, protocol.model_id)
    if inspected.get("status") != "available" or inspected.get("plan_id") != protocol.plan_id:
        raise ValueError("fixed-horizon model unavailable for plan")
    if _instant(inspected["model_completed_at"]) >= _instant(protocol.start_at):
        raise ValueError("model completion must precede evaluation start")
    now = _instant(session.clock())
    events, receipts, confirmations, completions, uncertain = models._records(session.ledger, now)
    rows = [event for event in events.values() if event["model_id"] == protocol.model_id]
    if len(rows) != 1:
        raise ValueError("model event unavailable")
    event = rows[0]
    completion = completions.get(event["event_id"])
    if (
        event["event_id"] in uncertain
        or completion is None
        or receipts.get(event["event_id"]) is None
        or confirmations.get(event["event_id"]) is None
        or event["identity"]["plan_id"] != protocol.plan_id
        or event["identity"]["target"] != training._TARGET
        or event["model_sha256"] != inspected["model_sha256"]
        or _instant(completion["observed_at"]) != _instant(inspected["model_completed_at"])
    ):
        raise ValueError("model completion proof unavailable")
    samples = event["evaluation"]["samples"]
    baseline = _baseline(samples, _instant(event["identity"]["training_cutoff"]))
    first_target = None
    day = protocol.start_at.astimezone(_ZONE).date()
    while day <= protocol.end_target_date:
        cutoff = datetime.combine(day, policy.observation_cutoff, _ZONE)
        if _instant(cutoff) >= _instant(protocol.start_at):
            for fund in policy.funds.values():
                if fund.rules.subscription_allowed and _session(day, fund.rules):
                    target = _offset(day, 1, fund.rules)
                    if target <= protocol.end_target_date:
                        first_target = target if first_target is None else min(first_target, target)
        day += timedelta(days=1)
    if first_target is None:
        raise ValueError("evaluation has no expected open fund windows")
    if any(date.fromisoformat(row["holding_end"]) >= first_target for row in samples):
        raise ValueError("future evaluation overlaps training holdings")
    return {
        "plan_event_sha256": plan["event_sha256"],
        "plan_confirmation_sha256": plan["confirmation"]["confirmation_sha256"],
        "plan_completion_sha256": plan_completion_sha256,
        "plan_completed_at": plan_completed_at,
        "plan_protocol": plan["protocol"],
        "model_event_id": event["event_id"],
        "model_event_sha256": event["event_sha256"],
        "model_sha256": event["model_sha256"],
        "model_completion_sha256": completion["completion_sha256"],
        "model_completed_at": completion["observed_at"],
        "model_input_sha256": event["identity"]["input_sha256"],
        "baseline": baseline,
        "first_target_date": first_target.isoformat(),
        "label_target": training._TARGET,
        "label_quality": training._QUALITY,
    }


def _records(ledger, now, *, include_unfinalized=False):
    events, receipts, completions, uncertain = {}, {}, {}, set()
    for item in ledger._read(_EVENTS):
        uuid.UUID(item["event_id"])
        ident = item["identity"]
        FutureEvaluationProtocol.model_validate(ident["protocol"])
        if (
            item["event_id"] in events
            or item["plan_id"] != directories._digest(ident)
            or item["event_sha256"]
            != directories._digest({k: v for k, v in item.items() if k != "event_sha256"})
            or _instant(item["recorded_at"]) > now
            or _instant(item["recorded_at"]) >= _instant(ident["protocol"]["start_at"])
        ):
            raise ValueError("invalid future evaluation event")
        events[item["event_id"]] = item
    for name, result, key in (
        (_RECEIPTS, receipts, "receipt"),
        (_COMPLETIONS, completions, "completion"),
    ):
        for row in ledger._read(name):
            event = events[row["event_id"]]
            if (
                row["event_id"] in result
                or row["event_sha256"] != event["event_sha256"]
                or row[f"{key}_sha256"]
                != directories._digest({k: v for k, v in row.items() if k != f"{key}_sha256"})
                or not _instant(event["recorded_at"]) <= _instant(row["observed_at"]) <= now
                or _instant(row["observed_at"])
                >= _instant(event["identity"]["protocol"]["start_at"])
            ):
                raise ValueError("invalid future evaluation proof")
            if key == "completion":
                receipt = receipts[row["event_id"]]
                if row["receipt_sha256"] != receipt["receipt_sha256"] or _instant(
                    row["observed_at"]
                ) < _instant(receipt["observed_at"]):
                    raise ValueError("completion must follow receipt")
            result[row["event_id"]] = row
    for row in ledger._read(_UNCERTAINTIES):
        event = events[row["event_id"]]
        if row["event_sha256"] != event["event_sha256"] or row[
            "uncertainty_sha256"
        ] != directories._digest({k: v for k, v in row.items() if k != "uncertainty_sha256"}):
            raise ValueError("invalid evaluation uncertainty")
        uncertain.add(row["event_id"])
    finalized = {}
    for row in ledger._read(_FINALIZATIONS):
        event = events[row["event_id"]]
        completion = completions[row["event_id"]]
        if (
            set(row)
            != {
                "event_id",
                "event_sha256",
                "completion_sha256",
                "observed_at",
                "finalization_sha256",
            }
            or row["event_id"] in finalized
            or row["event_sha256"] != event["event_sha256"]
            or row["completion_sha256"] != completion["completion_sha256"]
            or row["finalization_sha256"]
            != directories._digest({k: v for k, v in row.items() if k != "finalization_sha256"})
            or not _instant(completion["observed_at"])
            <= _instant(row["observed_at"])
            < _instant(event["identity"]["protocol"]["start_at"])
            or _instant(row["observed_at"]) > now
        ):
            raise ValueError("invalid future evaluation finalization")
        finalized[row["event_id"]] = row
    sync_observations = {}
    for row in ledger._read(_SYNC_OBSERVATIONS):
        event = events[row["event_id"]]
        finalization = finalized[row["event_id"]]
        if (
            set(row)
            != {
                "event_id",
                "event_sha256",
                "finalization_sha256",
                "observed_at",
                "observation_sha256",
            }
            or row["event_id"] in sync_observations
            or row["event_sha256"] != event["event_sha256"]
            or row["finalization_sha256"] != finalization["finalization_sha256"]
            or row["observation_sha256"]
            != directories._digest({k: v for k, v in row.items() if k != "observation_sha256"})
            or not _instant(finalization["observed_at"])
            <= _instant(row["observed_at"])
            < _instant(event["identity"]["protocol"]["start_at"])
            or _instant(row["observed_at"]) > now
        ):
            raise ValueError("invalid finalization sync observation")
        sync_observations[row["event_id"]] = row
    if not include_unfinalized:
        completions = {
            key: value
            for key, value in completions.items()
            if key in finalized and key in sync_observations and _event_time_valid(events[key])
        }
    return events, receipts, completions, uncertain


def _event_time_valid(event):
    """旧事件缺少依赖完成时间时不认证其事前顺序。"""
    try:
        deps = event["identity"]["dependencies"]
        recorded = _instant(event["recorded_at"])
        return all(
            _instant(deps[key]) <= recorded for key in ("plan_completed_at", "model_completed_at")
        )
    except (KeyError, TypeError, ValueError):
        return False


def _target_keys(protocol, shadow_policy, *, after=None):
    """从冻结基金日历构造可提交窗口对应的基金与目标净值日。"""
    cutoff = time.fromisoformat(shadow_policy["observation_cutoff"])
    if cutoff.tzinfo is not None:
        raise ValueError("shadow observation cutoff must be local time")
    start = _instant(protocol["start_at"])
    end = date.fromisoformat(protocol["end_target_date"])
    day = start.astimezone(_ZONE).date()
    funds = {
        code: FundRules.model_validate(item["rules"])
        for code, item in shadow_policy["funds"].items()
    }
    if not funds:
        raise ValueError("shadow fund rules unavailable")
    result = set()
    while day <= end:
        deadline = _instant(datetime.combine(day, cutoff, _ZONE))
        if deadline >= start and (after is None or deadline >= _instant(after)):
            for code, rules in funds.items():
                if rules.subscription_allowed and _session(day, rules):
                    target = _offset(day, 1, rules)
                    if target <= end:
                        result.add((code, target.isoformat()))
        day += timedelta(days=1)
    return result


def _overlap(
    left,
    right,
    left_shadow_policy=None,
    right_shadow_policy=None,
    registered_shadow_policy=_POLICY_UNSPECIFIED,
):
    """同计划同模型仅对相同基金和目标日判冲突；旧证明不足时保守判重。"""
    if left["plan_id"] != right["plan_id"] or left["model_id"] != right["model_id"]:
        return False
    left_start = _instant(left["start_at"]).astimezone(_ZONE).date()
    right_start = _instant(right["start_at"]).astimezone(_ZONE).date()
    broad = left_start <= date.fromisoformat(
        right["end_target_date"]
    ) and right_start <= date.fromisoformat(left["end_target_date"])
    if not broad:
        return False
    if not left_shadow_policy or not right_shadow_policy:
        return True
    if left_shadow_policy != right_shadow_policy or (
        registered_shadow_policy is not _POLICY_UNSPECIFIED
        and (not registered_shadow_policy or left_shadow_policy != registered_shadow_policy)
    ):
        return True
    try:
        return bool(
            _target_keys(left, left_shadow_policy) & _target_keys(right, right_shadow_policy)
        )
    except (KeyError, ValueError, TypeError, CalendarError):
        return True


def register_future_evaluation(session, protocol):
    """在未来窗口前登记或按真实时刻恢复同一评价协议。"""
    request = FutureEvaluationProtocol.model_validate(protocol).model_dump(mode="json")
    protocol = FutureEvaluationProtocol.model_validate(request)
    event_written = False
    try:
        with (
            session.lock,
            session.ledger.lock,
            directories._pinned_root(session.ledger) as check_root,
        ):
            now = _instant(session.clock())
            if _source_identity() != _LOADED_SOURCE:
                return {"status": "waiting", "reason": "evaluation_source_changed"}
            events, receipts, raw_completions, uncertain = _records(
                session.ledger, now, include_unfinalized=True
            )
            shadow_events = plans._records(session.ledger, now)[0]
            shadow_event = shadow_events.get(request["plan_id"])
            request_policy = shadow_event["identity"]["policy"] if shadow_event else None
            same = [row for row in events.values() if row["identity"]["protocol"] == request]
            conflicts = [
                row
                for row in events.values()
                if _overlap(
                    row["identity"]["protocol"],
                    request,
                    row["identity"].get("dependencies", {}).get("plan_protocol"),
                    request_policy,
                    request_policy,
                )
                and row not in same
            ]
            if len(same) > 1 or conflicts:
                return {
                    "status": "unknown" if same else "waiting",
                    "reason": "overlapping_evaluation_window",
                }
            event = same[0] if same else None
            event_written = event is not None
            if event and event["event_id"] in uncertain:
                return {"status": "unknown", "reason": "evaluation_completion_unknown"}
            dependencies = _dependencies(session, protocol)
            identity = {
                "protocol": request,
                "dependencies": dependencies,
                "source_identity": _LOADED_SOURCE,
            }
            plan_id = directories._digest(identity)
            if event and event["plan_id"] != plan_id:
                return {"status": "unknown", "reason": "frozen_evaluation_dependencies_changed"}
            if event and not _event_time_valid(event):
                return {"status": "unknown", "reason": "evaluation_dependency_time_invalid"}
            ready = _records(session.ledger, _instant(session.clock()))[2]
            if event and event["event_id"] in ready:
                finalization = next(
                    row
                    for row in session.ledger._read(_FINALIZATIONS)
                    if row["event_id"] == event["event_id"]
                )
                sync_observation = next(
                    row
                    for row in session.ledger._read(_SYNC_OBSERVATIONS)
                    if row["event_id"] == event["event_id"]
                )
                return {
                    "status": "registered",
                    "event": event,
                    "receipt": receipts[event["event_id"]],
                    "completion": ready[event["event_id"]],
                    "finalization": finalization,
                    "finalization_sync_observation": sync_observation,
                    "created": False,
                    "independent_time_authentication": "unknown",
                    "completion_durability_authentication": "unknown",
                    "training_snapshot_observation_scope": "local_observation_non_atomic",
                }
            if _instant(session.clock()) >= _instant(protocol.start_at):
                return {
                    "status": "unknown" if event else "waiting",
                    "reason": "evaluation_start_not_future",
                }
            if _dependencies(session, protocol) != dependencies:
                return {
                    "status": "unknown" if event else "waiting",
                    "reason": "evaluation_dependencies_changed",
                }
            model_events = models._records(session.ledger, _instant(session.clock()))[0]
            model = model_events[dependencies["model_event_id"]]
            model_root = session.root / "shadow-counterfactual-models"

            def check_dependencies(check_training):
                check_root()
                check_training()
                checked = _instant(session.clock())
                shadow_events, _, shadow_confirmations = plans._records(session.ledger, checked)
                shadow_event = shadow_events[protocol.plan_id]
                shadow_confirmation = shadow_confirmations[shadow_event["event_id"]]
                plans._verify_bound_records(session, shadow_event, checked)
                if plans._automatic(shadow_event["identity"]["policy"]):
                    shadow_completions = [
                        row
                        for row in session.ledger._read(plans._AUTOMATIC_COMPLETIONS)
                        if row["event_id_ref"] == shadow_event["event_id"]
                    ]
                    if len(shadow_completions) != 1:
                        raise ValueError("shadow plan completion unavailable")
                    shadow_completed_at = shadow_completions[0]["observed_at"]
                    shadow_completed_hash = shadow_completions[0]["completion_sha256"]
                else:
                    shadow_completed_at = shadow_confirmation["confirmed_at"]
                    shadow_completed_hash = shadow_confirmation["confirmation_sha256"]
                (
                    model_events,
                    model_receipts,
                    model_confirmations,
                    model_completions,
                    model_uncertain,
                ) = models._records(session.ledger, checked)
                if (
                    shadow_event["event_sha256"] != dependencies["plan_event_sha256"]
                    or shadow_confirmation["confirmation_sha256"]
                    != dependencies["plan_confirmation_sha256"]
                    or shadow_completed_at != dependencies["plan_completed_at"]
                    or shadow_completed_hash != dependencies["plan_completion_sha256"]
                    or plans._configuration(session, shadow_event["identity"]["policy"])
                    != shadow_event["identity"]["configuration"]
                    or model_events.get(dependencies["model_event_id"]) != model
                    or dependencies["model_event_id"] not in model_receipts
                    or dependencies["model_event_id"] not in model_confirmations
                    or model_completions[dependencies["model_event_id"]]["completion_sha256"]
                    != dependencies["model_completion_sha256"]
                    or dependencies["model_event_id"] in model_uncertain
                    or _source_identity() != _LOADED_SOURCE
                    or hashlib.sha256(
                        trusted_model_bytes.read_bytes(model_root, dependencies["model_sha256"])
                    ).hexdigest()
                    != dependencies["model_sha256"]
                ):
                    raise ValueError("evaluation bound proof changed")

            # 完整快照在保留锁外复核，避免嵌套获取同一 SQLite 写锁。
            with models._reserve_training(session, model["evaluation"]) as check_training:
                check_dependencies(check_training)
                recorded = _instant(session.clock())
                if recorded < now or any(
                    recorded < _instant(dependencies[key])
                    for key in ("plan_completed_at", "model_completed_at")
                ):
                    return {
                        "status": "unknown" if event else "waiting",
                        "reason": "evaluation_dependency_time_invalid",
                    }
                if recorded >= _instant(protocol.start_at):
                    return {
                        "status": "unknown" if event else "waiting",
                        "reason": "evaluation_start_reached",
                    }
                created = event is None
                if event is None:
                    event = {
                        "plan_id": plan_id,
                        "event_id": str(uuid.uuid4()),
                        "identity": identity,
                        "recorded_at": recorded.isoformat(),
                    }
                    event["event_sha256"] = directories._digest(event)
                    event_written = True
                    session.ledger._append(_EVENTS, event)
                    registry._sync(session.ledger, _EVENTS, check_root)
                else:
                    registry._sync(session.ledger, _EVENTS, check_root)
                check_dependencies(check_training)
                receipt = receipts.get(event["event_id"])
                if receipt is None:
                    observed = _instant(session.clock())
                    if not _instant(event["recorded_at"]) <= observed < _instant(protocol.start_at):
                        return {"status": "unknown", "reason": "receipt_not_before_start"}
                    receipt = {
                        "event_id": event["event_id"],
                        "event_sha256": event["event_sha256"],
                        "observed_at": observed.isoformat(),
                    }
                    receipt["receipt_sha256"] = directories._digest(receipt)
                    session.ledger._append(_RECEIPTS, receipt)
                    registry._sync(session.ledger, _RECEIPTS, check_root)
                else:
                    registry._sync(session.ledger, _RECEIPTS, check_root)
                check_dependencies(check_training)

            # 再次完整读取模型与训练快照，然后锁定账户核对并写完成凭证。
            if _dependencies(session, protocol) != dependencies:
                return {"status": "unknown", "reason": "evaluation_dependencies_changed"}
            with models._reserve_training(session, model["evaluation"]) as check_training:
                check_dependencies(check_training)
                current = _records(
                    session.ledger, _instant(session.clock()), include_unfinalized=True
                )
                if (
                    current[0].get(event["event_id"]) != event
                    or current[1].get(event["event_id"]) != receipt
                ):
                    raise ValueError("evaluation registration changed")
                completion = current[2].get(event["event_id"])
                if completion is None:
                    completed = _instant(session.clock())
                    if (
                        not _instant(receipt["observed_at"])
                        <= completed
                        < _instant(protocol.start_at)
                    ):
                        return {"status": "unknown", "reason": "completion_not_before_start"}
                    completion = {
                        "event_id": event["event_id"],
                        "event_sha256": event["event_sha256"],
                        "receipt_sha256": receipt["receipt_sha256"],
                        "observed_at": completed.isoformat(),
                    }
                    completion["completion_sha256"] = directories._digest(completion)
                    session.ledger._append(_COMPLETIONS, completion)
                    registry._sync(session.ledger, _COMPLETIONS, check_root)
                else:
                    registry._sync(session.ledger, _COMPLETIONS, check_root)
                check_dependencies(check_training)

            # 最终记录之前再次读取完整依赖；若中断，未最终确认的记录只显示 unknown。
            if _dependencies(session, protocol) != dependencies:
                return {"status": "unknown", "reason": "evaluation_dependencies_changed"}
            with models._reserve_training(session, model["evaluation"]) as check_training:
                check_dependencies(check_training)
                current = _records(
                    session.ledger, _instant(session.clock()), include_unfinalized=True
                )
                if (
                    current[0].get(event["event_id"]) != event
                    or current[1].get(event["event_id"]) != receipt
                    or current[2].get(event["event_id"]) != completion
                    or event["event_id"] in current[3]
                ):
                    raise ValueError("evaluation completion changed")
                if any(
                    _overlap(
                        row["identity"]["protocol"],
                        request,
                        row["identity"].get("dependencies", {}).get("plan_protocol"),
                        dependencies.get("plan_protocol", request_policy),
                        request_policy,
                    )
                    for row in current[0].values()
                    if row["event_id"] != event["event_id"]
                ):
                    return {"status": "unknown", "reason": "overlapping_evaluation_window"}
                finished = _instant(session.clock())
                if (
                    not _instant(completion["observed_at"])
                    <= finished
                    < _instant(protocol.start_at)
                ):
                    return {"status": "unknown", "reason": "finalization_not_before_start"}
                prior_finalizations = [
                    row
                    for row in session.ledger._read(_FINALIZATIONS)
                    if row["event_id"] == event["event_id"]
                ]
                if prior_finalizations:
                    finalization = prior_finalizations[0]
                else:
                    finalization = {
                        "event_id": event["event_id"],
                        "event_sha256": event["event_sha256"],
                        "completion_sha256": completion["completion_sha256"],
                        "observed_at": finished.isoformat(),
                    }
                    finalization["finalization_sha256"] = directories._digest(finalization)
                    session.ledger._append(_FINALIZATIONS, finalization)
                registry._sync(session.ledger, _FINALIZATIONS, check_root)
                sync_time = _instant(session.clock())
                if (
                    not _instant(finalization["observed_at"])
                    <= sync_time
                    < _instant(protocol.start_at)
                ):
                    return {"status": "unknown", "reason": "finalization_sync_not_before_start"}
                sync_observation = {
                    "event_id": event["event_id"],
                    "event_sha256": event["event_sha256"],
                    "finalization_sha256": finalization["finalization_sha256"],
                    "observed_at": sync_time.isoformat(),
                }
                sync_observation["observation_sha256"] = directories._digest(sync_observation)
                session.ledger._append(_SYNC_OBSERVATIONS, sync_observation)
                registry._sync(session.ledger, _SYNC_OBSERVATIONS, check_root)
                return {
                    "status": "registered",
                    "event": event,
                    "receipt": receipt,
                    "completion": completion,
                    "finalization": finalization,
                    "finalization_sync_observation": sync_observation,
                    "created": created,
                    "independent_time_authentication": "unknown",
                    "completion_durability_authentication": "unknown",
                    "training_snapshot_observation_scope": "local_observation_non_atomic",
                }
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {
            "status": "unknown" if event_written else "waiting",
            "reason": f"dependency_unavailable: {exc}",
        }


def read_future_evaluation(session, evaluation_plan_id):
    """只读重验评价协议、完成凭证及冻结依赖；供后续网格和评分入口使用。"""
    if (
        not isinstance(evaluation_plan_id, str)
        or len(evaluation_plan_id) != 64
        or any(c not in "0123456789abcdef" for c in evaluation_plan_id)
    ):
        raise ValueError("invalid evaluation plan identity")
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, receipts, completions, uncertain = _records(session.ledger, now)
            matches = [item for item in events.values() if item["plan_id"] == evaluation_plan_id]
            if len(matches) != 1:
                return {"status": "waiting", "reason": "evaluation_plan_unavailable"}
            event = matches[0]
            event_id = event["event_id"]
            shadow_events = plans._records(session.ledger, now)[0]
            shadow_event = shadow_events.get(event["identity"]["protocol"]["plan_id"])
            registered_policy = shadow_event["identity"]["policy"] if shadow_event else None
            if any(
                _overlap(
                    item["identity"]["protocol"],
                    event["identity"]["protocol"],
                    item["identity"].get("dependencies", {}).get("plan_protocol"),
                    event["identity"].get("dependencies", {}).get("plan_protocol"),
                    registered_policy,
                )
                for item in events.values()
                if item["event_id"] != event_id
            ):
                return {"status": "unknown", "reason": "overlapping_evaluation_window"}
            receipt, completion = receipts.get(event_id), completions.get(event_id)
            if not receipt or not completion or event_id in uncertain:
                return {"status": "unknown", "reason": "evaluation_completion_unknown"}
            if (
                _source_identity() != _LOADED_SOURCE
                or event["identity"]["source_identity"] != _LOADED_SOURCE
            ):
                return {"status": "waiting", "reason": "evaluation_source_changed"}
            protocol = FutureEvaluationProtocol.model_validate(event["identity"]["protocol"])
            if _dependencies(session, protocol) != event["identity"]["dependencies"]:
                return {"status": "waiting", "reason": "evaluation_dependencies_changed"}
            finalizations = session.ledger._read(_FINALIZATIONS)
            matching_finalizations = [
                item for item in finalizations if item["event_id"] == event_id
            ]
            if len(matching_finalizations) != 1:
                return {"status": "unknown", "reason": "evaluation_completion_unknown"}
            finalization = matching_finalizations[0]
            sync_observations = session.ledger._read(_SYNC_OBSERVATIONS)
            matching_sync = [item for item in sync_observations if item["event_id"] == event_id]
            if len(matching_sync) != 1:
                return {"status": "unknown", "reason": "evaluation_completion_unknown"}
            sync_observation = matching_sync[0]
            for name in (_EVENTS, _RECEIPTS, _COMPLETIONS, _FINALIZATIONS, _SYNC_OBSERVATIONS):
                registry._sync(session.ledger, name, check)
            if uncertain:
                registry._sync(session.ledger, _UNCERTAINTIES, check)
            after = _records(session.ledger, _instant(session.clock()))
            if (
                after[0].get(event_id) != event
                or after[1].get(event_id) != receipt
                or after[2].get(event_id) != completion
                or event_id in after[3]
                or session.ledger._read(_FINALIZATIONS) != finalizations
                or session.ledger._read(_SYNC_OBSERVATIONS) != sync_observations
                or _source_identity() != _LOADED_SOURCE
                or _dependencies(session, protocol) != event["identity"]["dependencies"]
            ):
                return {"status": "unknown", "reason": "evaluation_proof_changed"}
            check()
            return {
                "status": "registered",
                "event": event,
                "receipt": receipt,
                "completion": completion,
                "finalization": finalization,
                "finalization_sync_observation": sync_observation,
                "independent_time_authentication": "unknown",
                "completion_durability_authentication": "unknown",
                "training_snapshot_observation_scope": "local_observation_non_atomic",
            }
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {"status": "waiting", "reason": f"dependency_unavailable: {exc}"}
