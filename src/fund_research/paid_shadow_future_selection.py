# 功能概述：在未来信号窗口开始前冻结模型选择及所依据的评价快照。
# 代码库关系：复用未来计划类型、本地事件证明和模型登记，不执行信号或订单。
# 输入输出与副作用：向本地账本追加选择证明；重试沿用原请求和观察结果。

import hashlib
from pathlib import Path

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_assessment as assessment
from . import paid_shadow_adoption_policy as policies
from . import paid_shadow_future as future
from . import paid_shadow_model as models
from . import paired_portfolio_protocol as directories
from .paper import _instant

_NAMES = (
    "paid_shadow_future_selections",
    "paid_shadow_future_selection_observations",
    "paid_shadow_future_selection_finals",
)
_POLICY = "future_model_selection_v1"


def _validate_policy_selection(spec, selection, policy_event, decision_at):
    previous = future.FuturePlan.model_validate(policy_event["identity"]["plan"])
    if (
        previous.action != spec.action
        or previous.target != spec.target
        or set(previous.fund_codes) != set(spec.fund_codes)
        or _instant(previous.end_at) >= _instant(spec.start_at)
    ):
        raise ValueError("selection_policy_scope_invalid")
    checked = selection["assessment"]
    if selection.get("status") == "waiting":
        if (
            checked.get("status") != "waiting"
            or selection.get("reason") != checked.get("reason")
            or spec.model_id != previous.model_id
        ):
            raise ValueError("selection_pending_invalid")
        if (
            checked.get("reason") == "assessment_window_open"
            and _instant(previous.end_at) <= decision_at
        ):
            raise ValueError("selection_window_already_closed")
    else:
        if (
            checked.get("status") != "observed"
            or checked.get("policy_id") != policy_event["record_id"]
            or checked.get("outcome") != selection.get("outcome")
            or checked.get("observed_at") != selection.get("observed_at")
            or not _instant(previous.end_at) <= _instant(checked["observed_at"]) <= decision_at
        ):
            raise ValueError("selection_assessment_invalid")
        if checked["outcome"] not in {
            "research_threshold_reached",
            "research_threshold_not_reached",
            "insufficient_samples",
        }:
            raise ValueError("selection_outcome_invalid")
        if (
            checked["outcome"] == "research_threshold_reached"
            and spec.model_id != previous.model_id
        ):
            raise ValueError("selection_model_mismatch")


def _source():
    root = Path(__file__).parent
    names = (
        "paid_shadow_future_selection.py",
        "paid_shadow_future_defaults.py",
        "paid_shadow_adoption_assessment.py",
        "paid_shadow_adoption_comparison.py",
    )
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def read_selection(session, action, start):
    """读取特定方向和开始时间的事前选择；不完整证明保持未知。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, observations, finals = proofs._records(session.ledger, now, *_NAMES)
            matched = [
                event
                for event in events.values()
                if event["identity"]["fund_code"] == action
                and _instant(event["identity"]["target_date"]) == _instant(start)
            ]
            if not matched:
                return {"status": "waiting", "reason": "selection_unavailable"}
            if len(matched) != 1:
                raise ValueError("selection_identity_ambiguous")
            event = matched[0]
            identity = event["identity"]
            if event["event_id"] not in observations or event["event_id"] not in finals:
                return {"status": "unknown", "reason": "selection_completion_unavailable"}
            request = future.FuturePlan.model_validate(identity["request"])
            if (
                identity["policy_id"] != _POLICY
                or request.action != action
                or _instant(request.start_at) != _instant(start)
                or _instant(identity["decision"]["deadline"]) != _instant(start)
                or identity["request_sha256"] != directories._digest(identity["request"])
                or identity["selection_sha256"] != directories._digest(identity["selection"])
            ):
                raise ValueError("selection_identity_invalid")
            model = models.read_model(session, request.model_id)
            if (
                model.get("status") != "locally_recorded"
                or model["event"]["event_sha256"] != identity["model_event_sha256"]
                or _instant(model["sync_observation"]["observed_at"])
                >= _instant(event["recorded_at"])
            ):
                raise ValueError("selection_model_unavailable")
            selection = identity["selection"]
            if "policy_id" in selection:
                policy_events, _, policy_finals = proofs._records(
                    session.ledger, now, *policies._NAMES
                )
                matched_policies = [
                    item
                    for item in policy_events.values()
                    if item["record_id"] == selection["policy_id"]
                ]
                if (
                    len(matched_policies) != 1
                    or matched_policies[0]["event_id"] not in policy_finals
                    or matched_policies[0]["event_sha256"] != selection["policy_event_sha256"]
                ):
                    raise ValueError("selection_policy_unavailable")
                _validate_policy_selection(
                    request,
                    selection,
                    matched_policies[0],
                    _instant(identity["decision"]["observed_at"]),
                )
            check()
            return {
                "status": "locally_recorded",
                "event": event,
                "request": identity["request"],
                "selection": identity["selection"],
            }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return {"status": "unknown", "reason": "selection_read_unavailable", "detail": str(exc)}


def freeze_selection(session, request, selection):
    """保存本次选择；窗口已有选择时恢复原请求。"""
    try:
        spec = future.FuturePlan.model_validate(request)
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            existing = read_selection(session, spec.action, spec.start_at)
            if existing["status"] != "waiting":
                return existing
            now = _instant(session.clock())
            if now >= _instant(spec.start_at):
                return {"status": "waiting", "reason": "selection_window_started"}
            if (
                selection.get("status") != "waiting"
                and selection.get("observed_at")
                and _instant(selection["observed_at"]) > now
            ):
                raise ValueError("assessment_observed_in_future")
            model = models.read_model(session, spec.model_id)
            if (
                model.get("status") != "locally_recorded"
                or _instant(model["sync_observation"]["observed_at"]) >= now
            ):
                return {"status": "unknown", "reason": "selected_model_unavailable"}
            events, _, finals = proofs._records(session.ledger, now, *policies._NAMES)
            relevant = []
            for item in events.values():
                old = future.FuturePlan.model_validate(item["identity"]["plan"])
                if (
                    old.action == spec.action
                    and old.target == spec.target
                    and set(old.fund_codes) == set(spec.fund_codes)
                    and _instant(old.end_at) < _instant(spec.start_at)
                ):
                    relevant.append((_instant(old.end_at), item))
            policy_event = None
            if "policy_id" in selection:
                matches = [
                    item for item in events.values() if item["record_id"] == selection["policy_id"]
                ]
                if (
                    len(matches) != 1
                    or matches[0]["event_id"] not in finals
                    or matches[0]["event_sha256"] != selection["policy_event_sha256"]
                ):
                    raise ValueError("selection_policy_unavailable")
                policy_event = matches[0]
                verified_policy = policies.read_policy(session, selection["policy_id"])
                if (
                    verified_policy.get("status") != "locally_recorded"
                    or verified_policy.get("event") != policy_event
                ):
                    raise ValueError("selection_policy_dependencies_unavailable")
                latest_end = max(end for end, _ in relevant)
                if [item["record_id"] for end, item in relevant if end == latest_end] != [
                    policy_event["record_id"]
                ]:
                    raise ValueError("selection_latest_policy_ambiguous")
                _validate_policy_selection(spec, selection, policy_event, now)
                if selection.get("reason") != "assessment_window_open":
                    current = assessment.assess_policy(session, selection["policy_id"])
                    expected = selection["assessment"]
                    if current.get("status") != expected.get("status") or (
                        current.get("status") == "observed"
                        and current.get("outcome") != expected.get("outcome")
                    ):
                        raise ValueError("assessment_changed_during_selection")
                    selection = {**selection, "assessment": current}
                    if current.get("status") == "waiting":
                        selection["reason"] = current.get("reason")
                    else:
                        selection["observed_at"] = current["observed_at"]
                    now = _instant(session.clock())
                    if now >= _instant(spec.start_at):
                        return {"status": "waiting", "reason": "selection_window_started"}
                    _validate_policy_selection(spec, selection, policy_event, now)
            elif relevant or selection != {"status": "no_prior_policy"}:
                raise ValueError("selection_prior_policy_unavailable")
            choose_newest = policy_event is None or selection.get("outcome") in {
                "research_threshold_not_reached",
                "insufficient_samples",
            }
            if choose_newest:
                model_events, _, _ = proofs._records(session.ledger, now, *models._EVENTS)
                candidates = []
                for item in model_events.values():
                    if (
                        item["identity"].get("fund_code") != spec.action
                        or item["identity"].get("target") != spec.target
                    ):
                        continue
                    checked_model = models.read_model(session, item["record_id"])
                    if checked_model.get("status") != "locally_recorded":
                        raise ValueError("selection_model_history_unavailable")
                    candidates.append(
                        (
                            _instant(checked_model["sync_observation"]["observed_at"]),
                            item["record_id"],
                        )
                    )
                if not candidates:
                    raise ValueError("selection_model_history_unavailable")
                newest = max(observed for observed, _ in candidates)
                if [model_id for observed, model_id in candidates if observed == newest] != [
                    spec.model_id
                ]:
                    raise ValueError("selection_model_not_latest")
            serialized = spec.model_dump(mode="json")
            identity = {
                "policy_id": _POLICY,
                "fund_code": spec.action,
                "target_date": _instant(spec.start_at).isoformat(),
                "decision": {
                    "observed_at": now.isoformat(),
                    "deadline": _instant(spec.start_at).isoformat(),
                },
                "request": serialized,
                "request_sha256": directories._digest(serialized),
                "selection": selection,
                "selection_sha256": directories._digest(selection),
                "model_event_sha256": model["event"]["event_sha256"],
                "source_hashes": _source(),
            }

            def validate():
                check()
                if _source() != identity["source_hashes"]:
                    raise ValueError("selection_source_changed")
                if models.read_model(session, spec.model_id).get("event") != model["event"]:
                    raise ValueError("selected_model_changed")
                if policy_event is not None:
                    events, _, finals = proofs._records(
                        session.ledger, _instant(session.clock()), *policies._NAMES
                    )
                    if (
                        events.get(policy_event["event_id"]) != policy_event
                        or policy_event["event_id"] not in finals
                    ):
                        raise ValueError("selection_policy_changed")

            saved = proofs._save(
                session, *_NAMES, identity, _instant(spec.start_at), check, validate
            )
            if saved["status"] != "observed":
                return {"status": "unknown", "reason": "selection_write_incomplete"}
            return {
                "status": "locally_recorded",
                "event": saved["event"],
                "request": serialized,
                "selection": selection,
            }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
        return {"status": "unknown", "reason": "selection_write_unavailable", "detail": str(exc)}
