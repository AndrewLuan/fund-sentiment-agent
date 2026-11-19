"""逐条核对广域采集与已冻结舆情输入之间的本地关联。

audit_collection_input 接收已有 LiveSession、采集派发 ID、输入包 ID，以及调用方
显式声明的直接资料 ID。它在周期锁与账本锁内复用 collection_dispatch、
terra_handoff 和 sentiment_input_registry 的读取校验，核对周期、基金、截止、
证据、SearchRun、采集原件和子会话结果的写后观察；每条证据分别报告准时、迟到、
未知或冲突。相同表达的不同证据独立保留，直接资料标记调用方声明。

本入口只读取既有账本和原件，不创建采集、预测或订单；缺失、损坏或无法关联的
材料保留状态。结果说明本机记录能否关联，不认证来源真实性、独立时间、模型身份或
推理实际使用情况。文件锁协调遵守项目锁的运行者；文件系统绕锁并发修改可被读取
前后复核发现。返回前重新核对计划、任务结果、写后观察、相关 SearchRun 和输入包；
记录变化时拒绝交接，但该检查不能视为独立时间证明。
"""

import hashlib
from collections import Counter
from pathlib import Path

from . import collection_dispatch as dispatch
from . import forward_cycle_registry as cycles
from . import sentiment_input_registry as inputs
from . import terra_handoff
from .paper import _instant


def _same_cycle(handoff, context):
    """比较交接冻结的周期与输入包引用的周期字段。"""
    cycle = handoff["cycle"]
    return (
        cycle["base_nav_date"] == context["base_nav_date"]
        and cycle["target_nav_date"] == context["target_nav_date"]
        and _instant(cycle["deadline"]) == _instant(context["deadline"])
        and cycle["snapshot"] == context["snapshot_path"]
        and cycle["snapshot_sha256"] == context["snapshot_sha256"]
        and cycle["frequency_method_id"] == context["method_id"]
        and cycle["fund_rules"] == context["funds"]
    )


def _source_matches(capture, run):
    """核对采集原件与 SearchRun 完整原串。"""
    try:
        raw = Path(capture["source"]["path"]).read_bytes()
        return bool(
            hashlib.sha256(raw).hexdigest() == capture["source"]["sha256"]
            and run.raw_response is not None
            and raw == run.raw_response.encode("utf-8")
            and capture.get("source_binding") == "ledger_raw_response"
        )
    except (OSError, KeyError, TypeError, UnicodeError):
        return False


def _cycle_sources_match(ledger, handoff, cycle_id):
    """读取当前周期或事前保存的历史周期原件；旧历史记录保留未知。"""
    return terra_handoff._sources_match(handoff) or terra_handoff.historical_sources_match(
        ledger, handoff, expected_cycle_id=cycle_id
    )


def _evaluate_evidence(
    *,
    identities,
    records,
    grouped,
    plan,
    latest,
    events,
    result_observations,
    runs,
    plan_observation,
    input_at,
    cutoff,
    dispatch_cutoff,
    cycle_sources_match,
    direct_evidence_ids,
    input_completion_status,
):
    """用同一规则投影证据关联，供冻结前检查及冻结后审计复用。"""
    capture_index = {}
    for worker_id, captures in grouped.items():
        for capture in captures:
            capture_index[capture["search_run_id"]] = (worker_id, capture)
    plan_at = _instant(plan_observation["observed_at"]) if plan_observation else None
    rows = []
    checked_sources = []
    for identity in identities:
        evidence = records[identity]
        run_id = evidence.get("search_run_id")
        row = {
            "evidence_id": identity,
            "search_run_id": run_id,
            "worker_id": None,
            "status": "unknown",
            "reason": None,
            "association": "unknown",
            "budget_status": "unknown",
            "source_authentication": "unknown",
            "evidence_content_authentication": "caller_declared",
        }
        evidence_at = max(_instant(evidence["observed_at"]), _instant(evidence["recorded_at"]))
        if evidence_at > cutoff:
            row.update(status="late", reason="evidence_after_cutoff")
        elif evidence_at > input_at:
            row.update(status="conflict", reason="evidence_after_input_freeze")
        elif run_id not in capture_index:
            if identity in direct_evidence_ids:
                row.update(
                    status="on_time" if evidence_at < input_at else "unknown",
                    reason="direct_source_declared"
                    if evidence_at < input_at
                    else "direct_source_order_unknown",
                    association="caller_declared_direct",
                )
            else:
                row["reason"] = "capture_not_in_dispatch"
        else:
            worker_id, capture = capture_index[run_id]
            row.update(worker_id=worker_id, association="local_dispatch_records")
            slot = next(item for item in plan["workers"] if item["worker_id"] == worker_id)
            worker = latest.get(worker_id)
            registered = Counter(item["kind"] for item in grouped[worker_id])
            conflict = any(
                registered[kind] > slot["budget"][kind]
                or (
                    worker is not None
                    and worker["usage"][kind] is not None
                    and worker["usage"][kind] < registered[kind]
                )
                for kind in dispatch._KINDS
            )
            row["budget_status"] = (
                "conflict"
                if conflict
                else "unknown"
                if worker is None or any(worker["usage"][kind] is None for kind in dispatch._KINDS)
                else "within_declared_budget"
            )
            run = runs.get(run_id)
            checked_sources.append((identity, capture, run))
            observed = [
                _instant(result_observations[item["event_id"]]["observed_at"])
                for item in events.values()
                if item["worker_id"] == worker_id
                and run_id in item["capture_ids"]
                and item["event_id"] in result_observations
            ]
            first_result = min(observed) if observed else None
            row["result_observed_at"] = first_result.isoformat() if first_result else None
            if conflict:
                row.update(status="conflict", reason="worker_budget_conflict")
            elif not cycle_sources_match or run is None or not _source_matches(capture, run):
                row["reason"] = "cycle_or_capture_unavailable"
            elif run.outcome == "failed":
                row.update(status="conflict", reason="search_run_failed")
            elif plan_at is None or first_result is None:
                row["reason"] = "dispatch_persistence_observation_missing"
            elif max(
                _instant(run.recorded_at), _instant(capture["recorded_at"]), first_result
            ) > min(cutoff, dispatch_cutoff):
                row.update(status="late", reason="capture_or_result_after_cutoff")
            elif not (
                plan_at < _instant(run.started_at)
                and _instant(run.completed_at)
                <= _instant(run.recorded_at)
                <= _instant(capture["recorded_at"])
                <= first_result
                < input_at
            ):
                row["reason"] = "dispatch_input_order_unknown"
            else:
                row.update(status="on_time", reason="dispatch_observed_before_input")
        if (
            row["status"] == "on_time"
            and input_completion_status is not None
            and input_completion_status != "within_cutoff"
        ):
            row.update(status="unknown", reason="input_completion_observation_missing")
        rows.append(row)
    return rows, checked_sources, capture_index


def audit_collection_input(session, dispatch_id, bundle_id, *, direct_evidence_ids=()):
    """读取派发与输入包，并返回可逐证据检查的关联及时间状态。"""
    if (
        not isinstance(direct_evidence_ids, (list, tuple))
        or any(not isinstance(item, str) or not item for item in direct_evidence_ids)
        or len(set(direct_evidence_ids)) != len(direct_evidence_ids)
    ):
        raise ValueError("explicit unique direct evidence identities required")
    ledger = session.ledger
    with session.lock, ledger.lock:
        now = _instant(session.clock())
        plan = dispatch._read_plan(ledger, dispatch_id)
        handoff = terra_handoff._read_plan(ledger, plan["handoff_plan_id"])
        frozen = inputs.read_sentiment_inputs(ledger, session.paper, bundle_id)
        bundle = frozen["bundle"]
        input_event = frozen["event"]
        context = bundle["context"]
        cycle = cycles.read_cycle(ledger, context["cycle_id"])
        if (
            not _same_cycle(handoff, cycle["context"])
            or context["fund_code"] not in handoff["fund_codes"]
        ):
            raise ValueError("dispatch and input cycle or fund mismatch")
        identities = context["evidence_ids"]
        if not set(direct_evidence_ids) <= set(identities):
            raise ValueError("direct evidence must belong to input bundle")
        grouped = dispatch._worker_captures(ledger, plan)
        latest, events = dispatch._results(ledger, plan, now)
        _, plan_observations = dispatch._existing_observations(
            ledger, dispatch._PLANS, dispatch._PLAN_OBSERVATIONS, now
        )
        _, result_observations = dispatch._existing_observations(
            ledger, dispatch._RESULTS, dispatch._RESULT_OBSERVATIONS, now
        )
        runs = dispatch._runs(ledger)
        records = {item["evidence_id"]: item for item in bundle["material"]["evidence"]}
        if len(records) != len(identities) or set(records) != set(identities):
            raise ValueError("input evidence identity mismatch")
        cutoff = _instant(context["information_cutoff"])
        input_at = _instant(input_event["recorded_at"])
        rows, checked_sources, capture_index = _evaluate_evidence(
            identities=identities,
            records=records,
            grouped=grouped,
            plan=plan,
            latest=latest,
            events=events,
            result_observations=result_observations,
            runs=runs,
            plan_observation=plan_observations.get(dispatch_id),
            input_at=input_at,
            cutoff=cutoff,
            dispatch_cutoff=_instant(plan["information_cutoff"]),
            cycle_sources_match=_cycle_sources_match(ledger, handoff, context["cycle_id"]),
            direct_evidence_ids=direct_evidence_ids,
            input_completion_status=frozen["completion_persistence_status"],
        )
        cycle_changed = not _cycle_sources_match(ledger, handoff, context["cycle_id"])
        changed_sources = {
            identity
            for identity, capture, run in checked_sources
            if run is None or not _source_matches(capture, run)
        }
        for row in rows:
            if row["association"] == "local_dispatch_records" and (
                cycle_changed or row["evidence_id"] in changed_sources
            ):
                row.update(status="unknown", reason="source_changed_during_audit")
        if dispatch._worker_captures(ledger, plan) != grouped:
            raise ValueError("worker captures changed during input audit")
        if inputs.read_sentiment_inputs(ledger, session.paper, bundle_id) != frozen:
            raise ValueError("input bundle changed during collection audit")
        checked_at = _instant(session.clock())
        if checked_at < now:
            raise ValueError("collection input audit clock moved backwards")
        if (
            dispatch._read_plan(ledger, dispatch_id) != plan
            or terra_handoff._read_plan(ledger, plan["handoff_plan_id"]) != handoff
        ):
            raise ValueError("collection plan changed during input audit")
        checked_latest, checked_events = dispatch._results(ledger, plan, checked_at)
        _, checked_plans = dispatch._existing_observations(
            ledger, dispatch._PLANS, dispatch._PLAN_OBSERVATIONS, checked_at
        )
        _, checked_results = dispatch._existing_observations(
            ledger, dispatch._RESULTS, dispatch._RESULT_OBSERVATIONS, checked_at
        )
        if (
            checked_latest != latest
            or checked_events != events
            or checked_plans.get(dispatch_id) != plan_observations.get(dispatch_id)
            or any(
                checked_results.get(event_id) != result_observations.get(event_id)
                for event_id in events
            )
        ):
            raise ValueError("collection results changed during input audit")
        checked_runs = dispatch._runs(ledger)
        if any(checked_runs.get(run_id) != runs.get(run_id) for run_id in capture_index):
            raise ValueError("collection search run changed during input audit")
        if not _cycle_sources_match(ledger, handoff, context["cycle_id"]):
            for row in rows:
                if row["association"] == "local_dispatch_records":
                    row.update(status="unknown", reason="source_changed_during_audit")
        for identity, capture, run in checked_sources:
            if run is None or not _source_matches(capture, run):
                next(row for row in rows if row["evidence_id"] == identity).update(
                    status="unknown", reason="source_changed_during_audit"
                )
        return {
            "schema": "collection_input_audit_v1",
            "dispatch_id": dispatch_id,
            "bundle_id": bundle_id,
            "fund_code": context["fund_code"],
            "information_cutoff": context["information_cutoff"],
            "dispatch_information_cutoff": plan["information_cutoff"],
            "input_recorded_at": input_event["recorded_at"],
            "input_completion_status": frozen["completion_persistence_status"],
            "source_authentication": "unknown",
            "evidence_content_authentication": "caller_declared",
            "inference_authentication": "caller_declared",
            "independent_time_authentication": "unknown",
            "execution_enforced": False,
            "evidence": rows,
        }
