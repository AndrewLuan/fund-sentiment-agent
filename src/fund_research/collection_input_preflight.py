"""在冻结逐基金舆情输入前核对采集、证据和账户状态。

preflight_collection_input 接收已有 LiveSession、派发与周期身份、基金、方法、
证据和拟定截止；复用 collection_input_audit 的逐证据关系判定，以及输入登记的
_material、_guard 和 _before 校验。逐项保留 on_time、late、unknown 或 conflict，
直接资料须由调用方显式声明；相同表达的不同证据不合并。完整集合另行校验快照、
标注和方法依赖，并按与冻结入口相同的序列化方式计算拟定 bundle 身份。

本入口持周期锁和 Ledger 锁，账户读取使用 SQLite 一致视图；返回前重验相关计划、
结果、写后观察、原件和账户视图。已冻结的同身份输入保持原记录，内容不同的请求
在写入前报告冲突。返回仅代表本机当前观察，后续冻结仍独立核验且受实际截止时间
约束；本模块不追加记录、创建订单或认证来源真实性与独立时间。
"""

import hashlib
import re
from contextlib import closing
from datetime import datetime

from . import collection_dispatch as dispatch
from . import collection_input_audit as audit
from . import forward_cycle_registry as cycles
from . import paired_portfolio_protocol as directories
from . import sentiment_input_registry as inputs
from . import terra_handoff
from .paper import _instant


def _identities(value, name, *, nonempty=False):
    if (
        not isinstance(value, (list, tuple))
        or (nonempty and not value)
        or any(not isinstance(item, str) or not item for item in value)
        or len(value) != len(set(value))
    ):
        raise ValueError(f"invalid {name} identities")
    return list(value)


def _artifacts(items, evidence_ids):
    if not isinstance(items, (list, tuple)):
        raise ValueError("invalid raw artifact list")
    result = []
    for item in items:
        if (
            not isinstance(item, dict)
            or set(item) != {"evidence_id", "kind", "bytes"}
            or item["evidence_id"] not in evidence_ids
            or item["kind"] not in ("raw_http", "tool_response", "source_fragment")
            or not isinstance(item["bytes"], bytes)
            or not item["bytes"]
        ):
            raise ValueError("invalid raw artifact declaration")
        result.append(
            {
                "evidence_id": item["evidence_id"],
                "kind": item["kind"],
                "sha256": hashlib.sha256(item["bytes"]).hexdigest(),
            }
        )
    return result


def preflight_collection_input(
    session,
    *,
    dispatch_id,
    cycle_id,
    fund_code,
    method_id,
    evidence_ids,
    information_cutoff,
    sentiment_snapshot_ids=(),
    direct_evidence_ids=(),
    raw_artifacts=(),
):
    """读取当前状态并预览拟冻结输入；结果不授权或替代后续冻结。"""
    identities = _identities(evidence_ids, "evidence", nonempty=True)
    snapshots = _identities(sentiment_snapshot_ids, "sentiment snapshot")
    direct = _identities(direct_evidence_ids, "direct evidence")
    if not set(direct) <= set(identities):
        raise ValueError("direct evidence must belong to proposed input")
    if (
        not isinstance(information_cutoff, (str, datetime))
        or not isinstance(fund_code, str)
        or re.fullmatch(r"[0-9]{6}", fund_code) is None
        or not isinstance(method_id, str)
        or not method_id
    ):
        raise ValueError("invalid fund, method or information cutoff")
    cutoff = _instant(information_cutoff)
    artifacts = _artifacts(raw_artifacts, identities)
    ledger, paper = session.ledger, session.paper
    with session.lock, ledger.lock, directories._pinned_root(ledger) as check_root:
        now = _instant(session.clock())
        inputs._sync(ledger, check_root)
        registry = inputs._registry(ledger, now)
        events = registry[0]
        cycle = cycles.read_cycle(ledger, cycle_id)
        context = cycle["context"]
        guard = inputs._guard(paper, cycle)
        lower = cycles.cycle_proof_lower_bound(cycle)
        if (
            fund_code not in session.funds
            or fund_code not in context["funds"]
            or method_id == context["method_id"]
            or cutoff > _instant(context["deadline"])
            or _instant(cycle["proof"]["completed_at"]) > min(now, cutoff)
            or (lower is not None and lower > min(now, cutoff))
        ):
            raise ValueError("fund, method or cutoff outside cycle")
        plan = dispatch._read_plan(ledger, dispatch_id)
        handoff = terra_handoff._read_plan(ledger, plan["handoff_plan_id"])
        if not audit._same_cycle(handoff, context) or fund_code not in handoff["fund_codes"]:
            raise ValueError("dispatch and proposed input cycle or fund mismatch")
        grouped = dispatch._worker_captures(ledger, plan)
        latest, results = dispatch._results(ledger, plan, now)
        _, plan_observations = dispatch._existing_observations(
            ledger, dispatch._PLANS, dispatch._PLAN_OBSERVATIONS, now
        )
        _, result_observations = dispatch._existing_observations(
            ledger, dispatch._RESULTS, dispatch._RESULT_OBSERVATIONS, now
        )
        runs = dispatch._runs(ledger)
        all_evidence = inputs._records(ledger, "evidence", "evidence_id")
        records, errors = {}, {}
        for identity in identities:
            try:
                single = inputs._material(
                    ledger, cycle, fund_code, method_id, [identity], [], cutoff, now
                )
                records[identity] = single["evidence"][0]
            except (ValueError, KeyError, TypeError, OSError) as exc:
                errors[identity] = str(exc) or type(exc).__name__
        material = None
        material_error = None
        if not errors:
            try:
                material = inputs._material(
                    ledger, cycle, fund_code, method_id, identities, snapshots, cutoff, now
                )
            except (ValueError, KeyError, TypeError, OSError) as exc:
                material_error = str(exc) or type(exc).__name__
        else:
            material_error = "individual evidence validation failed"
        valid_ids = [identity for identity in identities if identity in records]
        projected, sources, capture_index = audit._evaluate_evidence(
            identities=valid_ids,
            records=records,
            grouped=grouped,
            plan=plan,
            latest=latest,
            events=results,
            result_observations=result_observations,
            runs=runs,
            plan_observation=plan_observations.get(dispatch_id),
            input_at=now,
            cutoff=cutoff,
            dispatch_cutoff=_instant(plan["information_cutoff"]),
            cycle_sources_match=audit._cycle_sources_match(ledger, handoff, cycle_id),
            direct_evidence_ids=direct,
            input_completion_status=None,
        )
        by_id = {row["evidence_id"]: row for row in projected}
        for identity, error in errors.items():
            after_cutoff = False
            source = all_evidence.get(identity)
            if error == "evidence after information cutoff" and source is not None:
                try:
                    after_cutoff = (
                        max(_instant(source["observed_at"]), _instant(source["recorded_at"]))
                        > cutoff
                    )
                except (KeyError, TypeError, ValueError):
                    pass
            by_id[identity] = {
                "evidence_id": identity,
                "search_run_id": None,
                "worker_id": None,
                "status": "late" if after_cutoff else "unknown",
                "reason": f"material_invalid: {error}",
                "association": "unknown",
                "budget_status": "unknown",
                "source_authentication": "unknown",
                "evidence_content_authentication": "caller_declared",
            }
        rows = [by_id[identity] for identity in identities]
        bundle_id = None
        if material is not None:
            bundle = {
                "schema": "sentiment_input_bundle_v1",
                "context": {
                    "cycle_id": cycle_id,
                    "fund_code": fund_code,
                    "method_id": method_id,
                    "target_nav_date": context["target_nav_date"],
                    "information_cutoff": cutoff.isoformat(),
                    "evidence_ids": identities,
                    "sentiment_snapshot_ids": snapshots,
                },
                "material": material,
                "raw_artifacts": artifacts,
                "source_authentication": "unknown",
                "inference_authentication": "caller_declared",
            }
            bundle_id = hashlib.sha256(inputs._json(bundle)).hexdigest()
        same = [
            event
            for event in events.values()
            if (event["cycle_id"], event["fund_code"], event["method_id"])
            == (cycle_id, fund_code, method_id)
        ]
        existing = same[0] if same else None
        existing_status = "absent"
        existing_error = None
        saved_input = None
        if existing:
            if bundle_id is None:
                existing_status = "present_identity_unresolved"
            elif existing["bundle_id"] != bundle_id:
                existing_status = "conflict"
            elif existing["event_id"] in registry[3] and existing["event_id"] in registry[4]:
                try:
                    saved_input = inputs.read_sentiment_inputs(ledger, paper, bundle_id)
                    if saved_input["completion_persistence_status"] != "within_cutoff":
                        raise ValueError("input completion persistence unknown")
                    existing_status = "complete"
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    existing_status = "unusable"
                    existing_error = str(exc) or type(exc).__name__
                    saved_input = None
            elif existing["event_id"] in registry[3]:
                existing_status = "completion_observation_missing"
            else:
                existing_status = "incomplete"
        with closing(paper._connect()) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            try:
                if (
                    db.execute("SELECT state FROM accounts WHERE id = ?", ("sentiment",)).fetchone()
                    is None
                ):
                    raise ValueError("sentiment account unavailable")
                if not existing or existing_status == "incomplete":
                    inputs._before(
                        ledger,
                        paper,
                        db,
                        fund_code,
                        context["target_nav_date"],
                        context["method_id"],
                    )
                if inputs._guard(paper, cycle) != guard:
                    raise ValueError("cycle account changed during preflight")
                checked_at = _instant(session.clock())
                if checked_at < now:
                    raise ValueError("preflight clock moved backwards")
                if (
                    dispatch._read_plan(ledger, dispatch_id) != plan
                    or terra_handoff._read_plan(ledger, plan["handoff_plan_id"]) != handoff
                ):
                    raise ValueError("collection plan changed during preflight")
                checked_latest, checked_results = dispatch._results(ledger, plan, checked_at)
                _, checked_plan_observations = dispatch._existing_observations(
                    ledger, dispatch._PLANS, dispatch._PLAN_OBSERVATIONS, checked_at
                )
                _, checked_result_observations = dispatch._existing_observations(
                    ledger, dispatch._RESULTS, dispatch._RESULT_OBSERVATIONS, checked_at
                )
                checked_runs = dispatch._runs(ledger)
                if (
                    dispatch._worker_captures(ledger, plan) != grouped
                    or checked_latest != latest
                    or checked_results != results
                    or checked_plan_observations.get(dispatch_id)
                    != plan_observations.get(dispatch_id)
                    or any(
                        checked_result_observations.get(key) != result_observations.get(key)
                        for key in results
                    )
                    or any(checked_runs.get(key) != runs.get(key) for key in capture_index)
                    or inputs._registry(ledger, checked_at) != registry
                ):
                    raise ValueError("collection or input records changed during preflight")
                if (
                    material is not None
                    and inputs._material(
                        ledger,
                        cycle,
                        fund_code,
                        method_id,
                        identities,
                        snapshots,
                        cutoff,
                        checked_at,
                    )
                    != material
                ):
                    raise ValueError("input material changed during preflight")
                if (
                    saved_input is not None
                    and inputs.read_sentiment_inputs(ledger, paper, bundle_id) != saved_input
                ):
                    raise ValueError("existing input changed during preflight")
                if not audit._cycle_sources_match(ledger, handoff, cycle_id):
                    for row in rows:
                        if row["association"] == "local_dispatch_records":
                            row.update(status="unknown", reason="source_changed_during_preflight")
                for identity, capture, run in sources:
                    if run is None or not audit._source_matches(capture, run):
                        by_id[identity].update(
                            status="unknown", reason="source_changed_during_preflight"
                        )
                finished_at = _instant(session.clock())
                if finished_at < checked_at:
                    raise ValueError("preflight clock moved backwards")
                checked_at = finished_at
            finally:
                db.rollback()
            if db.execute("PRAGMA data_version").fetchone()[0] != version:
                raise ValueError("account changed during preflight")
        check_root()
        if existing_status == "conflict":
            status = "existing_input_conflict"
        elif existing_status == "complete":
            status = "existing_input_reuse"
        elif existing_status in {"completion_observation_missing", "unusable"}:
            status = "existing_input_unusable"
        elif checked_at > cutoff:
            status = "expired"
        elif material_error:
            status = "material_invalid"
        elif any(row["status"] != "on_time" for row in rows):
            status = "review_needed"
        else:
            status = "ready"
        return {
            "schema": "collection_input_preflight_v1",
            "status": status,
            "observed_at": checked_at.isoformat(),
            "dispatch_id": dispatch_id,
            "cycle_id": cycle_id,
            "fund_code": fund_code,
            "method_id": method_id,
            "information_cutoff": cutoff.isoformat(),
            "proposed_bundle_id": bundle_id,
            "existing_bundle_id": existing["bundle_id"] if existing else None,
            "existing_input_status": existing_status,
            "existing_input_error": existing_error,
            "material_error": material_error,
            "evidence": rows,
            "on_time_evidence_ids": [
                row["evidence_id"] for row in rows if row["status"] == "on_time"
            ],
            "source_authentication": "unknown",
            "evidence_content_authentication": "caller_declared",
            "inference_authentication": "caller_declared",
            "independent_time_authentication": "unknown",
            "execution_enforced": False,
        }
