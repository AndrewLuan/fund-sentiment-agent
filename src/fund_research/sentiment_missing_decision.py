# 功能概述：固定一只基金在本轮采集范围内缺少可用舆情时的回退决策。
# 主要职责：freeze_missing_decision 在采集截止后核验事前政策、周期、基线、派发、
# 已登记证据及账户状态；read_missing_decision 读取原始证明和写后观察。
# 代码库关系：复用 sentiment_missing_policy、collection_dispatch、周期登记及
# 通用证明登记器；策略动作引用现有频率预测，不创建舆情预测或 Evidence。
# 输入输出与副作用：写缺证决策事件及 v4 内容寻址源码归档；采集内容是否相关由调用方声明，未完成任务、
# 原件和各时点单独保存。账户执行、正常分支互斥与监督审计由后续入口接入。

import hashlib
import json
import types
from contextlib import closing
from copy import deepcopy
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from . import collection_dispatch as dispatch
from . import collection_input_audit as collection_audit
from . import forward_cycle_registry as cycles
from . import live, terra_handoff
from . import local_event_proofs as proofs
from . import paired_action_rules as actions
from . import paired_portfolio_protocol as directories
from . import sentiment_input_registry as inputs
from . import sentiment_missing_policy as policies
from .models import Evidence
from .paper import _instant

_EVENTS = "sentiment_missing_decision_events"
_OBSERVATIONS = "sentiment_missing_decision_observations"
_FINALS = "sentiment_missing_decision_final_observations"
_SCHEMA = "sentiment_missing_decision_v1"
_SOURCE_CONTRACT = "sentiment_missing_proof_v4"
_REASONS = {"unrelated_fund", "outside_horizon", "unreadable", "unknown_time", "other"}


_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _decision_source():
    """核验已加载的关键函数及其实际磁盘源码。"""
    modules = (
        (dispatch, ("_read_plan", "_worker_captures", "summarize_dispatch")),
        (collection_audit, ("_same_cycle", "_cycle_sources_match")),
        (terra_handoff, ("_read_plan",)),
        (inputs, ("_before", "_registry")),
        (actions, ("nav_intent",)),
    )
    hashes = {}
    for module, names in modules:
        path = Path(module.__file__)
        raw = path.read_bytes()
        compiled = compile(raw, str(path), "exec")
        for name in names:
            found = [
                item
                for item in compiled.co_consts
                if isinstance(item, types.CodeType) and item.co_name == name
            ]
            if len(found) != 1 or getattr(module, name).__code__ != found[0]:
                raise ValueError("missing-decision loaded dependency differs from source")
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
    path = Path(live.__file__)
    raw = path.read_bytes()
    compiled = compile(raw, str(path), "exec")
    classes = [
        x
        for x in compiled.co_consts
        if isinstance(x, types.CodeType) and x.co_name == "LiveSession"
    ]
    if len(classes) != 1:
        raise ValueError("missing-decision live source unavailable")
    for name in ("_cycle_history", "_baseline_predictions"):
        found = [
            x for x in classes[0].co_consts if isinstance(x, types.CodeType) and x.co_name == name
        ]
        if len(found) != 1 or getattr(live.LiveSession, name).__code__ != found[0]:
            raise ValueError("missing-decision loaded live code differs from source")
    hashes[path.name] = hashlib.sha256(raw).hexdigest()
    own = Path(__file__).read_bytes()
    if hashlib.sha256(own).hexdigest() != _LOADED_SOURCE:
        raise ValueError("missing-decision source changed after import")
    compiled = compile(own, __file__, "exec")
    for name in (
        "_decision_source",
        "_v4_sources",
        "_cycle_baseline",
        "_reviewed_material",
        "_collection_snapshot",
        "_collection",
        "_verify_collection",
        "_capture_declarations",
        "_verify_capture_declarations",
        "assert_no_competing_decision",
        "_no_normal_claim",
        "freeze_missing_decision",
        "read_missing_decision",
    ):
        found = [
            x for x in compiled.co_consts if isinstance(x, types.CodeType) and x.co_name == name
        ]
        if len(found) != 1 or globals()[name].__code__ != found[0]:
            raise ValueError("missing-decision loaded code differs from source")
    hashes[Path(__file__).name] = _LOADED_SOURCE
    return hashes


def _v4_sources(session, source, dependencies, *, existing=None):
    """事前归档或只读重验 v4 源码；既有证明缺失时不重建。"""
    from . import sentiment_missing_history as history

    history_raw = Path(history.__file__).read_bytes()
    history_code = compile(history_raw, history.__file__, "exec")
    for name in ("_compatible_runtime", "_v4_source_contract"):
        expected = [
            item
            for item in history_code.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        actual = getattr(history, name, None)
        if (
            len(expected) != 1
            or getattr(actual, "__code__", None) != expected[0]
            or getattr(actual, "__globals__", None) is not vars(history)
        ):
            raise ValueError("missing source contract guard binding unavailable")
    history._compatible_runtime()
    source_contract = history._v4_source_contract()

    root = session.ledger.root / "missing-source-artifacts-v4"
    if root.is_symlink():
        raise ValueError("missing source archive cannot be a symlink")
    if existing is None:
        root.mkdir(mode=0o700, exist_ok=True)
        saved = source_contract.archive_sources(Path(__file__).parent, root)
        if saved.get("static_source_scope") != "matched":
            raise ValueError("missing source archive unavailable")
        manifest = saved["manifest"]
    else:
        manifest = existing.get("source_manifest")
        if not root.is_dir():
            raise ValueError("missing source archive unavailable")
    checked = source_contract.verify_sources(root, manifest)
    runtime = source_contract.verify_loaded_bindings(session)
    if (
        checked.get("static_source_scope") != "matched"
        or runtime.get("runtime_binding_scope") != "matched_for_listed_functions_and_globals"
        or any(manifest["files"].get(name) != digest for name, digest in source.items())
        or any(
            manifest["files"].get(name) != digest
            for name, digest in dependencies["direct_source_sha256"].items()
        )
    ):
        raise ValueError("missing source archive or runtime binding unavailable")
    return manifest


def _cycle_baseline(session, cycle_id, fund_code, *, historical_dispatch_id=None):
    cycle = cycles.read_cycle(session.ledger, cycle_id)
    path = session.root / "cycle-latest.json"
    raw = path.read_bytes()
    manifest = json.loads(raw)
    archived = manifest.get("registry", {}).get("cycle_id") != cycle_id
    if archived:
        if historical_dispatch_id is None:
            raise ValueError("current cycle identity mismatch")
        plan = dispatch._read_plan(session.ledger, historical_dispatch_id)
        handoff = terra_handoff._read_plan(session.ledger, plan["handoff_plan_id"])
        if not terra_handoff.historical_sources_match(
            session.ledger, handoff, expected_cycle_id=cycle_id
        ):
            raise ValueError("historical cycle archive unavailable")
        manifest = terra_handoff._stored_cycle(handoff)
    snapshot, _ = session._cycle_history(manifest)
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    baselines = session._baseline_predictions(manifest, digest)
    matches = [item for item in baselines if item.fund_code == fund_code]
    if len(matches) != 1 or manifest["snapshot_sha256"] != digest:
        raise ValueError("unique frequency baseline unavailable")
    if path.read_bytes() != raw:
        raise ValueError("cycle manifest changed")
    if archived and terra_handoff._stored_cycle(handoff) != manifest:
        raise ValueError("historical cycle archive changed")
    return cycle, manifest, matches[0]


def _reviewed_material(session, plan, fund_code, cutoff, rejected, direct_ids):
    if not isinstance(rejected, dict) or any(
        not isinstance(key, str)
        or not key
        or not isinstance(value, dict)
        or set(value) != {"reason", "detail"}
        or value["reason"] not in _REASONS
        or not isinstance(value["detail"], str)
        or not value["detail"].strip()
        for key, value in rejected.items()
    ):
        raise ValueError("invalid evidence rejection declarations")
    if (
        not isinstance(direct_ids, (list, tuple))
        or any(not isinstance(x, str) or not x for x in direct_ids)
        or len(set(direct_ids)) != len(direct_ids)
    ):
        raise ValueError("invalid direct evidence identities")
    grouped = dispatch._worker_captures(session.ledger, plan)
    capture_rows = [
        row for rows in grouped.values() for row in rows if _instant(row["recorded_at"]) <= cutoff
    ]
    captures = {row["search_run_id"] for row in capture_rows}
    selected = {}
    for raw in session.ledger._read("evidence"):
        item = Evidence.model_validate(raw)
        if (
            (not item.related_funds or fund_code in item.related_funds)
            and max(_instant(item.observed_at), _instant(item.recorded_at)) <= cutoff
            and (str(item.search_run_id) in captures or item.evidence_id in direct_ids)
        ):
            if item.evidence_id in selected:
                raise ValueError("duplicate evidence identity")
            selected[item.evidence_id] = item.model_dump(mode="json")
    if set(direct_ids) - set(selected):
        raise ValueError("declared direct evidence unavailable")
    if set(selected) != set(rejected):
        raise ValueError("unreviewed eligible evidence exists or rejection identity unavailable")
    capture_review = []
    runs = dispatch._runs(session.ledger)
    for row in sorted(capture_rows, key=lambda item: item["search_run_id"]):
        run_id = row["search_run_id"]
        run = runs.get(run_id)
        if run is None:
            raise ValueError("recorded collection call unavailable")
        evidence_ids = sorted(
            key for key, value in selected.items() if str(value["search_run_id"]) == run_id
        )
        capture_review.append(
            {
                "search_run_id": run_id,
                "source_sha256": row["source"]["sha256"],
                "reported_result_count": len(run.results),
                "registered_applicable_evidence_ids": evidence_ids,
                "registered_evidence_review": "reviewed" if evidence_ids else "none",
                "review_status": "unknown",
                "reason": "capture_semantic_review_not_recorded",
            }
        )
    return {
        "scope": "recorded_dispatch_and_declared_direct_evidence",
        "assessment": "caller_declared_no_registered_usable_evidence",
        "evidence": [
            {"record": selected[key], "rejection": rejected[key]} for key in sorted(selected)
        ],
        "direct_evidence_ids": sorted(direct_ids),
        "capture_review": capture_review,
        "semantic_authentication": "caller_declared",
        "source_authentication": "unknown",
    }


def _collection_snapshot(session, plan, cutoff):
    """固定截止前的采集原件、调用和 worker 记录，保留重复。"""
    grouped = dispatch._worker_captures(session.ledger, plan)
    runs = dispatch._runs(session.ledger)
    _, events = dispatch._results(session.ledger, plan, _instant(session.clock()))
    _, plan_observations = dispatch._existing_observations(
        session.ledger, dispatch._PLANS, dispatch._PLAN_OBSERVATIONS, _instant(session.clock())
    )
    _, result_observations = dispatch._existing_observations(
        session.ledger, dispatch._RESULTS, dispatch._RESULT_OBSERVATIONS, _instant(session.clock())
    )
    captures = {
        worker: [row for row in rows if _instant(row["recorded_at"]) <= cutoff]
        for worker, rows in grouped.items()
    }
    run_hashes = {}
    for rows in captures.values():
        for row in rows:
            run = runs.get(row["search_run_id"])
            if run is None:
                raise ValueError("recorded collection call unavailable")
            raw = Path(row["source"]["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["source"]["sha256"]:
                raise ValueError("recorded collection source changed")
            if run.raw_response is not None and raw != run.raw_response.encode("utf-8"):
                raise ValueError("recorded collection source differs from call")
            run_hashes[row["search_run_id"]] = directories._digest(run.model_dump(mode="json"))
    selected = {
        key: item for key, item in events.items() if _instant(item["recorded_at"]) <= cutoff
    }
    observed = {
        key: item
        for key, item in result_observations.items()
        if key in selected and _instant(item["observed_at"]) <= cutoff
    }
    plan_observation = plan_observations.get(plan["dispatch_id"])
    if plan_observation and _instant(plan_observation["observed_at"]) > cutoff:
        plan_observation = None
    return {
        "plan_record_sha256": plan["plan_record_sha256"],
        "plan_observation": plan_observation,
        "captures": captures,
        "run_sha256": run_hashes,
        "worker_results": selected,
        "worker_observations": observed,
    }


def _collection(
    session, cycle, cycle_id, fund_code, dispatch_id, rejected, direct_ids, *, historical=False
):
    plan = dispatch._read_plan(session.ledger, dispatch_id)
    handoff = terra_handoff._read_plan(session.ledger, plan["handoff_plan_id"])
    if (
        not collection_audit._same_cycle(handoff, cycle["context"])
        or fund_code not in handoff["fund_codes"]
    ):
        raise ValueError("dispatch and cycle mismatch")
    if not collection_audit._cycle_sources_match(session.ledger, handoff, cycle_id):
        raise ValueError("dispatch cycle source unavailable")
    cutoff = _instant(plan["information_cutoff"])
    deadline = _instant(cycle["context"]["deadline"])
    if cutoff >= deadline:
        raise ValueError("missing-evidence cutoff leaves no decision window")
    now = _instant(session.clock())
    if now < cutoff:
        raise ValueError("missing-evidence information cutoff not reached")
    if now >= deadline and not historical:
        raise ValueError("missing-evidence decision deadline passed")
    summary = dispatch.summarize_dispatch(session.ledger, dispatch_id)
    material = _reviewed_material(session, plan, fund_code, cutoff, rejected, direct_ids)
    # 汇合时刻由实际每次读取取得，排除本次报告观察时刻后比较采集快照。
    stable_summary = {
        key: value
        for key, value in summary.items()
        if key
        not in {
            "summary_started_at",
            "observed_at",
            "information_cutoff_status",
            "join_assembly_timeliness",
            "information_cutoff_assembly_timeliness",
        }
    }
    for worker in stable_summary["workers"]:
        for capture in worker["captures"]:
            if capture["prediction_input_status"] == "summary_after_cutoff":
                capture["prediction_input_status"] = "available_caller_declared"
    return {
        "dispatch_id": dispatch_id,
        "handoff_plan_id": plan["handoff_plan_id"],
        "information_cutoff": cutoff.isoformat(),
        "collection_summary": stable_summary,
        "proof_snapshot": _collection_snapshot(session, plan, cutoff),
        "material_review": material,
        "evidence_status": "missing_for_current_round",
        "source_scope": "not_global",
    }


def _verify_collection(session, cycle, identity):
    saved = identity["collection"]
    plan = dispatch._read_plan(session.ledger, identity["dispatch_id"])
    handoff = terra_handoff._read_plan(session.ledger, plan["handoff_plan_id"])
    if (
        not collection_audit._same_cycle(handoff, cycle["context"])
        or not collection_audit._cycle_sources_match(session.ledger, handoff, identity["cycle_id"])
        or plan["handoff_plan_id"] != saved["handoff_plan_id"]
        or _instant(plan["information_cutoff"]) != _instant(saved["information_cutoff"])
    ):
        raise ValueError("missing-evidence collection binding changed")
    cutoff = _instant(saved["information_cutoff"])
    if _collection_snapshot(session, plan, cutoff) != saved["proof_snapshot"]:
        raise ValueError("missing-evidence collection snapshot changed")
    material = _reviewed_material(
        session,
        plan,
        identity["fund_code"],
        cutoff,
        identity["rejected_evidence"],
        identity["direct_evidence_ids"],
    )
    if material != saved["material_review"]:
        raise ValueError("missing-evidence material review changed")


def _capture_declarations(collection, declarations):
    """按冻结原件补齐调用方声明；未声明原件的审阅状态保持未知。"""
    if not isinstance(declarations, dict):
        raise ValueError("invalid capture review declarations")
    captures = collection["material_review"]["capture_review"]
    rows = {item["search_run_id"]: item for item in captures}
    if len(rows) != len(captures) or set(declarations) - set(rows):
        raise ValueError("capture review identity unavailable or duplicated")
    result = []
    for key in sorted(rows):
        item = declarations.get(key)
        if item is None and key in declarations:
            raise ValueError("invalid capture review declaration")
        if item is not None and (
            not isinstance(item, dict)
            or set(item) != {"status", "detail"}
            or not isinstance(item["status"], str)
            or item["status"] not in {"reviewed", "unreadable"}
            or not isinstance(item["detail"], str)
            or not item["detail"].strip()
        ):
            raise ValueError("invalid capture review declaration")
        result.append(
            {
                "search_run_id": key,
                "source_sha256": rows[key]["source_sha256"],
                "status": item["status"] if item else "unknown",
                "detail": item["detail"] if item else None,
                "authentication": "caller_declared" if item else "unknown",
            }
        )
    return result


def _verify_capture_declarations(identity):
    rows = identity["capture_declarations"]
    if not isinstance(rows, list) or any(not isinstance(item, dict) for item in rows):
        raise ValueError("invalid frozen capture reviews")
    try:
        declared = {
            item["search_run_id"]: {"status": item["status"], "detail": item["detail"]}
            for item in rows
            if item["status"] != "unknown"
        }
        if len({item["search_run_id"] for item in rows}) != len(rows):
            raise ValueError("duplicate frozen capture review")
        if _capture_declarations(identity["collection"], declared) != rows:
            raise ValueError("frozen capture review changed")
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid frozen capture reviews") from exc


def assert_no_competing_decision(ledger, fund_code, target_date, *, allowed_id=None):
    """已有缺证事件即占用基金目标日，未完成事件也保留阻断。"""
    for event in ledger._read(_EVENTS):
        if (
            not isinstance(event, dict)
            or event.get("event_sha256")
            != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
            or not isinstance(event.get("identity"), dict)
            or event.get("record_id") != directories._digest(event["identity"])
        ):
            raise ValueError("missing-evidence decision record invalid")
        identity = event["identity"]
        if (
            identity.get("fund_code") == fund_code
            and identity.get("target_date") == target_date
            and event["record_id"] != allowed_id
        ):
            raise ValueError("missing-evidence decision already exists")


def _no_normal_claim(session, db, cycle, fund_code, now, *, allowed_id=None):
    context = cycle["context"]
    inputs._before(
        session.ledger,
        session.paper,
        db,
        fund_code,
        context["target_nav_date"],
        context["method_id"],
        allow_missing_decision_id=allowed_id,
    )
    registry = inputs._registry(session.ledger, now)
    if any(
        event["cycle_id"] == cycle["cycle_id"] and event["fund_code"] == fund_code
        for event in registry[0].values()
    ):
        raise ValueError("sentiment input already registered for fund")


def freeze_missing_decision(
    session,
    *,
    policy_id,
    cycle_id,
    fund_code,
    dispatch_id,
    rejected_evidence=None,
    direct_evidence_ids=(),
    capture_reviews=None,
):
    """固定本轮缺证声明及原基线动作；调用方只声明经检查材料的取舍。"""
    rejected = rejected_evidence if rejected_evidence is not None else {}
    direct = list(direct_evidence_ids)
    capture_claims = deepcopy(capture_reviews) if capture_reviews is not None else {}
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        policy_proof = policies.read_missing_policy(session, policy_id)
        if policy_proof.get("status") != "registered":
            return {
                "status": "unknown",
                "reason": "missing_policy_unavailable",
                "execution_authorized": False,
            }
        policy_event = policy_proof["event"]
        spec, dependencies = (
            policy_event["identity"]["spec"],
            policy_event["identity"]["dependencies"],
        )
        now = _instant(session.clock())
        cycle, manifest, baseline = _cycle_baseline(session, cycle_id, fund_code)
        context = cycle["context"]
        cycle_day = (
            _instant(cycle["event"]["recorded_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date()
        )
        scheduled_start = datetime.combine(
            cycle_day,
            time.fromisoformat(session.settings.forecast_time),
            ZoneInfo("Asia/Shanghai"),
        )
        if (
            fund_code not in context["funds"]
            or context["funds"] != dependencies["funds"]
            or context["thresholds"] != dependencies["thresholds"]
            or context["method_id"] != dependencies["baseline_method_id"]
            or not _instant(spec["start_at"])
            <= _instant(cycle["event"]["recorded_at"])
            < _instant(spec["end_at"])
            or not _instant(policy_proof["final"]["observed_at"])
            < _instant(cycle["event"]["recorded_at"])
            or not _instant(policy_proof["final_sync_observation"]["observed_at"])
            < _instant(scheduled_start)
            or not _instant(spec["start_at"])
            <= _instant(scheduled_start)
            < _instant(spec["end_at"])
        ):
            raise ValueError("missing policy and cycle do not match")
        events, _, _ = proofs._records(session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)
        existing = [
            event
            for event in events.values()
            if event["identity"]["cycle_id"] == cycle_id
            and event["identity"]["fund_code"] == fund_code
        ]
        if len(existing) > 1:
            raise ValueError("multiple missing-evidence decisions")
        source = _decision_source()
        if existing:
            identity = existing[0]["identity"]
            if (
                identity["policy_id"] != policy_id
                or identity["dispatch_id"] != dispatch_id
                or identity["rejected_evidence"] != rejected
                or identity["direct_evidence_ids"] != sorted(direct)
                or identity["decision_source_sha256"] != source
                or identity.get("proof_contract") != _SOURCE_CONTRACT
                or identity.get("capture_declarations")
                != _capture_declarations(identity["collection"], capture_claims)
            ):
                raise ValueError("existing missing-evidence decision conflicts")
            _v4_sources(session, source, dependencies, existing=identity)
        else:
            collection = _collection(
                session, cycle, cycle_id, fund_code, dispatch_id, rejected, direct
            )
            source_manifest = _v4_sources(session, source, dependencies)
            action = (
                actions.nav_intent(baseline.p_up, **context["thresholds"])
                if spec["action"] == "baseline"
                else "hold"
            )
            identity = {
                "schema": _SCHEMA,
                "proof_contract": _SOURCE_CONTRACT,
                "source_manifest": source_manifest,
                "policy_id": policy_id,
                "fund_code": fund_code,
                "target_date": context["target_nav_date"],
                "cycle_id": cycle_id,
                "dispatch_id": dispatch_id,
                "policy_event_sha256": policy_event["event_sha256"],
                "policy_final_sha256": policy_proof["final"]["final_sha256"],
                "policy_final_sync_sha256": policy_proof["final_sync_observation"][
                    "sync_observation_sha256"
                ],
                "scheduled_start": scheduled_start.isoformat(),
                "baseline_prediction": baseline.model_dump(mode="json"),
                "action": action,
                "mode": spec["action"],
                "collection": collection,
                "capture_declarations": _capture_declarations(collection, capture_claims),
                "label_scope": "frequency_baseline_fallback",
                "sentiment_success_eligible": False,
                "rejected_evidence": rejected,
                "direct_evidence_ids": sorted(direct),
                "decision_source_sha256": source,
                "decision": {
                    "observed_at": _instant(session.clock()).isoformat(),
                    "deadline": context["deadline"],
                },
            }
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                if policies._current(session, db) != dependencies:
                    raise ValueError("missing policy account or source changed")
                cycles._verify_v2_accounts(
                    session.ledger,
                    session.paper,
                    db,
                    cycles._cycle_context(context),
                    cycle["event"]["guard"],
                )
                own_id = directories._digest(identity)
                _no_normal_claim(
                    session, db, cycle, fund_code, _instant(session.clock()), allowed_id=own_id
                )

                def validate():
                    if policies._current(session, db) != dependencies:
                        raise ValueError("missing policy account or source changed")
                    _no_normal_claim(
                        session, db, cycle, fund_code, _instant(session.clock()), allowed_id=own_id
                    )
                    if (
                        not existing
                        and _collection(
                            session, cycle, cycle_id, fund_code, dispatch_id, rejected, direct
                        )
                        != identity["collection"]
                    ):
                        raise ValueError("collection evidence changed during decision")
                    checked_cycle, checked_manifest, checked_baseline = _cycle_baseline(
                        session, cycle_id, fund_code
                    )
                    if (
                        checked_cycle != cycle
                        or checked_manifest != manifest
                        or checked_baseline != baseline
                    ):
                        raise ValueError("cycle changed during missing decision")
                    if _decision_source() != source:
                        raise ValueError("missing-decision source changed")
                    if (
                        _v4_sources(session, source, dependencies, existing=identity)
                        != identity["source_manifest"]
                    ):
                        raise ValueError("missing-evidence archived source changed")
                    check()

                result = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    context["deadline"],
                    check,
                    validate,
                )
                result.update(
                    evidence_status="missing_for_current_round",
                    evidence_authentication="caller_declared",
                    execution_authorized=False,
                    independent_time_authentication="unknown",
                )
                return result
            finally:
                db.rollback()


def read_missing_decision(session, decision_id):
    """读取并核验原始缺证事件；账户执行前须重新检查依赖。"""
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        events, observations, finals = proofs._records(
            session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS
        )
        found = [event for event in events.values() if event["record_id"] == decision_id]
        if len(found) != 1:
            raise ValueError("missing-evidence decision unavailable")
        event = found[0]
        if event["event_id"] not in observations or event["event_id"] not in finals:
            return {
                "status": "unknown",
                "reason": "missing_decision_completion_unavailable",
                "execution_authorized": False,
            }
        identity = event["identity"]
        policy = policies.read_missing_policy(session, identity["policy_id"])
        if (
            policy.get("status") != "registered"
            or policy["event"]["event_sha256"] != identity["policy_event_sha256"]
            or policy["final"]["final_sha256"] != identity["policy_final_sha256"]
            or policy["final_sync_observation"]["sync_observation_sha256"]
            != identity["policy_final_sync_sha256"]
            or _decision_source() != identity["decision_source_sha256"]
        ):
            raise ValueError("missing-evidence policy changed")
        cycle, _, baseline = _cycle_baseline(
            session,
            identity["cycle_id"],
            identity["fund_code"],
            historical_dispatch_id=identity["dispatch_id"],
        )
        if baseline.model_dump(mode="json") != identity["baseline_prediction"]:
            raise ValueError("missing-evidence baseline changed")
        spec = policy["event"]["identity"]["spec"]
        expected_action = (
            actions.nav_intent(baseline.p_up, **cycle["context"]["thresholds"])
            if spec["action"] == "baseline"
            else "hold"
        )
        if (
            identity["mode"] != spec["action"]
            or identity["action"] != expected_action
            or identity["label_scope"] != "frequency_baseline_fallback"
            or identity["sentiment_success_eligible"] is not False
            or identity["target_date"] != cycle["context"]["target_nav_date"]
            or _instant(identity["decision"]["deadline"]) != _instant(cycle["context"]["deadline"])
        ):
            raise ValueError("missing-evidence action or label changed")
        _verify_collection(session, cycle, identity)
        if identity.get("proof_contract") in {"sentiment_missing_proof_v3", _SOURCE_CONTRACT}:
            _verify_capture_declarations(identity)
        if identity.get("proof_contract") == _SOURCE_CONTRACT:
            _v4_sources(
                session,
                _decision_source(),
                policy["event"]["identity"]["dependencies"],
                existing=identity,
            )
        if _instant(session.clock()) < now:
            raise ValueError("missing-evidence clock moved backwards")
        sync_rows = [
            item
            for item in session.ledger._read(_FINALS + "_sync_observations")
            if item["event_id"] == event["event_id"]
        ]
        if len(sync_rows) != 1:
            raise ValueError("missing-evidence final observation unavailable")
        return {
            "status": "recorded",
            "event": event,
            "observation": observations[event["event_id"]],
            "final": finals[event["event_id"]],
            "final_sync_observation": sync_rows[0],
            "evidence_status": "missing_for_current_round",
            "evidence_authentication": "caller_declared",
            "execution_authorized": False,
        }
