"""冻结广域采集派发预算，并汇合原生子会话的声明与已有采集账本。

freeze_dispatch 绑定已有 terra_handoff 周期，按任务固定独立目录、搜索/打开/补读额度、
汇合时间和预测信息截止；任务说明是开放文本，来源可在运行时扩展。record_worker_result
追加调用方声明的完成时间、用量、失败和已有 SearchRun 引用，允许超时后追加迟到结果，
相同提交可重试；summarize_dispatch 检查现有 handoff 原件和真实登记时点，分别列出
截止前后材料、未返回任务、登记数与声明用量。相同内容及 URL 的不同调用各自保留。
摘要逐条区分截止前报告、截止后报告、报告观察缺失及尚未报告，便于检查材料遗漏。
本模块复用 Ledger 锁、同步追加、terra_handoff 的计划身份及来源检查，不启动会话、
访问网络或登记预测。模型与实际工具用量由运行子会话声明；失联时用量保持未知。
时钟、网页真实性及非项目锁写入依赖运行环境，汇合结果供预测入口进一步核验。
"""

import hashlib
import os
from collections import Counter
from pathlib import Path

from . import paired_portfolio_protocol as directories
from . import terra_handoff
from .models import SearchRun
from .paper import _instant

_PLANS = "collection_dispatch_plans"
_RESULTS = "collection_dispatch_results"
_PLAN_OBSERVATIONS = "collection_dispatch_plan_observations"
_RESULT_OBSERVATIONS = "collection_dispatch_result_observations"
_KINDS = ("search", "open", "read")
_STATUSES = {"completed", "partial", "failed", "timed_out"}


def _sync(ledger, name):
    """同步既有日志文件及目录，允许写后中断通过下次读取保守恢复。"""
    path = ledger.root / f"{name}.jsonl"
    if path.exists():
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
        directories._sync_ledger_directory(ledger)


def _observations(ledger, name, records, now):
    """读取同步后的写后观察；未见观察的记录保留未知。"""
    _sync(ledger, name)
    found = {}
    for row in ledger._read(name):
        identity = row.get("entity_id")
        record = records.get(identity)
        if (
            set(row) != {"entity_id", "observed_at", "observation_sha256"}
            or record is None
            or identity in found
            or row["observation_sha256"]
            != terra_handoff._hash(
                {key: value for key, value in row.items() if key != "observation_sha256"}
            )
            or not _instant(record["recorded_at"]) <= _instant(row["observed_at"]) <= now
        ):
            raise ValueError("invalid collection persistence observation")
        found[identity] = row
    return found


def _existing_observations(ledger, source_name, observation_name, now):
    _sync(ledger, source_name)
    key = "dispatch_id" if source_name == _PLANS else "event_id"
    rows = ledger._read(source_name)
    records = {row[key]: row for row in rows}
    if len(records) != len(rows):
        raise ValueError("collection observation source identity mismatch")
    return records, _observations(ledger, observation_name, records, now)


def _ensure_observation(ledger, *, source_name, observation_name, identity, record):
    """同步源记录后取得真实写后时钟；重复调用复用已有观察。"""
    _sync(ledger, source_name)
    now = _instant(ledger.clock())
    records, observations = _existing_observations(ledger, source_name, observation_name, now)
    if records.get(identity) != record:
        raise ValueError("collection observation source identity mismatch")
    existing = observations.get(identity)
    if existing is not None:
        return existing
    if now < _instant(record["recorded_at"]):
        raise ValueError("collection clock moved backwards")
    row = {"entity_id": identity, "observed_at": now.isoformat()}
    row["observation_sha256"] = terra_handoff._hash(row)
    ledger._append(observation_name, row)
    _sync(ledger, observation_name)
    return row


def _budget(value, *, unknown=False):
    if not isinstance(value, dict) or set(value) != set(_KINDS):
        raise ValueError("invalid collection budget")
    if any(
        (v is not None or not unknown) and (type(v) is not int or v < 0) for v in value.values()
    ):
        raise ValueError("invalid collection budget value")
    return dict(value)


def _inside(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def _check_output_directories(plan):
    """重验冻结的绝对目录未被符号链接重定向且彼此保持独立。"""
    try:
        root = Path(plan["output_root"])
        if not root.is_absolute() or root.resolve() != root:
            raise ValueError("dispatch output root changed")
        folders = []
        for slot in plan["workers"]:
            folder = Path(slot["output_dir"])
            if not folder.is_absolute() or folder.resolve() != folder or folder == root:
                raise ValueError("worker output directory changed")
            try:
                folder.relative_to(root)
            except ValueError as exc:
                raise ValueError("worker output directory outside root") from exc
            for prior in folders:
                if folder.is_relative_to(prior) or prior.is_relative_to(folder):
                    raise ValueError("worker output directories overlap")
            folders.append(folder)
    except (KeyError, TypeError, OSError, RuntimeError) as exc:
        raise ValueError("worker output directory unavailable") from exc


def _read_plan(ledger, dispatch_id):
    _sync(ledger, _PLANS)
    matches = [item for item in ledger._read(_PLANS) if item.get("dispatch_id") == dispatch_id]
    if len(matches) != 1:
        raise ValueError("dispatch plan missing or duplicated")
    plan = matches[0]
    if terra_handoff._hash(
        {
            k: v
            for k, v in plan.items()
            if k not in {"dispatch_id", "recorded_at", "plan_record_sha256"}
        }
    ) != dispatch_id or terra_handoff._hash(
        {k: v for k, v in plan.items() if k != "plan_record_sha256"}
    ) != plan.get("plan_record_sha256"):
        raise ValueError("dispatch plan identity mismatch")
    _check_output_directories(plan)
    return plan


def freeze_dispatch(
    ledger, *, handoff_plan_id, output_root, information_cutoff, join_deadline, workers
):
    """固定一次周期的任务范围和预算；重复提交复用原计划。"""
    if not isinstance(workers, list) or not workers:
        raise ValueError("collection workers required")
    root = Path(output_root).resolve()
    slots, names, paths = [], set(), []
    for item in workers:
        if not isinstance(item, dict) or set(item) != {
            "worker_id",
            "scope",
            "output_dir",
            "budget",
        }:
            raise ValueError("invalid worker specification")
        worker_id, scope = item["worker_id"], item["scope"]
        if (
            not isinstance(worker_id, str)
            or not worker_id.strip()
            or worker_id != worker_id.strip()
            or worker_id in names
            or not isinstance(scope, str)
            or not scope.strip()
        ):
            raise ValueError("invalid worker identity or scope")
        folder = Path(item["output_dir"]).resolve()
        if (
            folder == root
            or not _inside(folder, root)
            or any(_inside(folder, other) or _inside(other, folder) for other in paths)
        ):
            raise ValueError("worker output directories must be disjoint under output root")
        names.add(worker_id)
        paths.append(folder)
        slots.append(
            {
                "worker_id": worker_id,
                "scope": scope,
                "output_dir": str(folder),
                "budget": _budget(item["budget"]),
                "requested_model": "gpt-6.1-terra",
                "requested_reasoning_effort": "medium",
            }
        )
    with ledger.lock:
        handoff = terra_handoff._read_plan(ledger, handoff_plan_id)
        now = _instant(ledger.clock())
        cutoff, join = _instant(information_cutoff), _instant(join_deadline)
        if not (
            _instant(handoff["recorded_at"]) <= now
            and _instant(handoff["recorded_at"])
            < join
            <= cutoff
            <= _instant(handoff["cycle"]["deadline"])
        ):
            raise ValueError("dispatch time outside collection window")
        if not terra_handoff._sources_match(handoff):
            raise ValueError("handoff cycle or snapshot changed")
        allocated = {kind: sum(slot["budget"][kind] for slot in slots) for kind in _KINDS}
        if any(allocated[kind] > handoff["budget"][kind] for kind in _KINDS):
            raise ValueError("worker budgets exceed handoff budget")
        identity = {
            "schema": "collection_dispatch_v1",
            "handoff_plan_id": handoff_plan_id,
            "output_root": str(root),
            "information_cutoff": cutoff.isoformat(),
            "join_deadline": join.isoformat(),
            "workers": slots,
        }
        dispatch_id = terra_handoff._hash(identity)
        existing = [
            row for row in ledger._read(_PLANS) if row.get("handoff_plan_id") == handoff_plan_id
        ]
        if existing:
            if len(existing) != 1 or existing[0].get("dispatch_id") != dispatch_id:
                raise ValueError("handoff dispatch already frozen")
            prior = _read_plan(ledger, dispatch_id)
            if _instant(prior["recorded_at"]) > now:
                raise ValueError("dispatch clock moved backwards")
            observation = _ensure_observation(
                ledger,
                source_name=_PLANS,
                observation_name=_PLAN_OBSERVATIONS,
                identity=dispatch_id,
                record=prior,
            )
            _check_output_directories(prior)
            return {**prior, "persistence_observation": observation}
        if now >= join:
            raise ValueError("dispatch time outside collection window")
        plan = {**identity, "dispatch_id": dispatch_id, "recorded_at": now.isoformat()}
        plan["plan_record_sha256"] = terra_handoff._hash(plan)
        if not terra_handoff._sources_match(handoff) or _instant(ledger.clock()) >= join:
            raise ValueError("handoff changed or dispatch window passed")
        ledger._append(_PLANS, plan)
        _sync(ledger, _PLANS)
        observation = _ensure_observation(
            ledger,
            source_name=_PLANS,
            observation_name=_PLAN_OBSERVATIONS,
            identity=dispatch_id,
            record=plan,
        )
        _check_output_directories(plan)
        return {**plan, "persistence_observation": observation}


def _captures(ledger, plan, slot):
    rows = [
        row
        for row in ledger._read("terra_handoff_captures")
        if row.get("plan_id") == plan["handoff_plan_id"]
        and _inside(row.get("source", {}).get("path", ""), slot["output_dir"])
    ]
    identities = [row.get("search_run_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in identities) or len(
        set(identities)
    ) != len(identities):
        raise ValueError("invalid or duplicate capture identity")
    if any(row.get("kind") not in _KINDS for row in rows):
        raise ValueError("invalid capture kind")
    return rows


def _worker_captures(ledger, plan):
    """一次收集各任务原件，拒绝同一 SearchRun 被多个任务认领。"""
    _check_output_directories(plan)
    claimed, grouped = {}, {}
    for slot in plan["workers"]:
        worker_id = slot["worker_id"]
        rows = _captures(ledger, plan, slot)
        for row in rows:
            identity = row["search_run_id"]
            if identity in claimed and claimed[identity] != worker_id:
                raise ValueError("capture claimed by multiple workers")
            claimed[identity] = worker_id
        grouped[worker_id] = rows
    _check_output_directories(plan)
    return grouped


def _runs(ledger):
    runs = {}
    for item in ledger._read("search_runs"):
        run = SearchRun.model_validate(item)
        key = str(run.search_run_id)
        if key in runs:
            raise ValueError("duplicate search run identity")
        runs[key] = run
    return runs


def _results(ledger, plan, now):
    _sync(ledger, _RESULTS)
    latest, by_id = {}, {}
    slots = {slot["worker_id"]: slot for slot in plan["workers"]}
    runs = _runs(ledger)
    grouped = _worker_captures(ledger, plan)
    required = {
        "schema",
        "dispatch_id",
        "worker_id",
        "status",
        "started_at",
        "completed_at",
        "usage",
        "capture_ids",
        "error",
        "previous_event_id",
        "recorded_at",
        "event_id",
    }
    for row in ledger._read(_RESULTS):
        if row.get("dispatch_id") != plan["dispatch_id"]:
            continue
        worker_id = row.get("worker_id")
        previous = latest.get(worker_id)
        if (
            set(row) != required
            or row["schema"] != "collection_worker_result_v1"
            or worker_id not in slots
            or row.get("event_id") in by_id
            or row.get("previous_event_id") != (previous["event_id"] if previous else None)
            or terra_handoff._hash({k: v for k, v in row.items() if k != "event_id"})
            != row.get("event_id")
            or _instant(row["recorded_at"]) > now
            or _instant(row["recorded_at"]) < _instant(plan["recorded_at"])
            or (
                previous is not None
                and _instant(row["recorded_at"]) < _instant(previous["recorded_at"])
            )
        ):
            raise ValueError("invalid collection result chain")
        status = row["status"]
        if status not in _STATUSES:
            raise ValueError("invalid collection result status")
        usage = _budget(row["usage"], unknown=status != "completed")
        if any(usage[k] is not None and usage[k] > slots[worker_id]["budget"][k] for k in _KINDS):
            raise ValueError("worker budget exceeded")
        references = row["capture_ids"]
        if (
            not isinstance(references, list)
            or any(not isinstance(value, str) or not value for value in references)
            or len(set(references)) != len(references)
        ):
            raise ValueError("invalid capture references")
        if (status == "completed" and row["error"] is not None) or (
            status != "completed"
            and (not isinstance(row["error"], str) or not row["error"].strip())
        ):
            raise ValueError("invalid worker result error")
        recorded = _instant(row["recorded_at"])
        started = _instant(row["started_at"]) if row["started_at"] is not None else None
        finished = _instant(row["completed_at"]) if row["completed_at"] is not None else None
        if (
            (
                status == "timed_out"
                and (finished is not None or recorded < _instant(plan["join_deadline"]))
            )
            or (status != "timed_out" and (started is None or finished is None))
            or (started is not None and not _instant(plan["recorded_at"]) <= started <= recorded)
            or (finished is not None and (started is None or not started <= finished <= recorded))
        ):
            raise ValueError("invalid worker result time")
        captures = {item["search_run_id"]: item for item in grouped[worker_id]}
        if not set(references).issubset(captures):
            raise ValueError("worker capture reference unavailable")
        counts = Counter(captures[key]["kind"] for key in references)
        if any(usage[k] is not None and counts[k] > usage[k] for k in _KINDS):
            raise ValueError("registered calls exceed declared usage")
        for key in references:
            run, capture = runs.get(key), captures[key]
            if run is None:
                raise ValueError("worker capture run unavailable")
            if (
                run.started_at < _instant(plan["recorded_at"])
                or (started is not None and run.started_at < started)
                or (finished is not None and run.completed_at > finished)
                or max(_instant(run.completed_at), _instant(run.recorded_at))
                > _instant(capture["recorded_at"])
                or _instant(capture["recorded_at"]) > recorded
            ):
                raise ValueError("worker capture timeline invalid")
        if previous is not None:
            if previous["status"] != "timed_out" or status == "timed_out":
                raise ValueError("worker already has terminal result")
            if not set(previous["capture_ids"]).issubset(references) or any(
                previous["usage"][k] is not None
                and (usage[k] is None or usage[k] < previous["usage"][k])
                for k in _KINDS
            ):
                raise ValueError("worker result loses earlier observations")
            if started is not None and started > _instant(previous["recorded_at"]):
                raise ValueError("late worker started after timeout")
        latest[worker_id] = row
        by_id[row["event_id"]] = row
    _check_output_directories(plan)
    return latest, by_id


def record_worker_result(
    ledger,
    *,
    dispatch_id,
    worker_id,
    status,
    started_at,
    completed_at,
    usage,
    capture_ids,
    error=None,
):
    """追加一次子会话结果；时间与用量为调用方声明，登记时间采用本机时钟。"""
    if status not in _STATUSES:
        raise ValueError("invalid worker status")
    if (
        not isinstance(capture_ids, list)
        or any(not isinstance(x, str) or not x for x in capture_ids)
        or len(set(capture_ids)) != len(capture_ids)
    ):
        raise ValueError("invalid capture references")
    used = _budget(usage, unknown=status != "completed")
    if status in {"partial", "failed", "timed_out"} and (
        not isinstance(error, str) or not error.strip()
    ):
        raise ValueError("worker failure reason required")
    if status == "completed" and error is not None:
        raise ValueError("completed worker cannot declare error")
    with ledger.lock:
        now = _instant(ledger.clock())
        plan = _read_plan(ledger, dispatch_id)
        _ensure_observation(
            ledger,
            source_name=_PLANS,
            observation_name=_PLAN_OBSERVATIONS,
            identity=dispatch_id,
            record=plan,
        )
        handoff = terra_handoff._read_plan(ledger, plan["handoff_plan_id"])
        if not terra_handoff._sources_match(handoff):
            raise ValueError("handoff cycle or snapshot changed")
        slot = next((item for item in plan["workers"] if item["worker_id"] == worker_id), None)
        if slot is None:
            raise ValueError("unknown worker")
        if any(used[k] is not None and used[k] > slot["budget"][k] for k in _KINDS):
            raise ValueError("worker budget exceeded")
        started = _instant(started_at) if started_at is not None else None
        finished = _instant(completed_at) if completed_at is not None else None
        if status == "timed_out":
            if finished is not None or now < _instant(plan["join_deadline"]):
                raise ValueError("invalid timeout observation")
        elif started is None or finished is None:
            raise ValueError("worker completion time required")
        if started is not None and not _instant(plan["recorded_at"]) <= started <= now:
            raise ValueError("invalid worker start time")
        if finished is not None and (started is None or not started <= finished <= now):
            raise ValueError("invalid worker completion time")
        grouped = _worker_captures(ledger, plan)
        rows = grouped[worker_id]
        selected = {row["search_run_id"]: row for row in rows}
        if not set(capture_ids).issubset(selected):
            raise ValueError("worker capture reference unavailable")
        runs = _runs(ledger)
        for key in capture_ids:
            run = runs.get(key)
            if run is None or run.started_at < _instant(plan["recorded_at"]):
                raise ValueError("worker capture predates dispatch or has no run")
            if started is not None and run.started_at < started:
                raise ValueError("worker capture predates worker start")
            if finished is not None and run.completed_at > finished:
                raise ValueError("worker capture completed after worker")
            if (
                max(_instant(run.completed_at), _instant(run.recorded_at))
                > _instant(selected[key]["recorded_at"])
                or _instant(selected[key]["recorded_at"]) > now
            ):
                raise ValueError("worker capture timeline invalid")
        registered = Counter(row["kind"] for row in rows)
        if any(used[k] is not None and registered[k] > used[k] for k in _KINDS):
            raise ValueError("registered calls exceed declared usage")
        latest, events = _results(ledger, plan, now)
        previous = latest.get(worker_id)
        body = {
            "dispatch_id": dispatch_id,
            "worker_id": worker_id,
            "status": status,
            "started_at": started.isoformat() if started is not None else None,
            "completed_at": finished.isoformat() if finished is not None else None,
            "usage": used,
            "capture_ids": list(capture_ids),
            "error": error,
        }
        # 即使之后已有较晚结果，重试同一提交仍可安全复用。
        for item in events.values():
            if all(item.get(key) == value for key, value in body.items()):
                observation = _ensure_observation(
                    ledger,
                    source_name=_RESULTS,
                    observation_name=_RESULT_OBSERVATIONS,
                    identity=item["event_id"],
                    record=item,
                )
                if _worker_captures(ledger, plan) != grouped:
                    raise ValueError("worker captures changed during result recovery")
                return {**item, "persistence_observation": observation}
        if previous:
            if previous["status"] != "timed_out" or status == "timed_out":
                raise ValueError("worker already has terminal result")
            if not set(previous["capture_ids"]).issubset(capture_ids) or any(
                previous["usage"][k] is not None
                and (used[k] is None or used[k] < previous["usage"][k])
                for k in _KINDS
            ):
                raise ValueError("worker result loses earlier observations")
            if started is not None and started > _instant(previous["recorded_at"]):
                raise ValueError("late worker started after timeout")
        identity = {
            "schema": "collection_worker_result_v1",
            **body,
            "previous_event_id": previous["event_id"] if previous else None,
            "recorded_at": now.isoformat(),
        }
        result = {**identity, "event_id": terra_handoff._hash(identity)}
        if _worker_captures(ledger, plan) != grouped:
            raise ValueError("worker captures changed during result recording")
        ledger._append(_RESULTS, result)
        _sync(ledger, _RESULTS)
        if _worker_captures(ledger, plan) != grouped:
            raise ValueError("worker captures changed during result recording")
        observation = _ensure_observation(
            ledger,
            source_name=_RESULTS,
            observation_name=_RESULT_OBSERVATIONS,
            identity=result["event_id"],
            record=result,
        )
        if _worker_captures(ledger, plan) != grouped:
            raise ValueError("worker captures changed during result observation")
        return {**result, "persistence_observation": observation}


def summarize_dispatch(ledger, dispatch_id):
    """汇总任务状态、登记调用和本轮预测截止前可用的采集引用。"""
    with ledger.lock:
        now = _instant(ledger.clock())
        plan = _read_plan(ledger, dispatch_id)
        handoff = terra_handoff._read_plan(ledger, plan["handoff_plan_id"])
        stable = terra_handoff._sources_match(handoff)
        latest, events = _results(ledger, plan, now)
        _, plan_observations = _existing_observations(ledger, _PLANS, _PLAN_OBSERVATIONS, now)
        _, result_observations = _existing_observations(ledger, _RESULTS, _RESULT_OBSERVATIONS, now)
        plan_observation = plan_observations.get(dispatch_id)
        runs = _runs(ledger)
        cutoff = _instant(plan["information_cutoff"])
        join = _instant(plan["join_deadline"])
        result = []
        assigned_ids = set()
        observed_sources = []
        grouped = _worker_captures(ledger, plan)
        for slot in plan["workers"]:
            rows = grouped[slot["worker_id"]]
            assigned_ids.update(row["search_run_id"] for row in rows)
            registered = Counter(row["kind"] for row in rows)
            event = latest.get(slot["worker_id"])
            result_observation = result_observations.get(event["event_id"]) if event else None
            conflict = any(
                registered[kind] > slot["budget"][kind]
                or (
                    event is not None
                    and event["usage"][kind] is not None
                    and event["usage"][kind] < registered[kind]
                )
                for kind in _KINDS
            )
            budget_status = (
                "conflict"
                if conflict
                else "unknown"
                if event is None or any(event["usage"][kind] is None for kind in _KINDS)
                else "within_declared_budget"
            )
            timely_reported = {
                capture_id
                for item in events.values()
                if item["worker_id"] == slot["worker_id"]
                and item["event_id"] in result_observations
                and _instant(result_observations[item["event_id"]]["observed_at"]) <= cutoff
                for capture_id in item["capture_ids"]
            }
            observed_reported = {
                capture_id
                for item in events.values()
                if item["worker_id"] == slot["worker_id"]
                and item["event_id"] in result_observations
                for capture_id in item["capture_ids"]
            }
            reported = {
                capture_id
                for item in events.values()
                if item["worker_id"] == slot["worker_id"]
                for capture_id in item["capture_ids"]
            }
            captures = []
            for row in rows:
                run = runs.get(row["search_run_id"])
                source = Path(row["source"]["path"])
                try:
                    raw = source.read_bytes()
                    matches = hashlib.sha256(raw).hexdigest() == row["source"]["sha256"]
                except OSError:
                    raw = None
                    matches = False
                observed_sources.append((source, row["source"]["sha256"]))
                time_available = bool(
                    plan_observation is not None
                    and _instant(plan_observation["observed_at"]) <= join
                    and run is not None
                    and _instant(plan_observation["observed_at"]) <= _instant(run.started_at)
                    and row["search_run_id"] in timely_reported
                    and max(
                        _instant(run.completed_at),
                        _instant(run.recorded_at),
                        _instant(row["recorded_at"]),
                    )
                    <= min(cutoff, now)
                )
                available = bool(
                    stable
                    and matches
                    and run is not None
                    and run.raw_response is not None
                    and raw == run.raw_response.encode("utf-8")
                    and run.outcome != "failed"
                    and row.get("source_binding") == "ledger_raw_response"
                    and time_available
                )
                captures.append(
                    {
                        "search_run_id": row["search_run_id"],
                        "kind": row["kind"],
                        "worker_report_status": (
                            "reported_before_cutoff"
                            if row["search_run_id"] in timely_reported
                            else "reported_after_cutoff"
                            if row["search_run_id"] in observed_reported
                            else "report_observation_missing"
                            if row["search_run_id"] in reported
                            else "unreported"
                        ),
                        "time_before_cutoff": time_available,
                        "available_before_cutoff": available,
                        "prediction_input_status": (
                            "unavailable"
                            if not available
                            else "budget_conflict"
                            if budget_status == "conflict"
                            else "budget_unknown"
                            if budget_status == "unknown"
                            else "available_caller_declared"
                        ),
                        "kind_authentication": row.get("kind_status", "unknown"),
                        "source_authentication": "unknown",
                        "run_status": run.outcome if run is not None else "missing",
                        "source_status": "matching" if matches else "unavailable_or_changed",
                    }
                )
            result.append(
                {
                    "worker_id": slot["worker_id"],
                    "status": event["status"] if event else "awaiting_or_unreported",
                    "requested_model": slot["requested_model"],
                    "requested_reasoning_effort": slot["requested_reasoning_effort"],
                    "model_authentication": "caller_declared",
                    "usage": event["usage"] if event else {kind: None for kind in _KINDS},
                    "registered_calls": {kind: registered[kind] for kind in _KINDS},
                    "budget_status": budget_status,
                    "join_timeliness": "unknown"
                    if result_observation is None
                    else (
                        "on_time" if _instant(result_observation["observed_at"]) <= join else "late"
                    ),
                    "information_cutoff_timeliness": "unknown"
                    if result_observation is None
                    else (
                        "on_time"
                        if _instant(result_observation["observed_at"]) <= cutoff
                        else "late"
                    ),
                    "persistence_observation": result_observation,
                    "captures": captures,
                    "result": event,
                }
            )
        stable = stable and terra_handoff._sources_match(handoff)
        for source, expected in observed_sources:
            try:
                stable = stable and hashlib.sha256(source.read_bytes()).hexdigest() == expected
            except OSError:
                stable = False
        if _worker_captures(ledger, plan) != grouped:
            raise ValueError("worker captures changed during summary")
        if not stable:
            for worker in result:
                for item in worker["captures"]:
                    item["available_before_cutoff"] = False
                    item["prediction_input_status"] = "unknown"
        finished = _instant(ledger.clock())
        if finished < now:
            raise ValueError("collection summary clock moved backwards")
        if finished > cutoff:
            for worker in result:
                for item in worker["captures"]:
                    if item["prediction_input_status"] == "available_caller_declared":
                        item["prediction_input_status"] = "summary_after_cutoff"
        return {
            "dispatch_id": dispatch_id,
            "summary_started_at": now.isoformat(),
            "observed_at": finished.isoformat(),
            "information_cutoff_status": "open" if finished <= cutoff else "passed",
            "join_assembly_timeliness": "on_time" if finished <= join else "late",
            "information_cutoff_assembly_timeliness": "on_time" if finished <= cutoff else "late",
            "handoff_source_status": "matching_caller_declared" if stable else "unknown",
            "plan_persistence_observation": plan_observation,
            "plan_join_timeliness": "unknown"
            if plan_observation is None
            else ("on_time" if _instant(plan_observation["observed_at"]) <= join else "late"),
            "snapshot_consistency": "matching" if stable else "unknown",
            "usage_scope": "caller_declared_and_registered_calls",
            "unassigned_capture_ids": [
                row["search_run_id"]
                for row in ledger._read("terra_handoff_captures")
                if row.get("plan_id") == plan["handoff_plan_id"]
                and row.get("search_run_id") not in assigned_ids
            ],
            "workers": result,
        }
