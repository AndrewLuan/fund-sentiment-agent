# 功能概述：为单次前向周期登记离线研究交接计划，并按账本实际记录汇总待办。
# 主要职责：freeze_plan 固定周期、基金及调用预算；record_capture 绑定已登记的
# SearchRun 与本地原件；summarize 读取实际证据和预测，生成逐基金缺口。
# 代码库关系：复用 Ledger 锁、JSONL 追加和 SearchRun/Evidence/Forecast 模型；
# collection_review 用于有评价计划的逐槽位研究，此处覆盖日常周期交接。
# 输入输出与副作用：仅写指定 Ledger 的交接记录，调用者负责提供真实周期和时钟。
# 文件哈希表示读取时内容一致，摘要为研究准备状态，正式预测及订单仍由现有入口校验。

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from .models import Evidence, Forecast, SearchRun
from .paper import _instant

_PLANS = "terra_handoff_plans"
_CAPTURES = "terra_handoff_captures"


def _hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _read_plan(ledger, plan_id):
    plans = ledger._read(_PLANS)
    matches = [p for p in plans if p.get("plan_id") == plan_id]
    if len(matches) != 1:
        raise ValueError("plan missing or duplicated")
    plan = matches[0]
    if _hash({k: v for k, v in plan.items() if k not in {"plan_id", "recorded_at"}}) != plan_id:
        raise ValueError("plan identity mismatch")
    return plan


def _sources_match(plan):
    try:
        cycle = plan["cycle"]
        snapshot = hashlib.sha256(Path(cycle["snapshot"]).read_bytes()).hexdigest()
        source = plan.get("cycle_source")
        return snapshot == cycle["snapshot_sha256"] and (
            source is None
            or hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() == source["sha256"]
        )
    except (OSError, KeyError, TypeError):
        return False


def _kind(run):
    actions = set(run.parameters) - {"response_length"}
    if actions in ({"search_query"}, {"system2_search_query"}):
        return "search"
    if actions and actions <= {"open", "click"}:
        return "open"
    return None


def freeze_plan(ledger, *, cycle, fund_codes, budget, cycle_path=None):
    """在账本锁内冻结调用者提供的周期身份与搜索、打开和补读预算。"""
    if not isinstance(cycle, dict) or not isinstance(fund_codes, list) or not fund_codes:
        raise ValueError("invalid cycle or funds")
    if len(set(fund_codes)) != len(fund_codes) or any(
        not isinstance(x, str) or len(x) != 6 or not x.isascii() or not x.isdigit()
        for x in fund_codes
    ):
        raise ValueError("invalid fund codes")
    if (
        not isinstance(budget, dict)
        or set(budget) != {"search", "open", "read"}
        or any(type(v) is not int or v < 0 for v in budget.values())
    ):
        raise ValueError("invalid budget")
    if cycle.get("baseline_status") != "ready" or set(cycle.get("fund_rules", {})) != set(
        fund_codes
    ):
        raise ValueError("cycle not ready or fund scope differs")
    fields = (
        "base_nav_date",
        "target_nav_date",
        "deadline",
        "snapshot",
        "snapshot_sha256",
        "frequency_method_id",
    )
    if any(not isinstance(cycle.get(k), str) or not cycle[k] for k in fields):
        raise ValueError("incomplete cycle")
    if date.fromisoformat(cycle["base_nav_date"]) >= date.fromisoformat(cycle["target_nav_date"]):
        raise ValueError("invalid cycle dates")
    digest = cycle["snapshot_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid snapshot hash")
    if hashlib.sha256(Path(cycle["snapshot"]).read_bytes()).hexdigest() != digest:
        raise ValueError("snapshot hash mismatch")
    cycle_source = None
    if cycle_path is not None:
        cycle_path = Path(cycle_path).resolve(strict=True)
        cycle_bytes = cycle_path.read_bytes()
        if json.loads(cycle_bytes) != cycle:
            raise ValueError("cycle file differs")
        cycle_source = {"path": str(cycle_path), "sha256": hashlib.sha256(cycle_bytes).hexdigest()}
    identity = {
        "cycle_source": cycle_source,
        "cycle": {**{k: cycle[k] for k in fields}, "fund_rules": cycle["fund_rules"]},
        "fund_codes": list(fund_codes),
        "budget": dict(budget),
    }
    plan_id = _hash(identity)
    with ledger.lock:
        now = _instant(ledger.clock())
        if not _sources_match(identity):
            raise ValueError("cycle or snapshot changed")
        if now > _instant(cycle["deadline"]):
            raise ValueError("cycle deadline passed")
        plans = ledger._read(_PLANS)
        existing = [p for p in plans if p.get("plan_id") == plan_id]
        if existing:
            return _read_plan(ledger, plan_id)
        if any(
            p.get("cycle", {}).get("target_nav_date") == cycle["target_nav_date"] for p in plans
        ):
            raise ValueError("cycle plan already frozen")
        plan = dict(identity, plan_id=plan_id, recorded_at=now.isoformat())
        if not _sources_match(identity) or _instant(ledger.clock()) > _instant(cycle["deadline"]):
            raise ValueError("cycle or snapshot changed or deadline passed")
        ledger._append(_PLANS, plan)
        return plan


def record_capture(ledger, *, plan_id, kind, search_run_id, path):
    """关联一条实际账本调用及其原件；同一调用重试幂等，不合并重复结果。"""
    if kind not in {"search", "open", "read"}:
        raise ValueError("invalid capture kind")
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    source = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    with ledger.lock:
        plan = _read_plan(ledger, plan_id)
        now = _instant(ledger.clock())
        runs = [
            SearchRun.model_validate(x)
            for x in ledger._read("search_runs")
            if str(x.get("search_run_id")) == str(search_run_id)
        ]
        if len(runs) != 1:
            raise ValueError("search run missing or duplicated")
        run = runs[0]
        if run.raw_response is not None and raw != run.raw_response.encode("utf-8"):
            raise ValueError("capture differs from recorded raw response")
        if run.started_at < _instant(plan["recorded_at"]) or run.recorded_at > now:
            raise ValueError("capture time invalid")
        detected_kind = _kind(run)
        if detected_kind is not None and detected_kind != kind:
            raise ValueError("capture kind conflicts with parameters")
        rows = [x for x in ledger._read(_CAPTURES) if x.get("plan_id") == plan_id]
        prior = [x for x in rows if x.get("search_run_id") == str(run.search_run_id)]
        identity = dict(
            plan_id=plan_id,
            kind=kind,
            search_run_id=str(run.search_run_id),
            source=source,
            kind_status="parameters_matched" if detected_kind else "caller_declared_unknown",
            source_binding="ledger_raw_response"
            if run.raw_response is not None
            else "caller_declared",
        )
        if prior:
            if len(prior) != 1 or any(prior[0].get(k) != v for k, v in identity.items()):
                raise ValueError("capture identity conflict")
            if path.read_bytes() != raw:
                raise ValueError("capture source changed before retry")
            return prior[0]
        if sum(x.get("kind") == kind for x in rows) >= plan["budget"][kind]:
            raise ValueError("capture budget exhausted")
        if path.read_bytes() != raw:
            raise ValueError("capture source changed before recording")
        recorded = _instant(ledger.clock())
        if recorded < now:
            raise ValueError("clock moved backwards")
        deadline = _instant(plan["cycle"]["deadline"])
        temporal_status = (
            "on_time"
            if max(_instant(run.completed_at), _instant(run.recorded_at), recorded) <= deadline
            else "late"
        )
        item = dict(
            identity,
            outcome=run.outcome,
            error=run.error,
            temporal_status=temporal_status,
            recorded_at=recorded.isoformat(),
        )
        ledger._append(_CAPTURES, item)
        return item


def summarize(ledger, plan_id):
    """返回来源文件状态和逐基金已登记证据/预测；预测准备仍需正式入口核验。"""
    with ledger.lock:
        plan = _read_plan(ledger, plan_id)
        now = _instant(ledger.clock())
        sources_before = _sources_match(plan)
        captures = [x for x in ledger._read(_CAPTURES) if x.get("plan_id") == plan_id]
        runs = {
            str(r.search_run_id): r
            for r in map(SearchRun.model_validate, ledger._read("search_runs"))
        }
        evidence = list(map(Evidence.model_validate, ledger._read("evidence")))
        predictions = list(map(Forecast.model_validate, ledger._read("predictions")))
        output = []
        for row in captures:
            run = runs.get(row["search_run_id"])
            try:
                valid = (
                    hashlib.sha256(Path(row["source"]["path"]).read_bytes()).hexdigest()
                    == row["source"]["sha256"]
                )
            except OSError:
                valid = False
            try:
                temporal = (
                    "on_time"
                    if run is not None
                    and max(
                        _instant(run.completed_at),
                        _instant(run.recorded_at),
                        _instant(row["recorded_at"]),
                    )
                    <= _instant(plan["cycle"]["deadline"])
                    else "late"
                )
            except (KeyError, TypeError, ValueError):
                temporal = "unknown"
            output.append(
                dict(
                    row,
                    source_status="matching" if valid else "unavailable_or_changed",
                    effective_temporal_status=temporal,
                    run_status=run.outcome if run else "missing",
                )
            )
        deadline = _instant(plan["cycle"]["deadline"])
        funds = {}
        selected = {
            x["search_run_id"]
            for x in output
            if x["source_status"] == "matching"
            and x["run_status"] != "missing"
            and x["effective_temporal_status"] == "on_time"
            and x["source_binding"] == "ledger_raw_response"
            and x["kind_status"] == "parameters_matched"
        }
        all_selected = {x["search_run_id"] for x in captures}
        for code in plan["fund_codes"]:
            recorded_sources = [
                e.evidence_id
                for e in evidence
                if e.search_run_id
                and str(e.search_run_id) in all_selected
                and code in e.related_funds
                and max(e.recorded_at, e.observed_at) <= deadline
            ]
            sources = [
                e.evidence_id
                for e in evidence
                if e.search_run_id
                and str(e.search_run_id) in selected
                and code in e.related_funds
                and max(e.recorded_at, e.observed_at) <= deadline
            ]
            forecasts = [
                p
                for p in predictions
                if p.fund_code == code
                and str(p.base_nav_date) == plan["cycle"]["base_nav_date"]
                and str(p.target_nav_date) == plan["cycle"]["target_nav_date"]
                and p.mode == "forward"
                and not p.late
                and _instant(p.information_cutoff) <= _instant(p.issued_at) <= min(deadline, now)
                and _instant(p.deadline) == deadline
                and p.data_snapshot_sha256 == plan["cycle"]["snapshot_sha256"]
                and p.method_id != plan["cycle"]["frequency_method_id"]
                and p.evidence_ids
            ]
            verified = []
            for p in forecasts:
                try:
                    ledger.validate_forecast_dependencies([p])
                except ValueError:
                    continue
                verified.append(p.prediction_id)
            funds[code] = dict(
                evidence_ids=sources,
                recorded_evidence_ids=recorded_sources,
                prediction_ids=verified,
                prediction_evidence_membership="evidence_subset"
                if len(verified) == 1
                and all(
                    e in sources
                    for e in next(
                        p for p in forecasts if p.prediction_id == verified[0]
                    ).evidence_ids
                )
                else "unknown",
                prediction_plan_binding="unknown",
                evidence_status="recorded" if sources else "missing",
                prediction_status="registered_dependencies_checked"
                if len(verified) == 1
                else "missing_or_ambiguous",
            )
        source_stable = sources_before and _sources_match(plan)
        captures_stable = True
        for row in output:
            try:
                current = hashlib.sha256(Path(row["source"]["path"]).read_bytes()).hexdigest()
            except OSError:
                current = None
            if current != row["source"]["sha256"]:
                row["source_status"] = "unavailable_or_changed"
                captures_stable = False
        if not source_stable or not captures_stable:
            for fund in funds.values():
                fund["prediction_evidence_membership"] = "unknown"
                if not captures_stable:
                    fund["evidence_ids"] = []
                    fund["evidence_status"] = "unknown"
        return dict(
            cycle_source_status="matching_caller_declared"
            if source_stable and plan.get("cycle_source")
            else "unknown",
            snapshot_status="matching" if source_stable else "unknown",
            budget_scope="recorded_calls_only",
            plan=plan,
            captures=output,
            funds=funds,
            deadline_status="open" if now <= deadline else "expired",
            scope="caller_supplied_cycle_and_local_records",
        )
