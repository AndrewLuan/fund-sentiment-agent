# 功能概述：为单次前向周期登记离线研究交接计划，并按账本实际记录汇总待办。
# 主要职责：freeze_plan 固定周期、基金及调用预算；record_capture 绑定已登记的
# SearchRun 与本地原件；summarize 读取实际证据和预测，生成逐基金缺口。
# 新版交接先固定 ready 周期清单原字节和 v2 周期身份；历史来源校验可通过已保存的
# 清单与周期证明重建，当前采集继续核验 cycle-latest。旧计划保持原有字段和身份。
# 代码库关系：复用 Ledger 锁、JSONL 追加和 SearchRun/Evidence/Forecast 模型；
# collection_review 用于有评价计划的逐槽位研究，此处覆盖日常周期交接。
# 输入输出与副作用：仅写指定 Ledger 的交接记录，调用者负责提供真实周期和时钟。
# 文件哈希表示读取时内容一致，摘要为研究准备状态，正式预测及订单仍由现有入口校验。

from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from . import forward_cycle_registry as cycles
from . import paired_portfolio_protocol as directories
from . import trusted_model_bytes
from .models import Evidence, Forecast, SearchRun
from .paper import _instant

_PLANS = "terra_handoff_plans"
_CAPTURES = "terra_handoff_captures"
_CYCLE_ARTIFACTS = "terra-handoff-cycles"
_HISTORY_SCHEMA = "terra_handoff_history_v2"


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
    v2 = plan.get("schema") == _HISTORY_SCHEMA
    if v2 and (
        set(plan)
        != {
            "schema",
            "cycle_archive",
            "cycle_source",
            "cycle",
            "fund_codes",
            "budget",
            "plan_id",
            "recorded_at",
            "plan_record_sha256",
        }
        or plan.get("plan_record_sha256")
        != _hash({k: v for k, v in plan.items() if k != "plan_record_sha256"})
    ):
        raise ValueError("invalid v2 handoff record")
    if not v2 and ("schema" in plan or "cycle_archive" in plan or "plan_record_sha256" in plan):
        raise ValueError("invalid handoff schema")
    if (
        _hash(
            {
                k: v
                for k, v in plan.items()
                if k not in {"plan_id", "recorded_at", "plan_record_sha256"}
            }
        )
        != plan_id
    ):
        raise ValueError("plan identity mismatch")
    return plan


def _stored_cycle(plan):
    """读取交接计划绑定的 ready 清单原字节并核对周期身份。"""
    archive = plan["cycle_archive"]
    if (
        not isinstance(archive, dict)
        or set(archive) != {"root", "sha256", "cycle_id"}
        or not isinstance(archive["root"], str)
        or not Path(archive["root"]).is_absolute()
        or not isinstance(archive["cycle_id"], str)
        or len(archive["cycle_id"]) != 64
        or archive["sha256"] != plan["cycle_source"]["sha256"]
    ):
        raise ValueError("invalid archived cycle identity")
    raw = trusted_model_bytes.read_bytes(archive["root"], archive["sha256"])
    saved = json.loads(raw)
    marker = saved["registry"]
    if (
        saved.get("baseline_status") != "ready"
        or not isinstance(marker, dict)
        or set(marker) != {"schema", "cycle_id", "context"}
        or marker["schema"] != "forward_cycle_registry_v2"
        or marker["cycle_id"] != archive["cycle_id"]
        or directories._digest(marker["context"]) != marker["cycle_id"]
        or any(saved[key] != value for key, value in plan["cycle"].items())
        or set(plan["fund_codes"]) != set(saved["fund_rules"])
    ):
        raise ValueError("archived cycle content mismatch")
    return saved


def _registered_cycle(ledger, saved, expected_cycle_id):
    """核对清单的 v2 周期引用与已完成的周期证明。"""
    marker = saved["registry"]
    if (
        not isinstance(marker, dict)
        or set(marker) != {"schema", "cycle_id", "context"}
        or marker.get("schema") != "forward_cycle_registry_v2"
        or marker.get("cycle_id") != expected_cycle_id
        or directories._digest(marker.get("context")) != expected_cycle_id
    ):
        raise ValueError("registered cycle marker mismatch")
    context = cycles._cycle_context(marker["context"]).model_dump(mode="json")
    fields = {
        "base_nav_date": "base_nav_date",
        "target_nav_date": "target_nav_date",
        "deadline": "deadline",
        "information_cutoff": "information_cutoff",
        "snapshot": "snapshot_path",
        "snapshot_sha256": "snapshot_sha256",
        "frequency_method_id": "method_id",
        "fund_rules": "funds",
        "strategy_thresholds": "thresholds",
    }
    if context.get("schema_version") != 2 or any(
        saved.get(source) != context[target] for source, target in fields.items()
    ):
        raise ValueError("registered cycle context mismatch")
    proof = cycles.read_cycle(ledger, expected_cycle_id)
    if proof["context"] != context or proof.get("proof_observation") is None:
        raise ValueError("registered cycle proof unavailable")
    return proof


def _sync_v2_plan(ledger, plan):
    """同步已登记的计划与内容寻址清单，并重核目录身份。"""
    with ledger.lock, directories._pinned_root(ledger) as check:
        saved = _stored_cycle(plan)
        directories._sync_ledger_directory(
            SimpleNamespace(root=Path(plan["cycle_archive"]["root"]))
        )
        with (ledger.root / f"{_PLANS}.jsonl").open("rb") as handle:
            os.fsync(handle.fileno())
        directories._sync_ledger_directory(ledger)
        check()
        if _stored_cycle(plan) != saved:
            raise ValueError("archived cycle changed during synchronization")


def historical_sources_match(ledger, plan, *, expected_cycle_id):
    """当前清单已合法进入后续周期时，核验旧 v2 交接绑定的不可变原件。"""
    try:
        if plan.get("schema") != _HISTORY_SCHEMA:
            return False
        archive = plan["cycle_archive"]
        if (
            archive["cycle_id"] != expected_cycle_id
            or Path(archive["root"]) != ledger.root.absolute() / _CYCLE_ARTIFACTS
        ):
            return False
        with ledger.lock, directories._pinned_root(ledger) as check:
            if _read_plan(ledger, plan["plan_id"]) != plan:
                return False
            _sync_v2_plan(ledger, plan)
            saved = _stored_cycle(plan)
            proof = _registered_cycle(ledger, saved, expected_cycle_id)
            if cycles.cycle_order_authentication(proof, plan["recorded_at"]) != "recorded_before":
                return False
            current_path = Path(plan["cycle_source"]["path"])
            current_raw = current_path.read_bytes()
            current = json.loads(current_raw)
            if current.get("baseline_status") != "ready" or date.fromisoformat(
                current["target_nav_date"]
            ) <= date.fromisoformat(saved["target_nav_date"]):
                return False
            _registered_cycle(ledger, current, current["registry"]["cycle_id"])
            # 读取当前周期的过程中，旧周期行情文件可能被外部进程替换。
            # 最终再次读取旧证明和行情快照，避免交付已失效的历史关联。
            if _registered_cycle(ledger, saved, expected_cycle_id) != proof:
                return False
            check()
            return (
                current_path.read_bytes() == current_raw
                and _stored_cycle(plan) == saved
                and _read_plan(ledger, plan["plan_id"]) == plan
            )
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


def _sources_match(plan):
    try:
        cycle = plan["cycle"]
        snapshot = hashlib.sha256(Path(cycle["snapshot"]).read_bytes()).hexdigest()
        source = plan.get("cycle_source")
        if plan.get("schema") == _HISTORY_SCHEMA:
            _stored_cycle(plan)
        return snapshot == cycle["snapshot_sha256"] and (
            source is None
            or hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() == source["sha256"]
        )
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


def _kind(run):
    actions = set(run.parameters) - {"response_length"}
    if actions in ({"search_query"}, {"system2_search_query"}):
        return "search"
    if actions and actions <= {"open", "click"}:
        return "open"
    return None


def freeze_plan(ledger, *, cycle, fund_codes, budget, cycle_path=None, preserve_cycle=False):
    """在账本锁内冻结调用者提供的周期身份与搜索、打开和补读预算。"""
    if type(preserve_cycle) is not bool:
        raise ValueError("invalid cycle preservation request")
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
    if preserve_cycle and cycle_source is None:
        raise ValueError("cycle source required for preservation")
    identity = {
        "cycle_source": cycle_source,
        "cycle": {**{k: cycle[k] for k in fields}, "fund_rules": cycle["fund_rules"]},
        "fund_codes": list(fund_codes),
        "budget": dict(budget),
    }
    with ledger.lock:
        now = _instant(ledger.clock())
        if not _sources_match(identity):
            raise ValueError("cycle or snapshot changed")
        if now > _instant(cycle["deadline"]):
            raise ValueError("cycle deadline passed")
        plans = ledger._read(_PLANS)
        # 原格式计划优先复用，避免给已开始采集的历史记录补造事前原件。
        legacy_id = _hash(identity)
        legacy = [p for p in plans if p.get("plan_id") == legacy_id]
        if legacy:
            return _read_plan(ledger, legacy_id)
        if preserve_cycle:
            marker = cycle.get("registry")
            if (
                not isinstance(marker, dict)
                or marker.get("schema") != "forward_cycle_registry_v2"
                or not isinstance(marker.get("cycle_id"), str)
            ):
                raise ValueError("v2 cycle registration required")
            _registered_cycle(ledger, cycle, marker["cycle_id"])
            archive_root = ledger.root.absolute() / _CYCLE_ARTIFACTS
            identity = {
                **identity,
                "schema": _HISTORY_SCHEMA,
                "cycle_archive": {
                    "root": str(archive_root),
                    "sha256": cycle_source["sha256"],
                    "cycle_id": marker["cycle_id"],
                },
            }
        plan_id = _hash(identity)
        existing = [p for p in plans if p.get("plan_id") == plan_id]
        if existing:
            prior = _read_plan(ledger, plan_id)
            if preserve_cycle:
                _sync_v2_plan(ledger, prior)
            return prior
        if any(
            p.get("cycle", {}).get("target_nav_date") == cycle["target_nav_date"] for p in plans
        ):
            raise ValueError("cycle plan already frozen")
        if preserve_cycle:
            with directories._pinned_root(ledger) as check:
                archive_root.mkdir(mode=0o700, exist_ok=True)
                if cycle_path.read_bytes() != cycle_bytes:
                    raise ValueError("cycle changed before preservation")
                if (
                    trusted_model_bytes.put_bytes(archive_root, cycle_bytes)
                    != cycle_source["sha256"]
                ):
                    raise ValueError("cycle archive identity mismatch")
                directories._sync_ledger_directory(SimpleNamespace(root=archive_root))
                check()
            if cycle_path.read_bytes() != cycle_bytes:
                raise ValueError("cycle changed during preservation")
        recorded = _instant(ledger.clock()) if preserve_cycle else now
        if recorded < now or recorded > _instant(cycle["deadline"]):
            raise ValueError("cycle handoff clock outside deadline")
        plan = dict(identity, plan_id=plan_id, recorded_at=recorded.isoformat())
        if preserve_cycle:
            plan["plan_record_sha256"] = _hash(plan)
        if not _sources_match(identity) or _instant(ledger.clock()) > _instant(cycle["deadline"]):
            raise ValueError("cycle or snapshot changed or deadline passed")
        ledger._append(_PLANS, plan)
        if preserve_cycle:
            _sync_v2_plan(ledger, plan)
            if not _sources_match(plan) or _instant(ledger.clock()) > _instant(cycle["deadline"]):
                raise ValueError("cycle changed or deadline passed during handoff synchronization")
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
