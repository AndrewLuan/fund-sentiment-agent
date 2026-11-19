"""归档暂定模拟案例的非 LLM 开发折评价。

research_provisional_trade_cases 从 provisional_trade_cases 获取固定版本及写后回执，
在周期锁、账本锁和账户数据库锁内核验案例身份；锁外调用现有 trade_training，
随后在同样的锁内检查账户和案例是否变化并追加研究结果。研究身份包含案例版本、
回执时间、分折参数、代码哈希与运行环境，重复有效结果复用；异常、部分完成和过期
结果保留为独立尝试。评价结果及逐折预测携带 provisional_simulated_ledger 标签，
来源、公司行为和独立时间沿用案例中的未知状态；结果用于开发，不自动发布模型或交易。
本模块复用 sklearn 训练与现有账本 JSONL 的同步追加；不取行情，不调用外部模型。
"""

import hashlib
import json
import os
import platform
import sys
import uuid
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

from . import (
    attitude,
    bosera_discovery,
    context_adjustment,
    daily_supervision,
    experiment,
    forward_cycle_registry,
    ledger,
    ledger_net_audit,
    live,
    lot_feedback,
    models,
    nav_snapshot_csv,
    paired_action_rules,
    paired_portfolio_protocol,
    paper,
    partial_nav_capture,
    provisional_trade_cases,
    sentiment,
    sentiment_advice_freeze,
    sentiment_forecast_intent,
    sentiment_input_registry,
    sentiment_timing_score,
    settlement_input_registry,
    trade_case_archive,
    trade_cases,
    trade_learning,
    trade_research,
    trade_success,
    trade_training,
    trusted_model_bytes,
    workflow_proof_audit,
    workflow_trade_audit,
)
from .paper import _instant

_NAME = "provisional_trade_research"
_QUALITY = "provisional_simulated_ledger"
_SCHEMA = "provisional_trade_research_v1"
_STATUSES = {"completed", "insufficient_data", "partial", "failed", "stale"}
_MODULES = (
    attitude,
    bosera_discovery,
    context_adjustment,
    daily_supervision,
    experiment,
    forward_cycle_registry,
    ledger,
    ledger_net_audit,
    live,
    lot_feedback,
    models,
    nav_snapshot_csv,
    paired_action_rules,
    paired_portfolio_protocol,
    paper,
    partial_nav_capture,
    provisional_trade_cases,
    sentiment,
    sentiment_advice_freeze,
    sentiment_forecast_intent,
    sentiment_input_registry,
    sentiment_timing_score,
    settlement_input_registry,
    trade_case_archive,
    trade_cases,
    trade_learning,
    trade_research,
    trade_success,
    trade_training,
    trusted_model_bytes,
    workflow_proof_audit,
    workflow_trade_audit,
)


def _canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _source_hash():
    digest = hashlib.sha256()
    for filename in [Path(module.__file__) for module in _MODULES] + [Path(__file__)]:
        raw = filename.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_LOADED_SOURCE_HASH = _source_hash()


def _environment():
    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "libraries": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "pydantic",
                "jsonlines",
                "filelock",
                "exchange-calendars",
            )
        },
    }


def _refs(case_output):
    if not isinstance(case_output, dict) or not isinstance(case_output.get("cases"), list):
        raise ValueError("invalid provisional case output")
    identities = set()
    refs = []
    for case in case_output["cases"]:
        key = (case["account_id"], case["buy_order_id"])
        if key in identities or key[0] != "sentiment" or case["label_quality"] != _QUALITY:
            raise ValueError("invalid provisional case identity or label quality")
        identities.add(key)
        body = {
            k: v
            for k, v in case.items()
            if k
            not in {
                "archive_event_id",
                "archive_content_sha256",
                "archive_receipt_observed_at",
            }
        }
        body["label_available_at"] = None
        if _digest(body) != case["archive_content_sha256"]:
            raise ValueError("provisional case content hash mismatch")
        receipt = _instant(case["archive_receipt_observed_at"])
        if case["status"] == "completed":
            if _instant(case["label_available_at"]) != receipt:
                raise ValueError("label availability does not match archive receipt")
        elif case["label_available_at"] is not None:
            raise ValueError("incomplete case has a label availability time")
        refs.append(
            {
                "account_id": key[0],
                "buy_order_id": key[1],
                "event_id": case["archive_event_id"],
                "content_sha256": case["archive_content_sha256"],
                "receipt_observed_at": receipt.isoformat(),
            }
        )
    return sorted(refs, key=lambda item: (item["account_id"], item["buy_order_id"]))


def _evaluation_status(result):
    if result.get("evaluation_mode") != "development_only":
        raise ValueError("invalid evaluation mode")
    if "error" in result:
        if not isinstance(result["error"], str) or not result["error"]:
            raise ValueError("invalid evaluation error")
        return "failed"
    if result["preparation_status"] not in {"ready", "insufficient_data"}:
        raise ValueError("invalid preparation status")
    candidate_states = [candidate["status"] for candidate in result["candidates"].values()]
    if any(state not in {"ok", "partial", "no_result"} for state in candidate_states):
        raise ValueError("invalid candidate status")
    baseline_status = result["baseline"]["status"]
    if baseline_status not in {"ok", "partial", "no_result"}:
        raise ValueError("invalid baseline status")
    if result["preparation_status"] == "insufficient_data":
        return "insufficient_data"
    if not candidate_states or all(value == "no_result" for value in candidate_states):
        return "failed"
    if any(value != "ok" for value in candidate_states) or baseline_status != "ok":
        return "partial"
    return "completed"


def _sync_research_archive(ledger_store):
    """同步结果文件与账本目录；中断后重试重新执行同步。"""
    with paired_portfolio_protocol._pinned_root(ledger_store) as check_root:
        check_root()
        with (ledger_store.root / f"{_NAME}.jsonl").open("rb") as handle:
            os.fsync(handle.fileno())
        paired_portfolio_protocol._sync_ledger_directory(ledger_store)
        check_root()


def _read_runs(ledger_store, run_id, now):
    attempts, ids, succeeded = {}, set(), set()
    last_recorded = {}
    selected = []
    for item in ledger_store._read(_NAME):
        try:
            expected_fields = {
                "schema",
                "run_id",
                "attempt",
                "event_id",
                "identity",
                "generated_at",
                "recorded_at",
                "status",
                "result",
                "result_sha256",
                "event_sha256",
            }
            if (
                not isinstance(item, dict)
                or set(item) != expected_fields
                or item["schema"] != _SCHEMA
            ):
                raise ValueError("invalid event fields")
            key = item["run_id"]
            generated, recorded = _instant(item["generated_at"]), _instant(item["recorded_at"])
            uuid.UUID(item["event_id"])
            result = item["result"]
            derived = _evaluation_status(result)
            invalidation = result.get("invalidation")
            if (
                item["event_id"] in ids
                or key != _digest(item["identity"])
                or item["result_sha256"] != _digest(result)
                or item["event_sha256"]
                != _digest({k: v for k, v in item.items() if k != "event_sha256"})
                or type(item["attempt"]) is not int
                or item["attempt"] != attempts.get(key, 0) + 1
                or item["status"] not in _STATUSES
                or (key in succeeded and item["status"] != "stale")
                or item["identity"]["protocol"]["label_quality"] != _QUALITY
                or not generated <= recorded <= now
                or (key in last_recorded and recorded < last_recorded[key])
                or result["label_quality"] != _QUALITY
                or result["scope"] != _QUALITY
                or result["formal_model_authorization"] is not False
                or result["case_input_manifest"]["label_quality"] != _QUALITY
                or result["case_input_manifest"]["case_events"] != item["identity"]["case_events"]
                or _instant(result["case_input_manifest"]["generated_at"]) > generated
                or (
                    "error" not in result
                    and result["input_sha256"] != result["case_input_manifest"]["input_sha256"]
                )
                or (
                    item["status"] != "stale"
                    and (invalidation is not None or item["status"] != derived)
                )
                or (
                    item["status"] == "stale"
                    and (not isinstance(invalidation, str) or not invalidation)
                )
            ):
                raise ValueError("invalid event identity, timing or status")
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid provisional research archive") from exc
        ids.add(item["event_id"])
        attempts[key] = item["attempt"]
        last_recorded[key] = recorded
        if item["status"] in {"completed", "insufficient_data"}:
            succeeded.add(key)
        elif item["status"] == "stale":
            succeeded.discard(key)
        if key == run_id:
            selected.append(item)
    return selected


def _label_result(result):
    """标记每个候选、基线及折外样本的监督质量。"""
    result["label_quality"] = _QUALITY
    result["scope"] = "provisional_simulated_ledger"
    result["formal_model_authorization"] = False
    for entry in [result.get("baseline", {}), *result.get("candidates", {}).values()]:
        entry["label_quality"] = _QUALITY
        for row in entry.get("oof", []):
            row["label_quality"] = _QUALITY
    for row in result.get("excluded", []):
        row["label_quality"] = _QUALITY
    return result


def research_provisional_trade_cases(session, *, n_splits=2, min_train_samples=4):
    """冻结暂定案例并评价候选；返回可重试的开发研究事件。"""
    if type(n_splits) is not int or n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if type(min_train_samples) is not int or min_train_samples < 2:
        raise ValueError("min_train_samples must be at least two")
    with session.lock, session.ledger.lock:
        _read_runs(session.ledger, None, _instant(session.clock()))
        source_hash = _source_hash()
        if source_hash != _LOADED_SOURCE_HASH:
            raise RuntimeError("research source changed; reload modules")
        environment = _environment()
        archived = provisional_trade_cases.archive_provisional_trade_cases(
            session, n_splits=n_splits, min_train_samples=min_train_samples
        )
        case_output = json.loads(_canonical(archived["case_output"]))
        refs = _refs(case_output)
        with provisional_trade_cases.verified_provisional_case_snapshot(session) as current:
            if refs != current:
                raise ValueError("provisional case versions changed before evaluation")
            identity = {
                "case_events": refs,
                "protocol": {
                    "evaluation_mode": "development_only",
                    "label_quality": _QUALITY,
                    "n_splits": n_splits,
                    "min_train_samples": min_train_samples,
                },
                "source_sha256": source_hash,
                "environment": environment,
            }
            run_id = _digest(identity)
            prior = _read_runs(session.ledger, run_id, _instant(session.clock()))
            if prior and prior[-1]["status"] in {"completed", "insufficient_data"}:
                _sync_research_archive(session.ledger)
                return {**prior[-1], "created": False}
            started_after_attempt = len(prior)
            manifest = {
                "generated_at": case_output["generated_at"],
                "case_events": refs,
                "input_sha256": _digest(case_output),
                "label_quality": _QUALITY,
            }
            started = _instant(session.clock())
            if started < _instant(case_output["generated_at"]):
                raise ValueError("research clock precedes case generation")

    # 各折模型只读取固定输入；账户与账本的项目锁在拟合期间释放。
    try:
        result = trade_training.evaluate_trade_candidates(
            case_output, n_splits=n_splits, min_train_samples=min_train_samples
        )
        if result["evaluation_mode"] != "development_only":
            raise ValueError("unexpected evaluation mode")
        if result["input_sha256"] != manifest["input_sha256"]:
            raise ValueError("evaluation input hash mismatch")
        status = _evaluation_status(result)
    except Exception as exc:
        status = "failed"
        result = {"evaluation_mode": "development_only", "error": f"{type(exc).__name__}: {exc}"}
    result = _label_result(result)
    result["case_input_manifest"] = manifest

    def finish(*, invalidation=None):
        nonlocal result, status
        prior = _read_runs(session.ledger, run_id, _instant(session.clock()))
        concurrent_stale = next(
            (item for item in prior[started_after_attempt:] if item["status"] == "stale"), None
        )
        if concurrent_stale is not None:
            _sync_research_archive(session.ledger)
            return {**concurrent_stale, "created": False}
        if (
            invalidation is None
            and prior
            and prior[-1]["status"] in {"completed", "insufficient_data"}
        ):
            _sync_research_archive(session.ledger)
            return {**prior[-1], "created": False}
        if invalidation is not None:
            status = "stale"
            result = {**result, "invalidation": invalidation}
        recorded = _instant(session.clock())
        if recorded < started or (prior and recorded < _instant(prior[-1]["recorded_at"])):
            raise ValueError("research clock moved backwards")
        item = {
            "schema": _SCHEMA,
            "run_id": run_id,
            "attempt": len(prior) + 1,
            "event_id": uuid.uuid4().hex,
            "identity": identity,
            "generated_at": started.isoformat(),
            "recorded_at": recorded.isoformat(),
            "status": status,
            "result": result,
            "result_sha256": _digest(result),
        }
        item["event_sha256"] = _digest(item)
        session.ledger._append(_NAME, item)
        _sync_research_archive(session.ledger)
        return {**item, "created": True}

    with session.lock, session.ledger.lock, ExitStack() as stack:
        invalidation = None
        try:
            if _source_hash() != source_hash or _environment() != environment:
                raise ValueError("research source or environment changed during evaluation")
            current = stack.enter_context(
                provisional_trade_cases.verified_provisional_case_snapshot(session)
            )
            if current != refs:
                raise ValueError("provisional case versions changed during evaluation")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            invalidation = f"{type(exc).__name__}: {exc}"
        return finish(invalidation=invalidation)
