"""拟合并登记本机暂定模拟收益候选模型。

publish_provisional_candidate 复用暂定候选选择、trade_candidate_fit 的 sklearn
Pipeline 和 trusted_model_bytes 的内容寻址文件发布；模型、研究版本、训练案例及
写后回执、选择策略和训练截止共同形成固定身份。拟合和序列化在锁外执行，登记前
在周期锁、账本锁和账户保留锁内重验训练输入，先同步模型与登记，再追加写后回执。
inspect_provisional_candidate 复核已登记模型字节及实际用于训练的案例；新增案例可
继续出现，原训练案例修订时返回明确状态，历史模型与记录保持原样。未来收益信号
可在已持有账户写保留锁时传入内部保留路径，复用该锁并核验其与账户路径一致。
两入口均只针对
本地模拟账户；结果是暂定开发模型，目标是已结清非零买入批次最终净盈利概率，
恢复和检查会同步模型目录及其父目录，并在检查末尾复核模型内容、源码和环境。
不产生预测、模拟订单或策略切换。受控本地工作区与 Ledger 是可信边界。
"""

import hashlib
import io
import json
import os
import re
import uuid
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import joblib
from sklearn.pipeline import Pipeline

from . import (
    paired_portfolio_protocol as directories,
)
from . import (
    provisional_candidate_selection as selection,
)
from . import (
    provisional_trade_cases as cases,
)
from . import (
    provisional_trade_research as research,
)
from . import (
    trade_candidate_fit,
    trade_learning,
    trade_model_publish,
    trusted_model_bytes,
)
from .paper import _instant

_NAME = "provisional_model_registry"
_RECEIPTS = "provisional_model_registry_receipts"
_SCHEMA = "provisional_model_registry_v1"
_RECEIPT_SCHEMA = "provisional_model_receipt_v1"
_QUALITY = "provisional_simulated_ledger"
_TARGET = "positive_final_net_profit_among_completed_nonzero_cases"


def _source_hash():
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(selection.__file__),
        Path(trade_candidate_fit.__file__),
        Path(trade_model_publish.__file__),
        Path(trusted_model_bytes.__file__),
        Path(directories.__file__),
        root / "uv.lock",
        root / "pyproject.toml",
    ):
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    digest.update(research._source_hash().encode())
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def _sync_ledger(ledger, name):
    """同步已存在的事件文件和目录，重试时重新执行。"""
    with directories._pinned_root(ledger) as check:
        check()
        with (ledger.root / f"{name}.jsonl").open("rb") as handle:
            os.fsync(handle.fileno())
        directories._sync_ledger_directory(ledger)
        check()


def _sync_model_directory(root):
    """固定模型目录身份，同步目录及其全部父目录。"""
    model_dir = SimpleNamespace(root=root)
    with directories._pinned_root(model_dir) as check:
        check()
        directories._sync_ledger_directory(model_dir)
        check()


def _records(ledger, now):
    """检查全部登记及回执的身份、哈希、唯一性和本机时间。"""
    entries = ledger._read(_NAME)
    by_event, models = {}, set()
    for item in entries:
        try:
            if set(item) != {
                "schema",
                "model_id",
                "event_id",
                "identity",
                "manifest",
                "manifest_sha256",
                "model_sha256",
                "recorded_at",
                "event_sha256",
            }:
                raise ValueError("model event fields invalid")
            identity, manifest = item["identity"], item["manifest"]
            uuid.UUID(item["event_id"])
            uuid.UUID(identity["research_event_id"])
            refs = identity["training_case_refs"]
            manifest_keys = [(x["account_id"], x["buy_order_id"]) for x in manifest["cases"]]
            ref_keys = [(x["account_id"], x["buy_order_id"]) for x in refs]
            selection.trade_candidate_selection.plan_candidate(
                {}, identity["selection_policy"], {}, []
            )
            ref_index = {(row["account_id"], row["buy_order_id"]): row for row in refs}
            for ref in refs:
                uuid.UUID(ref["event_id"])
            if (
                item["schema"] != _SCHEMA
                or set(identity)
                != {
                    "research_run_id",
                    "research_event_id",
                    "research_attempt",
                    "candidate",
                    "selection_policy",
                    "policy_sha256",
                    "selector_sha256",
                    "publisher_sha256",
                    "environment",
                    "training_cutoff",
                    "training_case_refs",
                    "manifest_sha256",
                    "model_sha256",
                    "label_quality",
                    "probability_target",
                    "formal_model_authorization",
                }
                or set(manifest)
                != {
                    "evaluation_mode",
                    "status",
                    "candidate",
                    "cutoff",
                    "input_sha256",
                    "split_sha256",
                    "feature_sha256",
                    "target",
                    "classes",
                    "cases",
                    "excluded",
                }
                or item["event_id"] in by_event
                or item["model_id"] in models
                or research._digest(identity) != item["model_id"]
                or research._digest(manifest) != item["manifest_sha256"]
                or identity["manifest_sha256"] != item["manifest_sha256"]
                or identity["model_sha256"] != item["model_sha256"]
                or item["event_sha256"]
                != research._digest({k: v for k, v in item.items() if k != "event_sha256"})
                or identity["label_quality"] != _QUALITY
                or identity["probability_target"] != _TARGET
                or identity["formal_model_authorization"] is not False
                or manifest["target"] != _TARGET
                or manifest["candidate"] != identity["candidate"]
                or manifest["status"] != "provisional"
                or manifest["evaluation_mode"] != "development_only"
                or manifest["classes"] != [0, 1]
                or any(type(value) is not int for value in manifest["classes"])
                or identity["candidate"] not in {"numeric_logistic", "char_tfidf_logistic"}
                or identity["candidate"] not in identity["selection_policy"]["candidate_order"]
                or type(identity["research_attempt"]) is not int
                or identity["research_attempt"] < 1
                or not isinstance(identity["environment"], dict)
                or set(identity["environment"]) != {"research", "publisher"}
                or any(
                    not isinstance(value, dict) or not value
                    for value in identity["environment"].values()
                )
                or not isinstance(manifest["excluded"], list)
                or any(
                    not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                    for value in (
                        item["model_id"],
                        item["model_sha256"],
                        item["manifest_sha256"],
                        identity["research_run_id"],
                        identity["policy_sha256"],
                        identity["selector_sha256"],
                        identity["publisher_sha256"],
                        manifest["input_sha256"],
                        manifest["split_sha256"],
                        manifest["feature_sha256"],
                    )
                )
                or research._digest(identity["selection_policy"]) != identity["policy_sha256"]
                or manifest["cutoff"] != identity["training_cutoff"]
                or not _instant(manifest["cutoff"]) <= _instant(item["recorded_at"]) <= now
                or len(manifest_keys) != len(set(manifest_keys))
                or len(ref_keys) != len(set(ref_keys))
                or len({row["event_id"] for row in refs}) != len(refs)
                or not refs
                or set(manifest_keys) != set(ref_keys)
                or any(
                    key[0] != "sentiment"
                    or not isinstance(key[1], str)
                    or not key[1].strip()
                    or key[1] != key[1].strip()
                    for key in ref_keys
                )
                or any(
                    set(row)
                    != {
                        "account_id",
                        "buy_order_id",
                        "target_nav_date",
                        "label",
                        "label_available_at",
                    }
                    or type(row["label"]) is not int
                    or row["label"] not in (0, 1)
                    or date.fromisoformat(row["target_nav_date"]).isoformat()
                    != row["target_nav_date"]
                    or _instant(row["label_available_at"]) > _instant(manifest["cutoff"])
                    or _instant(row["label_available_at"])
                    != _instant(
                        ref_index[(row["account_id"], row["buy_order_id"])]["receipt_observed_at"]
                    )
                    for row in manifest["cases"]
                )
                or any(
                    set(row)
                    != {
                        "account_id",
                        "buy_order_id",
                        "event_id",
                        "content_sha256",
                        "receipt_observed_at",
                        "workflow_identity",
                    }
                    or not isinstance(row["workflow_identity"], dict)
                    or not isinstance(row["content_sha256"], str)
                    or re.fullmatch(r"[0-9a-f]{64}", row["content_sha256"]) is None
                    for row in refs
                )
            ):
                raise ValueError("model event identity invalid")
            by_event[item["event_id"]] = item
            models.add(item["model_id"])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid provisional model registry") from exc
    receipts, seen_ids = {}, set()
    for receipt in ledger._read(_RECEIPTS):
        try:
            if set(receipt) != {
                "schema",
                "receipt_id",
                "model_event_id",
                "model_id",
                "event_sha256",
                "manifest_sha256",
                "model_sha256",
                "observed_at",
                "receipt_sha256",
            }:
                raise ValueError("receipt fields invalid")
            event = by_event[receipt["model_event_id"]]
            uuid.UUID(receipt["receipt_id"])
            if (
                receipt["schema"] != _RECEIPT_SCHEMA
                or receipt["receipt_id"] in seen_ids
                or receipt["model_event_id"] in receipts
                or receipt["model_id"] != event["model_id"]
                or receipt["event_sha256"] != event["event_sha256"]
                or receipt["model_sha256"] != event["model_sha256"]
                or receipt["manifest_sha256"] != event["manifest_sha256"]
                or receipt["receipt_sha256"]
                != research._digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                or not _instant(event["recorded_at"]) <= _instant(receipt["observed_at"]) <= now
            ):
                raise ValueError("model receipt identity invalid")
            receipts[receipt["model_event_id"]] = receipt
            seen_ids.add(receipt["receipt_id"])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid provisional model receipt") from exc
    return entries, receipts


def _training_refs(run, payload, manifest):
    """关联实际拟合案例与原始版本、写后回执和买卖 workflow。"""
    refs = {(r["account_id"], r["buy_order_id"]): r for r in run["identity"]["case_events"]}
    current = {(c["account_id"], c["buy_order_id"]): c for c in payload["cases"]}
    result = []
    for row in manifest["cases"]:
        key = (row["account_id"], row["buy_order_id"])
        ref, case = refs[key], current[key]
        if (
            case["label_quality"] != _QUALITY
            or case["status"] != "completed"
            or not isinstance(case.get("workflow_identity"), dict)
            or case["label_available_at"] != ref["receipt_observed_at"]
            or _instant(row["label_available_at"]) != _instant(ref["receipt_observed_at"])
            or _instant(row["label_available_at"]) > _instant(manifest["cutoff"])
        ):
            raise ValueError("training case identity invalid")
        result.append({**ref, "workflow_identity": case["workflow_identity"]})
    return sorted(result, key=lambda item: (item["account_id"], item["buy_order_id"]))


def publish_provisional_candidate(session, run_id, policy):
    """拟合选中候选并原子登记；成功时返回持久化回执或明确时序未知。"""
    policy = json.loads(json.dumps(policy, ensure_ascii=False, allow_nan=False))
    plan = selection.plan_provisional_candidate(session, run_id, policy)
    if plan["selected"] == "baseline" or not plan.get("research_event_id"):
        raise ValueError("candidate unavailable: " + "; ".join(plan["reasons"]))
    source = _source_hash()
    environment = {
        "research": research._environment(),
        "publisher": trade_model_publish._environment(),
    }
    if source != _LOADED_SOURCE:
        raise ValueError("model publisher source changed")
    with session.lock, session.ledger.lock:
        run, payload, checked = selection._freeze(session, run_id)
        if (
            run["event_id"] != plan["research_event_id"]
            or run["attempt"] != plan["research_attempt"]
        ):
            raise ValueError("research changed after candidate selection")
        protocol = run["identity"]["protocol"]
        cutoff = _instant(run["recorded_at"])
    model, manifest = trade_candidate_fit.fit_candidate(
        payload,
        candidate=plan["selected"],
        cutoff=cutoff,
        n_splits=protocol["n_splits"],
        min_train_samples=protocol["min_train_samples"],
    )
    if type(model) is not Pipeline or list(model.classes_) != [0, 1]:
        raise ValueError("invalid fitted pipeline")
    stream = io.BytesIO()
    joblib.dump(model, stream, compress=3)
    data = stream.getvalue()
    model_sha = hashlib.sha256(data).hexdigest()
    refs = _training_refs(run, payload, manifest)
    prepared = trade_learning.prepare_trade_learning(
        payload, n_splits=protocol["n_splits"], min_train_samples=protocol["min_train_samples"]
    )
    if (
        prepared["status"] != "ready"
        or manifest["input_sha256"] != prepared["input_sha256"]
        or manifest["split_sha256"] != prepared["split_sha256"]
        or manifest["feature_sha256"]
        != trade_model_publish._feature_hash(prepared["samples"], plan["selected"])
    ):
        raise ValueError("fitted manifest does not match research input")
    identity = {
        "research_run_id": run_id,
        "research_event_id": run["event_id"],
        "research_attempt": run["attempt"],
        "candidate": plan["selected"],
        "selection_policy": policy,
        "policy_sha256": research._digest(policy),
        "selector_sha256": plan["selector_sha256"],
        "publisher_sha256": source,
        "environment": environment,
        "training_cutoff": manifest["cutoff"],
        "training_case_refs": refs,
        "manifest_sha256": research._digest(manifest),
        "model_sha256": model_sha,
        "label_quality": _QUALITY,
        "probability_target": _TARGET,
        "formal_model_authorization": False,
    }
    model_id = research._digest(identity)

    def check_sources():
        if _source_hash() != source or environment != {
            "research": research._environment(),
            "publisher": trade_model_publish._environment(),
        }:
            raise ValueError("model source or environment changed during publication")

    with session.lock, session.ledger.lock:
        current, current_payload, current_at = selection._freeze(session, run_id)
        if (
            current != run
            or current_payload != payload
            or current_at < checked
            or _source_hash() != source
            or environment
            != {
                "research": research._environment(),
                "publisher": trade_model_publish._environment(),
            }
        ):
            raise ValueError("research or environment changed during fitting")
        with cases.verified_provisional_case_snapshot(session) as current_refs:
            if current_refs != run["identity"]["case_events"]:
                raise ValueError("training cases changed before registration")
            now = _instant(session.clock())
            entries, receipts = _records(session.ledger, now)
            existing = next((item for item in entries if item["model_id"] == model_id), None)
            model_root = session.root / "provisional-trade-models"
            if existing:
                _sync_ledger(session.ledger, _NAME)
                _sync_model_directory(model_root)
                if trusted_model_bytes.read_bytes(model_root, model_sha) != data:
                    raise ValueError("registered model bytes changed")
                receipt = receipts.get(existing["event_id"])
                if receipt:
                    _sync_ledger(session.ledger, _RECEIPTS)
                check_sources()
                if _instant(session.clock()) < now:
                    raise ValueError("model retry clock moved backwards")
                return {
                    **existing,
                    "durability_receipt": receipt,
                    "timing_status": "recorded" if receipt else "unknown",
                    "created": False,
                }
            model_root.mkdir(mode=0o700, exist_ok=True)
            model_dir = SimpleNamespace(root=model_root)
            with (
                directories._pinned_root(session.ledger) as check_ledger,
                directories._pinned_root(model_dir) as check_model,
            ):
                check_ledger()
                check_model()
                if trusted_model_bytes.put_bytes(model_root, data) != model_sha:
                    raise ValueError("model publication hash mismatch")
                if trusted_model_bytes.read_bytes(model_root, model_sha) != data:
                    raise ValueError("model published bytes mismatch")
                directories._sync_ledger_directory(model_dir)
                check_model()
                check_sources()
                recorded = _instant(session.clock())
                if recorded < now or recorded < cutoff:
                    raise ValueError("model registration clock moved backwards")
                item = {
                    "schema": _SCHEMA,
                    "model_id": model_id,
                    "event_id": uuid.uuid4().hex,
                    "identity": identity,
                    "manifest": manifest,
                    "manifest_sha256": research._digest(manifest),
                    "model_sha256": model_sha,
                    "recorded_at": recorded.isoformat(),
                }
                item["event_sha256"] = research._digest(item)
                check_ledger()
                session.ledger._append(_NAME, item)
                _sync_ledger(session.ledger, _NAME)
                check_model()
                check_sources()
                observed = _instant(session.clock())
                if observed < recorded:
                    raise ValueError("model observation clock moved backwards")
                receipt = {
                    "schema": _RECEIPT_SCHEMA,
                    "receipt_id": uuid.uuid4().hex,
                    "model_event_id": item["event_id"],
                    "model_id": model_id,
                    "event_sha256": item["event_sha256"],
                    "manifest_sha256": item["manifest_sha256"],
                    "model_sha256": model_sha,
                    "observed_at": observed.isoformat(),
                }
                receipt["receipt_sha256"] = research._digest(receipt)
                session.ledger._append(_RECEIPTS, receipt)
                _sync_ledger(session.ledger, _RECEIPTS)
                check_ledger()
                check_model()
                check_sources()
                if _instant(session.clock()) < observed:
                    raise ValueError("model receipt clock moved backwards")
                return {
                    **item,
                    "durability_receipt": receipt,
                    "timing_status": "recorded",
                    "created": True,
                }


def inspect_provisional_candidate(session, model_id, *, _reserved_account=None):
    """只读检查模型和训练案例；新增案例保留，原训练案例变化时明确标记。"""
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        entries, receipts = _records(session.ledger, now)
        matching = [item for item in entries if item["model_id"] == model_id]
        if len(matching) != 1:
            raise ValueError("provisional model unavailable")
        item = matching[0]
        _sync_ledger(session.ledger, _NAME)
        receipt = receipts.get(item["event_id"])
        if receipt:
            _sync_ledger(session.ledger, _RECEIPTS)
        model_root = session.root / "provisional-trade-models"
        _sync_model_directory(model_root)
        data = trusted_model_bytes.read_bytes(model_root, item["model_sha256"])
        if hashlib.sha256(data).hexdigest() != item["model_sha256"]:
            raise ValueError("model bytes changed")
        source_compatible = _source_hash() == _LOADED_SOURCE == item["identity"][
            "publisher_sha256"
        ] and item["identity"]["environment"] == {
            "research": research._environment(),
            "publisher": trade_model_publish._environment(),
        }
        if _reserved_account is not None and Path(_reserved_account).resolve(strict=True) != Path(
            session.paper.path
        ).resolve(strict=True):
            raise ValueError("reserved account identity mismatch")
        reservation = (
            cases._reserve_account(session)
            if _reserved_account is None
            else nullcontext(_reserved_account)
        )
        with reservation as path:
            built = cases._build_reserved(session, path)
            latest, observations = cases._validated_archive(
                session.ledger, _instant(session.clock())
            )
            if observations:
                with directories._pinned_root(session.ledger) as check:
                    cases._sync_receipts(session.ledger, check)
            current = {(case["account_id"], case["buy_order_id"]): case for case in built["cases"]}
            changed = []
            for ref in item["identity"]["training_case_refs"]:
                key = (ref["account_id"], ref["buy_order_id"])
                case, event = current.get(key), latest.get(key)
                proof = observations.get(ref["event_id"])
                if (
                    case is None
                    or event is None
                    or event["event_id"] != ref["event_id"]
                    or event["content_sha256"] != ref["content_sha256"]
                    or research._digest(case) != ref["content_sha256"]
                    or proof is None
                    or proof["observed_at"] != ref["receipt_observed_at"]
                    or case.get("workflow_identity") != ref["workflow_identity"]
                ):
                    changed.append({"account_id": key[0], "buy_order_id": key[1]})
            if _instant(session.clock()) < now:
                raise ValueError("model inspection clock moved backwards")
            if trusted_model_bytes.read_bytes(model_root, item["model_sha256"]) != data:
                raise ValueError("model bytes changed during inspection")
            _sync_model_directory(model_root)
            source_compatible = source_compatible and (
                _source_hash() == _LOADED_SOURCE == item["identity"]["publisher_sha256"]
                and item["identity"]["environment"]
                == {
                    "research": research._environment(),
                    "publisher": trade_model_publish._environment(),
                }
            )
            if _instant(session.clock()) < now:
                raise ValueError("model inspection clock moved backwards")
            return {
                "model_id": model_id,
                "status": "training_case_changed"
                if changed
                else "source_changed"
                if not source_compatible
                else "available"
                if receipt
                else "timing_unknown",
                "training_cases_changed": changed,
                "model_event_id": item["event_id"],
                "label_quality": _QUALITY,
                "probability_target": _TARGET,
                "formal_model_authorization": False,
                "timing_status": "recorded" if receipt else "unknown",
            }
