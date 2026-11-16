"""将内部拟合的开发候选注册到受控内容寻址目录和 Ledger。

publish_live_candidate 自行调用 fit_live_candidate；拟合和 joblib 字节序列化在锁外，
再在周期锁及 Ledger 锁中重验研究、案例、选择、训练清单和源码。文件先通过
trusted_model_bytes 发布，随后追加 committed Ledger 事件；中断时孤儿保留。
同一冻结训练身份重复提交复用注册。模块不加载外来模型、不反序列化或执行推理，
本地工作区及 Ledger 必须由调用者控制；开发模型不代表未来评价或策略采用。
回执记录模型文件及登记同步返回后的时钟上界，不认证来源或回执自身持久化时间。
登记缺回执时保留原事件并拒绝可信加载；本入口不补造回执或为同身份创建新版本。
"""

import hashlib
import io
import json
import platform
import re
import uuid
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import joblib
from sklearn.pipeline import Pipeline

from . import (
    paired_portfolio_protocol,
    trade_candidate_fit_live,
    trade_candidate_live,
    trade_candidate_selection,
    trade_learning,
    trade_research,
    trusted_model_bytes,
)
from .paper import _instant

_NAME = "trade_model_registry"
_RECEIPTS = "trade_model_registry_receipts"


def _read_receipts(ledger, records, now):
    """核验模型持久化上界；旧登记缺回执保持可读。"""
    targets = {item["event_id"]: item for item in records}
    found, ids = {}, set()
    for receipt in ledger._read(_RECEIPTS):
        try:
            target = targets[receipt["model_event_id"]]
            observed = _instant(receipt["observed_at"])
            if (
                receipt["receipt_id"] in ids
                or receipt["model_event_id"] in found
                or receipt["model_id"] != target["model_id"]
                or receipt["event_sha256"] != trade_research._digest(target)
                or receipt["model_sha256"] != target["model_sha256"]
                or receipt["manifest_sha256"] != target["manifest_sha256"]
                or receipt["durability"] != "model_and_registry_fsync_pinned_v1"
                or receipt["receipt_sha256"]
                != trade_research._digest(
                    {k: v for k, v in receipt.items() if k != "receipt_sha256"}
                )
                or not _instant(target["recorded_at"]) <= observed <= now
            ):
                raise ValueError("invalid model durability receipt")
            uuid.UUID(receipt["receipt_id"])
            ids.add(receipt["receipt_id"])
            found[receipt["model_event_id"]] = receipt
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid model durability receipt") from exc
    return found


def _publisher_hash():
    digest = hashlib.sha256()
    project_root = Path(__file__).resolve().parents[2]
    for path in (
        Path(__file__),
        Path(trusted_model_bytes.__file__),
        Path(paired_portfolio_protocol.__file__),
        project_root / "uv.lock",
        project_root / "pyproject.toml",
    ):
        raw = path.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_LOADED_PUBLISHER_SHA256 = _publisher_hash()


def _environment():
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        sklearn=version("scikit-learn"),
        numpy=version("numpy"),
        scipy=version("scipy"),
        joblib=version("joblib"),
        pandas=version("pandas"),
    )


def _feature_hash(samples, candidate):
    features = trade_learning.candidate_feature_values(samples, candidate)
    return trade_research._digest(features)


def _validate_registry_item(item, now):
    """核对已登记事件的结构、训练身份及原始时序。"""
    try:
        identity, manifest = item["identity"], item["manifest"]
        uuid.UUID(item["event_id"])
        if (
            item["status"] != "committed"
            or not re.fullmatch(r"[0-9a-f]{64}", item["model_sha256"])
            or identity["model_sha256"] != item["model_sha256"]
            or trade_research._digest(identity) != item["model_id"]
            or trade_research._digest(manifest) != item["manifest_sha256"]
        ):
            raise ValueError("invalid model registry")
        for key in ("candidate", "input_sha256", "split_sha256", "feature_sha256"):
            if manifest[key] != identity[key]:
                raise ValueError("registry identity and manifest mismatch")
        for key in (
            "policy_sha256",
            "fit_source_sha256",
            "publisher_sha256",
            "input_sha256",
            "split_sha256",
            "feature_sha256",
            "dependency_lock_sha256",
        ):
            if not isinstance(identity[key], str) or not re.fullmatch(
                r"[0-9a-f]{64}", identity[key]
            ):
                raise ValueError("invalid registry hash")
        if (
            not isinstance(identity["research_run_id"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", identity["research_run_id"])
            or not isinstance(identity["research_event_id"], str)
            or not identity["research_event_id"]
            or type(identity["research_attempt"]) is not int
            or identity["research_attempt"] < 1
            or not isinstance(identity["environment"], dict)
            or any(
                not isinstance(identity["environment"].get(k), str)
                or not identity["environment"][k]
                for k in ("python", "platform", "sklearn", "numpy", "scipy", "joblib", "pandas")
            )
            or manifest["evaluation_mode"] != "development_only"
            or manifest["status"] != "provisional"
            or manifest["target"] != "positive_final_net_profit_among_completed_nonzero_cases"
            or manifest["classes"] != [0, 1]
        ):
            raise ValueError("invalid registry metadata")
        cutoff, recorded = _instant(manifest["cutoff"]), _instant(item["recorded_at"])
        if (
            cutoff > recorded
            or recorded > now
            or any(_instant(row["label_available_at"]) > cutoff for row in manifest["cases"])
        ):
            raise ValueError("invalid registry timestamps")
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("invalid model registry") from exc


def publish_live_candidate(live_session, run_id, policy):
    """拟合内部候选、重新认证并追加可信本地模型登记。"""
    policy = json.loads(trade_research._canonical(policy))
    publisher = _publisher_hash()
    if publisher != _LOADED_PUBLISHER_SHA256:
        raise ValueError("publisher source changed")
    environment = _environment()
    fitted = trade_candidate_fit_live.fit_live_candidate(live_session, run_id, policy)
    if fitted.get("status") != "provisional" or fitted.get("model") is None:
        raise ValueError("candidate fitting unavailable: " + "; ".join(fitted.get("reasons", [])))
    model, manifest = fitted["model"], fitted["manifest"]
    if not isinstance(model, Pipeline) or list(model.classes_) != [0, 1]:
        raise ValueError("invalid fitted pipeline")
    stream = io.BytesIO()
    joblib.dump(model, stream, compress=3)
    data = stream.getvalue()
    model_sha = hashlib.sha256(data).hexdigest()
    # 序列化结束后重新持锁；任何变化均不能登记模型。
    with live_session.lock:
        with live_session.ledger.lock:
            if (
                _publisher_hash() != publisher
                or _environment() != environment
                or trade_candidate_fit_live._fit_source_hash() != fitted["fit_source_sha256"]
                or fitted["fit_source_sha256"] != trade_candidate_fit_live._LOADED_FIT_SHA256
            ):
                raise ValueError("publication or fitting source changed")
            run, events, payload, checked = trade_candidate_live._freeze(live_session, run_id)
            plan = trade_candidate_selection.plan_candidate(run, policy, payload, events)
            if (
                run["event_id"] != fitted["research_event_id"]
                or run["attempt"] != fitted["research_attempt"]
                or plan["selected"] != fitted["selected"]
                or plan["selected"] == "baseline"
                or checked < _instant(fitted["checked_at"])
            ):
                raise ValueError("research selection changed")
            protocol = run["identity"]["protocol"]
            prepared = trade_learning.prepare_trade_learning(
                payload,
                n_splits=protocol["n_splits"],
                min_train_samples=protocol["min_train_samples"],
            )
            cases = [
                dict(
                    account_id=r["account_id"],
                    buy_order_id=r["buy_order_id"],
                    target_nav_date=r["target_nav_date"],
                    label=r["label"],
                    label_available_at=r["label_available_at"],
                )
                for r in prepared["samples"]
            ]
            expected = dict(
                evaluation_mode="development_only",
                status="provisional",
                candidate=plan["selected"],
                cutoff=fitted["started_at"],
                input_sha256=prepared["input_sha256"],
                split_sha256=prepared["split_sha256"],
                feature_sha256=_feature_hash(prepared["samples"], plan["selected"]),
                target="positive_final_net_profit_among_completed_nonzero_cases",
                classes=[0, 1],
                cases=cases,
                excluded=prepared["excluded"],
            )
            if prepared["status"] != "ready" or manifest != expected:
                raise ValueError("training manifest mismatch")
            identity = dict(
                model_sha256=model_sha,
                research_run_id=run_id,
                research_event_id=run["event_id"],
                research_attempt=run["attempt"],
                policy_sha256=trade_research._digest(policy),
                candidate=plan["selected"],
                fit_source_sha256=fitted["fit_source_sha256"],
                publisher_sha256=publisher,
                input_sha256=manifest["input_sha256"],
                split_sha256=manifest["split_sha256"],
                feature_sha256=manifest["feature_sha256"],
                environment=environment,
                dependency_lock_sha256=hashlib.sha256(
                    (Path(__file__).resolve().parents[2] / "uv.lock").read_bytes()
                ).hexdigest(),
            )
            model_id = trade_research._digest(identity)
            records = live_session.ledger._read(_NAME)
            seen = set()
            event_ids = set()
            matching = None
            for item in records:
                _validate_registry_item(item, checked)
                if (
                    item["model_id"] in seen
                    or item["event_id"] in event_ids
                    or item.get("status") != "committed"
                    or trade_research._digest(item["identity"]) != item["model_id"]
                    or trade_research._digest(item["manifest"]) != item["manifest_sha256"]
                ):
                    raise ValueError("invalid model registry")
                seen.add(item["model_id"])
                event_ids.add(item["event_id"])
                if item["model_id"] == model_id:
                    matching = item
            if matching is not None:
                original_expected = dict(expected, cutoff=matching["manifest"]["cutoff"])
                if matching["manifest"] != original_expected or _instant(
                    matching["manifest"]["cutoff"]
                ) < _instant(payload["generated_at"]):
                    raise ValueError("registered training manifest mismatch")
                model_dir = SimpleNamespace(root=live_session.root / "trade-models")
                with (
                    paired_portfolio_protocol._pinned_root(live_session.ledger) as check_ledger,
                    paired_portfolio_protocol._pinned_root(model_dir) as check_model,
                ):
                    if (
                        matching["model_sha256"] != model_sha
                        or trusted_model_bytes.read_bytes(model_dir.root, model_sha) != data
                    ):
                        raise ValueError("registered model bytes mismatch")
                    receipts = _read_receipts(live_session.ledger, records, checked)
                    check_ledger()
                    check_model()
                    now_retry = _instant(live_session.clock())
                    current_records = live_session.ledger._read(_NAME)
                    current_receipts = _read_receipts(
                        live_session.ledger, current_records, now_retry
                    )
                    if (
                        now_retry < checked
                        or current_records != records
                        or current_receipts != receipts
                        or _publisher_hash() != publisher
                        or _environment() != environment
                    ):
                        raise ValueError("registered model changed during retry")
                    check_ledger()
                    check_model()
                    return dict(
                        matching,
                        durability_receipt=receipts.get(matching["event_id"]),
                        timing_status=(
                            "verified" if matching["event_id"] in receipts else "timing_unverified"
                        ),
                        created=False,
                    )
            if _environment() != environment or _publisher_hash() != publisher:
                raise ValueError("publication environment or source changed")
            root = live_session.root / "trade-models"
            root.mkdir(mode=0o700, exist_ok=True)
            model_dir = SimpleNamespace(root=root)
            with (
                paired_portfolio_protocol._pinned_root(live_session.ledger) as check_ledger,
                paired_portfolio_protocol._pinned_root(model_dir) as check_model,
            ):
                published = trusted_model_bytes.put_bytes(root, data)
                check_model()
                if (
                    published != model_sha
                    or trusted_model_bytes.read_bytes(root, model_sha) != data
                ):
                    raise ValueError("published model hash mismatch")
                paired_portfolio_protocol._sync_ledger_directory(model_dir)
                check_model()
                recorded = _instant(live_session.clock())
                if recorded < checked:
                    raise ValueError("publication clock moved backwards")
                item = dict(
                    model_id=model_id,
                    event_id=uuid.uuid4().hex,
                    status="committed",
                    identity=identity,
                    model_sha256=model_sha,
                    manifest=manifest,
                    manifest_sha256=trade_research._digest(manifest),
                    recorded_at=recorded.isoformat(),
                )
                check_ledger()
                live_session.ledger._append(_NAME, item)
                check_ledger()
                paired_portfolio_protocol._sync_ledger_directory(live_session.ledger)
                check_ledger()
                check_model()
                observed = _instant(live_session.clock())
                if observed < recorded:
                    raise ValueError("publication clock moved backwards after persistence")
                receipt = dict(
                    receipt_id=uuid.uuid4().hex,
                    model_event_id=item["event_id"],
                    model_id=model_id,
                    event_sha256=trade_research._digest(item),
                    model_sha256=model_sha,
                    manifest_sha256=item["manifest_sha256"],
                    observed_at=observed.isoformat(),
                    durability="model_and_registry_fsync_pinned_v1",
                )
                receipt["receipt_sha256"] = trade_research._digest(receipt)
                live_session.ledger._append(_RECEIPTS, receipt)
                check_ledger()
                final = _instant(live_session.clock())
                if final < observed:
                    raise ValueError("publication clock moved backwards after receipt")
                current_records = live_session.ledger._read(_NAME)
                verified = _read_receipts(live_session.ledger, current_records, final)
                check_ledger()
                check_model()
                if (
                    item not in current_records
                    or verified.get(item["event_id"]) != receipt
                    or trusted_model_bytes.read_bytes(root, model_sha) != data
                ):
                    raise ValueError("model publication changed")
                if _instant(live_session.clock()) < final:
                    raise ValueError("publication clock moved backwards after verification")
                check_ledger()
                check_model()
                return dict(item, durability_receipt=receipt, created=True)
