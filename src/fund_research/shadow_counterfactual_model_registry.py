"""登记固定期限共同影子净利目标的暂定本地 sklearn 模型。

复核完整开发评价、模型源码、输入及选择策略后，以全部合格样本拟合选中候选。
复用内容寻址模型字节和 Ledger 写后回执，账户事务内重验归档案例与净值。
未完成观察的旧事件保留 unknown；模型身份独立于主账户收益模型与交易权限。
publish_counterfactual_model 的全部状态均显示完成凭证持久化和独立时钟的未知
边界，以及未获正式模型授权；训练快照为本机观察，非协作写入并非原子隔离。
"""

import hashlib
import io
import json
import uuid
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from . import attitude, experiment, trade_learning, trusted_model_bytes
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_trade_cases as cases
from . import shadow_counterfactual_archive as archive
from . import shadow_counterfactual_training as training
from .paper import _instant

_EVENTS = "shadow_counterfactual_model_events"
_RECEIPTS = "shadow_counterfactual_model_receipts"
_CONFIRMATIONS = "shadow_counterfactual_model_confirmations"
_COMPLETIONS = "shadow_counterfactual_model_completions"
_UNCERTAINTIES = "shadow_counterfactual_model_uncertainties"


def _result(status, **details):
    """统一输出本机观察、持久化与模型授权边界。"""
    return {
        "status": status,
        **details,
        "completion_durability_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "formal_model_authorization": False,
        "training_snapshot_observation_scope": "local_observation_non_atomic",
    }


def _source_identity():
    return {
        "registry": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_bytes": hashlib.sha256(Path(trusted_model_bytes.__file__).read_bytes()).hexdigest(),
        "runtime": training._runtime_identity(),
    }


_LOADED_SOURCE = _source_identity()


def _records(ledger, now):
    events, receipts, confirmations, completions, models = {}, {}, {}, {}, set()
    for item in ledger._read(_EVENTS):
        identity = item["identity"]
        uuid.UUID(item["event_id"])
        if (
            item["schema"] != "shadow_counterfactual_model_v1"
            or item["event_id"] in events
            or item["model_id"] in models
            or item["model_id"] != directories._digest(identity)
            or item["event_sha256"]
            != directories._digest({k: v for k, v in item.items() if k != "event_sha256"})
            or identity["target"] != training._TARGET
            or identity["label_quality"] != training._QUALITY
            or identity["formal_model_authorization"] is not False
            or identity["evaluation_sha256"] != directories._digest(item["evaluation"])
            or item["evaluation"]["selected"] != identity["candidate"]
            or identity["model_sha256"] != item["model_sha256"]
            or _instant(identity["training_cutoff"]) > _instant(item["recorded_at"])
            or _instant(item["recorded_at"]) > now
        ):
            raise ValueError("invalid fixed-horizon model event")
        events[item["event_id"]] = item
        models.add(item["model_id"])
    for name, target, prefix in (
        (_RECEIPTS, receipts, "receipt"),
        (_CONFIRMATIONS, confirmations, "confirmation"),
    ):
        for item in ledger._read(name):
            event = events[item["event_id"]]
            if (
                item["event_id"] in target
                or item["event_sha256"] != event["event_sha256"]
                or item[f"{prefix}_sha256"]
                != directories._digest({k: v for k, v in item.items() if k != f"{prefix}_sha256"})
                or not _instant(event["recorded_at"]) <= _instant(item["observed_at"]) <= now
            ):
                raise ValueError("invalid fixed-horizon model observation")
            if prefix == "confirmation":
                receipt = receipts[item["event_id"]]
                if item["receipt_sha256"] != receipt["receipt_sha256"] or _instant(
                    item["observed_at"]
                ) < _instant(receipt["observed_at"]):
                    raise ValueError("invalid fixed-horizon model confirmation")
            target[item["event_id"]] = item
    for item in ledger._read(_COMPLETIONS):
        event = events[item["event_id"]]
        confirmation = confirmations[item["event_id"]]
        if (
            set(item)
            != {
                "event_id",
                "event_sha256",
                "confirmation_sha256",
                "model_sha256",
                "input_sha256",
                "observed_at",
                "completion_sha256",
            }
            or item["event_id"] in completions
            or item["event_sha256"] != event["event_sha256"]
            or item["confirmation_sha256"] != confirmation["confirmation_sha256"]
            or item["model_sha256"] != event["model_sha256"]
            or item["input_sha256"] != event["identity"]["input_sha256"]
            or item["completion_sha256"]
            != directories._digest({k: v for k, v in item.items() if k != "completion_sha256"})
            or not _instant(confirmation["observed_at"]) <= _instant(item["observed_at"]) <= now
        ):
            raise ValueError("invalid fixed-horizon model completion")
        completions[item["event_id"]] = item
    uncertain = set()
    for item in ledger._read(_UNCERTAINTIES):
        event = events[item["event_id"]]
        if item["event_sha256"] != event["event_sha256"] or item[
            "uncertainty_sha256"
        ] != directories._digest({k: v for k, v in item.items() if k != "uncertainty_sha256"}):
            raise ValueError("invalid fixed-horizon uncertainty record")
        uncertain.add(item["event_id"])
    return events, receipts, confirmations, completions, uncertain


@contextmanager
def _reserve_training(session, evaluation):
    """锁定每一案例账户，复验归档事件、回执、净值与完整库快照。"""
    now = _instant(session.clock())
    latest, receipts, confirmations = archive._records(session.ledger, now)
    by_id = {row["event_id"]: row for row in latest.values()}
    with ExitStack() as stack:
        stack.enter_context(cases._reserve_account(session))
        checks, selected = [], []
        scene_events, _, bindings, _, _ = archive.scenarios._read(session.ledger, now)
        for ref in evaluation["samples"]:
            event = by_id[ref["case_id"]]
            receipt = receipts[event["event_id"]]
            confirmation = confirmations[event["event_id"]]
            if (
                event["case_sha256"] != ref["case_sha256"]
                or receipt["receipt_sha256"] != ref["receipt_sha256"]
                or confirmation["confirmation_sha256"] != ref["confirmation_sha256"]
                or _instant(confirmation["confirmed_at"]) >= _instant(evaluation["training_cutoff"])
            ):
                raise ValueError("training case changed before registration")
            scene = scene_events[event["case"]["scenario_key"]]
            binding = bindings[event["case"]["scenario_key"]]
            if scene["event_sha256"] != event["case"]["scenario_event_sha256"]:
                raise ValueError("counterfactual scenario binding changed")
            path = session.root / "shadow-counterfactual" / f"{scene['scenario_id']}.sqlite3"
            db, check_db = stack.enter_context(
                archive.scenarios._bound_database(path, binding, write=True)
            )
            checks.append((db, check_db, scene["scenario_id"], event["case"]))
            archive._verify_sources(session, event["case"])
            selected.append(event)

        def check():
            for db, callback, scenario_id, case in checks:
                callback()
                row = db.execute("SELECT state FROM accounts WHERE id=?", (scenario_id,)).fetchone()
                if (
                    row is None
                    or directories._digest(json.loads(row[0])) != case["state_sha256"]
                    or archive.audit._store_fingerprint(db, scenario_id) != case["store_sha256"]
                ):
                    raise ValueError("counterfactual training store changed")
            for event in selected:
                archive._verify_sources(session, event["case"])

        check()
        yield check
        check()


def _fit(evaluation):
    candidate = evaluation["selected"]
    rows = evaluation["samples"]
    features = trade_learning.candidate_feature_values(rows, candidate)
    if candidate == "numeric_logistic":
        model = experiment._pipeline("logistic")
        features = pd.DataFrame(features)
    elif candidate == "char_tfidf_logistic":
        model = attitude.build_candidate(candidate)
    else:
        raise ValueError("unsupported fixed-horizon candidate")
    model.fit(features, [row["label"] for row in rows])
    if type(model) is not Pipeline or [int(x) for x in model.classes_] != [0, 1]:
        raise ValueError("invalid fitted pipeline")
    stream = io.BytesIO()
    joblib.dump(model, stream, compress=3)
    return stream.getvalue()


def publish_counterfactual_model(
    session, *, evaluation, policy, plan_id, training_cutoff, n_splits=2, min_train_samples=4
):
    """校验冻结开发评价，登记独立固定期限模型及实际写后观察。"""
    evaluation, policy = deepcopy(evaluation), deepcopy(policy)
    source = _source_identity()
    if source != _LOADED_SOURCE:
        return _result("unknown", reason="publisher_source_changed")
    current = training.evaluate_counterfactual_candidates(
        session,
        plan_id=plan_id,
        training_cutoff=training_cutoff,
        policy=policy,
        n_splits=n_splits,
        min_train_samples=min_train_samples,
    )
    if current != evaluation:
        return _result("unknown", reason="evaluation_changed")
    candidate = current.get("selected")
    if (
        current.get("status") != "completed"
        or candidate == "baseline"
        or current.get("candidates", {}).get(candidate, {}).get("status") != "eligible"
    ):
        return _result("waiting", reason="eligible_candidate_unavailable")
    if current["label_target"] != training._TARGET or current["label_quality"] != training._QUALITY:
        raise ValueError("fixed-horizon target mismatch")
    data = _fit(current)
    model_sha = hashlib.sha256(data).hexdigest()
    identity = {
        "plan_id": plan_id,
        "training_cutoff": current["training_cutoff"],
        "input_sha256": current["input_sha256"],
        "evaluation_sha256": directories._digest(current),
        "candidate": candidate,
        "model_sha256": model_sha,
        "source_identity": source,
        "target": training._TARGET,
        "label_quality": training._QUALITY,
        "formal_model_authorization": False,
    }
    model_id = directories._digest(identity)
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check_root:
        now = _instant(session.clock())
        check = training.evaluate_counterfactual_candidates(
            session,
            plan_id=plan_id,
            training_cutoff=training_cutoff,
            policy=policy,
            n_splits=n_splits,
            min_train_samples=min_train_samples,
        )
        if check != current or _source_identity() != source:
            return _result("unknown", reason="training_input_or_source_changed")
        with _reserve_training(session, current) as check_training:
            events, receipts, confirmations, completions, uncertain = _records(session.ledger, now)
            existing = next(
                (event for event in events.values() if event["model_id"] == model_id), None
            )
            root = session.root / "shadow-counterfactual-models"
            if existing is not None:
                if trusted_model_bytes.read_bytes(root, model_sha) != data:
                    raise ValueError("model bytes changed")
                receipt, confirmation = (
                    receipts.get(existing["event_id"]),
                    confirmations.get(existing["event_id"]),
                )
                completion = completions.get(existing["event_id"])
                return _result(
                    "confirmed"
                    if receipt
                    and confirmation
                    and completion
                    and existing["event_id"] not in uncertain
                    else "unknown",
                    event=existing,
                    receipt=receipt,
                    confirmation=confirmation,
                    completion=completion,
                    created=False,
                )
            root.mkdir(mode=0o700, exist_ok=True)
            if root.is_symlink():
                raise ValueError("model directory symlink rejected")
            model_root = SimpleNamespace(root=root)
            with directories._pinned_root(model_root) as check_model:
                if (
                    trusted_model_bytes.put_bytes(root, data) != model_sha
                    or trusted_model_bytes.read_bytes(root, model_sha) != data
                ):
                    raise ValueError("model publication hash mismatch")
                check_root()
                check_model()
                check_training()
                if _source_identity() != source:
                    return _result("unknown", reason="source_changed_before_event")
                recorded = _instant(session.clock())
                if recorded < now:
                    raise ValueError("registration clock moved backwards")
                event = {
                    "schema": "shadow_counterfactual_model_v1",
                    "model_id": model_id,
                    "event_id": str(uuid.uuid4()),
                    "identity": identity,
                    "evaluation": current,
                    "model_sha256": model_sha,
                    "recorded_at": recorded.isoformat(),
                }
                event["event_sha256"] = directories._digest(event)
                session.ledger._append(_EVENTS, event)
                registry._sync(session.ledger, _EVENTS, check_root)
                check_model()
                check_training()
                if _source_identity() != source:
                    return _result("unknown", reason="source_changed_after_event")
                observed = _instant(session.clock())
                if observed < recorded:
                    raise ValueError("receipt clock moved backwards")
                receipt = {
                    "event_id": event["event_id"],
                    "event_sha256": event["event_sha256"],
                    "observed_at": observed.isoformat(),
                }
                receipt["receipt_sha256"] = directories._digest(receipt)
                session.ledger._append(_RECEIPTS, receipt)
                registry._sync(session.ledger, _RECEIPTS, check_root)
                check_model()
                check_training()
                if _source_identity() != source:
                    return _result("unknown", reason="source_changed_after_receipt")
                confirmed = _instant(session.clock())
                if confirmed < observed:
                    raise ValueError("confirmation clock moved backwards")
                confirmation = {
                    "event_id": event["event_id"],
                    "event_sha256": event["event_sha256"],
                    "receipt_sha256": receipt["receipt_sha256"],
                    "observed_at": confirmed.isoformat(),
                }
                confirmation["confirmation_sha256"] = directories._digest(confirmation)
                try:
                    session.ledger._append(_CONFIRMATIONS, confirmation)
                    registry._sync(session.ledger, _CONFIRMATIONS, check_root)
                    check_model()
                    check_training()
                    if (
                        _source_identity() != source
                        or trusted_model_bytes.read_bytes(root, model_sha) != data
                    ):
                        raise ValueError("source or model changed after confirmation")
                    checked_at = _instant(session.clock())
                    current_records = _records(session.ledger, checked_at)
                    if (
                        current_records[0].get(event["event_id"]) != event
                        or current_records[1].get(event["event_id"]) != receipt
                        or current_records[2].get(event["event_id"]) != confirmation
                        or event["event_id"] in current_records[3]
                        or event["event_id"] in current_records[4]
                    ):
                        raise ValueError("confirmation evidence changed before completion")
                    check_training()
                    check_model()
                    if (
                        _source_identity() != source
                        or trusted_model_bytes.read_bytes(root, model_sha) != data
                    ):
                        raise ValueError("dependencies changed before completion")
                    completed_at = _instant(session.clock())
                    if completed_at < checked_at:
                        raise ValueError("completion clock moved backwards")
                    completion = {
                        "event_id": event["event_id"],
                        "event_sha256": event["event_sha256"],
                        "confirmation_sha256": confirmation["confirmation_sha256"],
                        "model_sha256": model_sha,
                        "input_sha256": current["input_sha256"],
                        "observed_at": completed_at.isoformat(),
                    }
                    completion["completion_sha256"] = directories._digest(completion)
                    session.ledger._append(_COMPLETIONS, completion)
                    registry._sync(session.ledger, _COMPLETIONS, check_root)
                    check_model()
                    check_training()
                    if (
                        _source_identity() != source
                        or trusted_model_bytes.read_bytes(root, model_sha) != data
                    ):
                        raise ValueError("source or model changed after completion")
                except Exception:
                    uncertainty = {
                        "event_id": event["event_id"],
                        "event_sha256": event["event_sha256"],
                    }
                    uncertainty["uncertainty_sha256"] = directories._digest(uncertainty)
                    session.ledger._append(_UNCERTAINTIES, uncertainty)
                    registry._sync(session.ledger, _UNCERTAINTIES, check_root)
                    raise
                return _result(
                    "confirmed",
                    event=event,
                    receipt=receipt,
                    confirmation=confirmation,
                    completion=completion,
                    created=True,
                )
