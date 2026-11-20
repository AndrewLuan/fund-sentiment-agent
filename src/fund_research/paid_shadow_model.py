# 功能概述：为已冻结到账研究选择拟合并登记独立的本机 sklearn 候选。
# 主要职责：publish_model 校验选择、截止、目标和案例后拟合并保存内容寻址字节；
# read_model 只读检查选择关联、模型元数据和文件哈希，不反序列化模型。
# 代码库关系：复用 paid_shadow_selection、paid_shadow_freeze、现有特征与 sklearn 管线、
# trusted_model_bytes 和 local_event_proofs；未来验证及模型加载由独立流程完成。
# 输入输出与副作用：仅写本机模型文件和 Ledger；失败、中断和依赖冲突保持未知。
# 历史完成、独立时钟、来源真实性及主账户策略授权保持未知或关闭。

import hashlib
import io
from datetime import timedelta
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from . import attitude, experiment, shadow_trade_training, trade_learning, trusted_model_bytes
from . import local_event_proofs as proofs
from . import paid_shadow_freeze as freeze
from . import paid_shadow_model_features_v1 as feature_v1
from . import paid_shadow_selection as selection
from . import paired_portfolio_protocol as directories
from . import shadow_horizon_semantic_compile as semantic_compile
from .paper import _instant

_EVENTS = ("paid_shadow_models", "paid_shadow_model_observations", "paid_shadow_model_finals")
_UNCERTAIN = set()
_FEATURE_PROJECT = feature_v1.project
_FEATURE_PROJECT_CODE = feature_v1.project.__code__
_FEATURE_PATH = Path(__file__).with_name("paid_shadow_model_features_v1.py")
_FEATURE_SOURCE = hashlib.sha256(_FEATURE_PATH.read_bytes()).hexdigest()
_FEATURE_INSPECT = semantic_compile.inspect_functions
_FEATURE_INSPECT_CODE = _FEATURE_INSPECT.__code__


def _feature_verifier():
    """核对固定版本特征投影的当前源码与加载函数。"""
    raw = _FEATURE_PATH.read_bytes()
    if (
        Path(feature_v1.__file__).resolve() != _FEATURE_PATH.resolve()
        or hashlib.sha256(raw).hexdigest() != _FEATURE_SOURCE
        or feature_v1.project is not _FEATURE_PROJECT
        or feature_v1.project.__code__ is not _FEATURE_PROJECT_CODE
        or semantic_compile.inspect_functions is not _FEATURE_INSPECT
        or semantic_compile.inspect_functions.__code__ is not _FEATURE_INSPECT_CODE
    ):
        raise ValueError("model_feature_verifier_unavailable")
    semantic = _FEATURE_INSPECT(raw, _FEATURE_PATH, feature_v1, ("project",))
    return {
        "version": "paid_shadow_model_features_v1",
        "source_sha256": _FEATURE_SOURCE,
        "functions": semantic,
    }


def _source():
    paths = {
        "publisher": Path(__file__),
        "numeric": Path(experiment.__file__),
        "text": Path(attitude.__file__),
        "features": Path(trade_learning.__file__),
        "model_bytes": Path(trusted_model_bytes.__file__),
    }
    return {
        "files": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "environment": shadow_trade_training._environment(),
        "loaded_runtime_equivalence": "unknown",
    }


def _result(status, **values):
    return {
        "status": status,
        **values,
        "formal_model_authorization": False,
        "future_validation": "not_established",
        "main_strategy_promotion": "not_established",
        "independent_time_authentication": "unknown",
        "cross_process_completion_authentication": "unknown",
        "completion_durability_authentication": "unknown",
    }


def _fit(candidate, samples):
    """复用现有模型管线并返回特征声明和序列化字节。"""
    labels = [sample["label"] for sample in samples]
    if set(labels) != {0, 1}:
        raise ValueError("both_training_classes_required")
    features = trade_learning.candidate_feature_values(samples, candidate)
    if candidate == "numeric_logistic":
        model = experiment._pipeline("logistic")
        training = pd.DataFrame(features)
    elif candidate == "char_tfidf_logistic":
        model = attitude.build_candidate(candidate)
        training = features
    else:
        raise ValueError("unsupported_candidate")
    model.fit(training, labels)
    if type(model) is not Pipeline or [int(value) for value in model.classes_] != [0, 1]:
        raise ValueError("invalid_fitted_pipeline")
    stream = io.BytesIO()
    joblib.dump(model, stream, compress=3)
    return features, stream.getvalue()


_LOADED_FIT = _fit
_LOADED_FIT_CODE = _fit.__code__
_LOADED_FEATURES = trade_learning.candidate_feature_values
_LOADED_NUMERIC = experiment._pipeline
_LOADED_TEXT = attitude.build_candidate
_LOADED_FEATURES_CODE = _LOADED_FEATURES.__code__
_LOADED_NUMERIC_CODE = _LOADED_NUMERIC.__code__
_LOADED_TEXT_CODE = _LOADED_TEXT.__code__
_LOADED_DUMP = joblib.dump


def _fit_integrity(candidate):
    """检查本次加载的拟合入口及候选工厂在登记期间保持一致。"""
    if (
        _fit is not _LOADED_FIT
        or _fit.__code__ is not _LOADED_FIT_CODE
        or trade_learning.candidate_feature_values is not _LOADED_FEATURES
        or _LOADED_FEATURES.__code__ is not _LOADED_FEATURES_CODE
        or joblib.dump is not _LOADED_DUMP
        or candidate == "numeric_logistic"
        and (
            experiment._pipeline is not _LOADED_NUMERIC
            or _LOADED_NUMERIC.__code__ is not _LOADED_NUMERIC_CODE
        )
        or candidate == "char_tfidf_logistic"
        and (
            attitude.build_candidate is not _LOADED_TEXT
            or _LOADED_TEXT.__code__ is not _LOADED_TEXT_CODE
        )
    ):
        raise ValueError("model_fit_bindings_changed")


def _dependencies(session, selection_id):
    chosen = selection.read_selection(session, selection_id)
    if chosen.get("status") != "locally_recorded":
        raise ValueError("selection_unavailable")
    choice_identity = chosen["event"]["identity"]
    plan = freeze.read_plan(session, choice_identity["plan_id"])
    evaluated = freeze.read_evaluation(session, choice_identity["evaluation_id"])
    if (
        plan.get("status") != "locally_recorded"
        or evaluated.get("status") != "locally_recorded"
        or plan["event"]["event_sha256"] != choice_identity["plan_event_sha256"]
        or evaluated["event"]["event_sha256"] != choice_identity["evaluation_event_sha256"]
    ):
        raise ValueError("model_dependencies_unavailable")
    return chosen, plan, evaluated


def _read(session, model_id):
    now = _instant(session.clock())
    events, observations, finals = proofs._records(session.ledger, now, *_EVENTS)
    matches = [event for event in events.values() if event["record_id"] == model_id]
    if not matches:
        return _result("waiting", reason="model_unavailable")
    if len(matches) != 1:
        raise ValueError("model_identity_ambiguous")
    event = matches[0]
    if (str(session.ledger.root.resolve()), event["identity"]["selection_id"]) in _UNCERTAIN:
        return _result("unknown", reason="model_write_uncertain", event=event)
    event_id = event["event_id"]
    sync = [
        row
        for row in session.ledger._read(_EVENTS[2] + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if event_id not in observations or event_id not in finals or len(sync) != 1:
        return _result("unknown", reason="model_completion_unavailable", event=event)
    return _result(
        "locally_recorded",
        model_id=model_id,
        event=event,
        observation=observations[event_id],
        final=finals[event_id],
        sync_observation=sync[0],
    )


def read_model(session, model_id):
    """只读核对登记模型的本机元数据及字节哈希。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            result = _read(session, model_id)
            if result["status"] != "locally_recorded":
                return result
            identity = result["event"]["identity"]
            chosen, plan, evaluated = _dependencies(session, identity["selection_id"])
            choice = chosen["event"]["identity"]["choice"]
            spec = plan["event"]["identity"]["plan"]
            evaluation = evaluated["event"]["identity"]["evaluation"]
            if (
                identity["selection_event_sha256"] != chosen["event"]["event_sha256"]
                or identity["evaluation_event_sha256"] != evaluated["event"]["event_sha256"]
                or identity["candidate"] != choice["selected"]
                or identity["candidate"] == "baseline"
                or identity["target"] != spec["target"]
                or identity["fund_code"] != spec["action"]
                or identity["target_date"] != spec["training_cutoff"]
                or identity["input_sha256"] != evaluation["input_sha256"]
                or identity["case_ids"] != [row["case_id"] for row in evaluation["samples"]]
                or identity["features_sha256"] != directories._digest(identity["features"])
                or identity.get("feature_verifier") != _feature_verifier()
                or identity["features"]
                != feature_v1.project(identity["candidate"], evaluation["samples"])
                or not _instant(spec["training_cutoff"])
                < _instant(chosen["sync_observation"]["observed_at"])
                < _instant(identity["training_started_at"])
                <= _instant(identity["training_finished_at"])
                <= _instant(identity["decision"]["observed_at"])
            ):
                raise ValueError("model_binding_or_time_invalid")
            trusted_model_bytes.read_bytes(
                session.root / "paid-shadow-models", identity["model_sha256"]
            )
            check()
            return result
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result(
            "unknown", reason="model_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def publish_model(session, *, selection_id, candidate, target, write_budget_seconds=600):
    """仅拟合已经选中的非基线候选，重复调用只复核既有模型。"""
    if type(write_budget_seconds) is not int or not 1 <= write_budget_seconds <= 86400:
        raise ValueError("invalid model write budget")
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_EVENTS)
            matches = [
                event
                for event in events.values()
                if event["identity"].get("selection_id") == selection_id
            ]
            if matches:
                if (
                    len(matches) != 1
                    or matches[0]["identity"]["candidate"] != candidate
                    or matches[0]["identity"]["target"] != target
                ):
                    return _result("unknown", reason="model_identity_conflict")
                return read_model(session, matches[0]["record_id"])
            chosen, plan, evaluated = _dependencies(session, selection_id)
            choice = chosen["event"]["identity"]["choice"]
            spec = plan["event"]["identity"]["plan"]
            evaluation = evaluated["event"]["identity"]["evaluation"]
            if (
                candidate == "baseline"
                or candidate != choice["selected"]
                or choice["candidates"].get(candidate, {}).get("status") != "eligible"
            ):
                return _result("waiting", reason="selected_candidate_unavailable")
            if target != spec["target"] or evaluation["target"] != target:
                return _result("unknown", reason="model_target_mismatch")
            if (
                choice["source_overlap_status"] != "checked_known_urls"
                or evaluation["source_overlap_status"] != "checked_known_urls"
                or any(
                    row.get("source_overlap_status") != "checked_known_urls"
                    for row in evaluation["samples"]
                )
            ):
                return _result("unknown", reason="source_overlap_unknown")
            started = _instant(session.clock())
            if (
                not _instant(spec["training_cutoff"])
                < _instant(chosen["sync_observation"]["observed_at"])
                < started
            ):
                return _result("waiting", reason="training_start_before_selection")
            samples = evaluation["samples"]
            if any(
                _instant(row["label_available_at"]) >= _instant(spec["training_cutoff"])
                or _instant(row["feature_projection_observed_at"])
                >= _instant(spec["training_cutoff"])
                for row in samples
            ):
                raise ValueError("training_inputs_after_cutoff")
            _fit_integrity(candidate)
            source = _source()
            feature_verifier = _feature_verifier()
            features, data = _fit(candidate, samples)
            finished = _instant(session.clock())
            _fit_integrity(candidate)
            if finished < started or _source() != source or _feature_verifier() != feature_verifier:
                raise ValueError("training_clock_or_source_changed")
            if features != feature_v1.project(candidate, samples):
                raise ValueError("model_feature_projection_changed")
            model_root = session.root / "paid-shadow-models"
            model_root.mkdir(mode=0o700, exist_ok=True)
            if model_root.is_symlink():
                raise ValueError("model_directory_symlink_rejected")
            model_sha = trusted_model_bytes.put_bytes(model_root, data)
            if trusted_model_bytes.read_bytes(model_root, model_sha) != data:
                raise ValueError("model_bytes_changed")
            observed = _instant(session.clock())
            deadline = observed + timedelta(seconds=write_budget_seconds)
            identity = {
                "policy_id": selection_id,
                "fund_code": spec["action"],
                "target_date": spec["training_cutoff"],
                "decision": {"observed_at": observed.isoformat(), "deadline": deadline.isoformat()},
                "selection_id": selection_id,
                "selection_event_sha256": chosen["event"]["event_sha256"],
                "evaluation_event_sha256": evaluated["event"]["event_sha256"],
                "candidate": candidate,
                "target": target,
                "input_sha256": evaluation["input_sha256"],
                "case_ids": [row["case_id"] for row in samples],
                "features": features,
                "features_sha256": directories._digest(features),
                "feature_verifier": feature_verifier,
                "training_started_at": started.isoformat(),
                "training_finished_at": finished.isoformat(),
                "model_sha256": model_sha,
                "source": source,
            }

            def validate():
                check()
                _fit_integrity(candidate)
                if (
                    _source() != source
                    or _feature_verifier() != feature_verifier
                    or selection.read_selection(session, selection_id).get("event")
                    != chosen["event"]
                    or freeze.read_evaluation(
                        session, chosen["event"]["identity"]["evaluation_id"]
                    ).get("event")
                    != evaluated["event"]
                    or trusted_model_bytes.read_bytes(model_root, model_sha) != data
                ):
                    raise ValueError("model_dependencies_changed")

            key = (str(session.ledger.root.resolve()), selection_id)
            _UNCERTAIN.add(key)
            saved = proofs._save(session, *_EVENTS, identity, deadline, check, validate)
            if saved["status"] != "observed":
                return _result("unknown", reason="model_write_incomplete", event=saved.get("event"))
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded",
                model_id=saved["event"]["record_id"],
                event=saved["event"],
                sync_observation=saved["final_sync_observation"],
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result(
            "unknown", reason="model_publish_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
