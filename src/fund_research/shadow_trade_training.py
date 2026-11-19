"""对固定动作与观察期限的影子价格效果执行独立开发折评价。

evaluate_prepared_shadow_candidates 接收调用方提供的影子准备结果，重算输入指纹和
逐折 purge 计划，检查动作、期限、案例身份、标签符号及回执时间；然后复用现有
sklearn 候选、日期等权频率基线与指标。其输入真实性由调用方负责。
evaluate_shadow_candidates 调用 shadow_trade_learning 取得本机已归档案例与回执，
锁外拟合后重新准备数据并比较输入、分折、方法及环境；变化时标记 stale。
环境身份包含数值训练库及案例解析、文件锁、序列化等关键运行依赖的实际版本。
买入持仓价格效果与卖出相对持有的价格效果分别评价，模型结果、预测行和排除项
保留暂定影子质量与期限，不计入主账户完成交易胜率。数据不足正常返回；单个候选
无正文或拟合失败时保留逐折原因。输出为开发评价，不登记模型、生成信号或取行情。
"""

import hashlib
import math
import platform
import re
import sqlite3
import sys
from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from . import (
    attitude,
    experiment,
    shadow_learning_cases,
    shadow_trade_learning,
    trade_learning,
    workflow_proof_audit,
)
from .paper import _instant

_QUALITY = "provisional_shadow_price"


def _source_hash():
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(shadow_trade_learning.__file__),
        Path(trade_learning.__file__),
        Path(experiment.__file__),
        Path(attitude.__file__),
        Path(workflow_proof_audit.__file__),
    ):
        raw = path.read_bytes()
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
                "exchange-calendars",
                "pydantic",
                "jsonlines",
                "filelock",
                "joblib",
            )
        },
    }


def _validate_prepared(prepared):
    """校验固定目标、样本身份与逐折清除计划，不认证调用方账本。"""
    if not isinstance(prepared, dict) or prepared.get("schema") != "shadow_trade_learning_v1":
        raise ValueError("invalid shadow preparation schema")
    protocol = prepared.get("protocol")
    samples, excluded, folds = (
        prepared.get("samples"),
        prepared.get("excluded"),
        prepared.get("folds"),
    )
    if not isinstance(protocol, dict) or not all(
        isinstance(x, list) for x in (samples, excluded, folds)
    ):
        raise ValueError("invalid shadow preparation")
    action = protocol.get("action")
    horizon, n_splits, minimum = (
        protocol.get("horizon_open_sessions"),
        protocol.get("n_splits"),
        protocol.get("min_train_samples"),
    )
    if (
        action not in shadow_trade_learning._TARGETS
        or type(horizon) is not int
        or not 1 <= horizon <= 250
        or type(n_splits) is not int
        or n_splits < 2
        or type(minimum) is not int
        or minimum < 2
        or protocol.get("probability_target") != shadow_trade_learning._TARGETS[action]
        or protocol.get("label_quality") != _QUALITY
        or protocol.get("sample_type") != "shadow_hypothesis"
        or protocol.get("included_in_account_win_rate") is not False
    ):
        raise ValueError("invalid shadow evaluation protocol")
    if prepared.get("input_sha256") != shadow_trade_learning._digest(
        {"protocol": protocol, "samples": samples, "excluded": excluded}
    ) or prepared.get("split_sha256") != shadow_trade_learning._digest(
        {"protocol": protocol, "folds": folds}
    ):
        raise ValueError("shadow preparation fingerprint mismatch")
    generated = _instant(prepared["generated_at"])
    scenarios, case_ids = set(), set()
    metric = (
        shadow_learning_cases._BUY_METRIC if action == "buy" else shadow_learning_cases._SELL_METRIC
    )
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("invalid shadow sample")
        scenario, valuation = sample.get("scenario_id"), sample.get("valuation_date")
        if (
            not isinstance(scenario, str)
            or not scenario.strip()
            or scenario != scenario.strip()
            or scenario in scenarios
            or not isinstance(valuation, str)
            or date.fromisoformat(valuation).isoformat() != valuation
            or sample.get("case_id") != f"{scenario}:{valuation}"
            or sample["case_id"] in case_ids
        ):
            raise ValueError("duplicate or invalid shadow identity")
        scenarios.add(scenario)
        case_ids.add(sample["case_id"])
        try:
            start = date.fromisoformat(sample["holding_start"])
            end = date.fromisoformat(sample["holding_end"])
            cutoff = _instant(sample["information_cutoff"])
            available = _instant(sample["label_available_at"])
            if not isinstance(sample["metric_exact"], str):
                raise ValueError("shadow exact amount must be a string")
            exact = Decimal(sample["metric_exact"])
            features = sample["features"]
            probability = features["p_up"]
            evidence = features["evidence"]
            if (
                start.isoformat() != sample["target_nav_date"]
                or end.isoformat() != valuation
                or end <= start
                or not cutoff < available <= generated
                or available != _instant(sample["archive_receipt_observed_at"])
                or not exact.is_finite()
                or exact == 0
                or type(sample["label"]) is not int
                or sample["label"] != int(exact > 0)
                or sample["metric"] != metric
                or sample["label_quality"] != _QUALITY
                or sample["sample_type"] != "shadow_hypothesis"
                or sample["included_in_account_win_rate"] is not False
                or not isinstance(sample["fund_code"], str)
                or not re.fullmatch(r"[0-9]{6}", sample["fund_code"])
                or not isinstance(sample["archive_event_id"], str)
                or not sample["archive_event_id"]
                or not re.fullmatch(r"[0-9a-f]{64}", sample["archive_content_sha256"])
                or not re.fullmatch(r"[0-9a-f]{64}", sample["proof_sha256"])
                or isinstance(probability, bool)
                or not isinstance(probability, (float, int))
                or not math.isfinite(probability)
                or not 0 <= probability <= 1
                or not isinstance(evidence, list)
                or any(not isinstance(item.get("content"), str) for item in evidence)
            ):
                raise ValueError("shadow sample content or timing mismatch")
            for key in ("prediction_ids", "evidence_ids", "source_urls"):
                values = sample[key]
                if (
                    not isinstance(values, list)
                    or len(values) != len(set(values))
                    or any(not isinstance(value, str) or not value for value in values)
                ):
                    raise ValueError("invalid shadow dependency identity")
        except (KeyError, TypeError, ArithmeticError, InvalidOperation, AttributeError) as exc:
            raise ValueError("invalid shadow sample fields") from exc
    expected_folds, reasons = shadow_trade_learning._temporal_folds(samples, n_splits, minimum)
    expected_status = "insufficient_data" if reasons else "ready"
    if (
        folds != expected_folds
        or prepared.get("reasons") != reasons
        or prepared.get("status") != expected_status
    ):
        raise ValueError("shadow fold plan mismatch")
    return protocol


def _metrics(rows):
    values = experiment._metrics(
        pd.Series([row["label"] for row in rows]),
        np.asarray([row["probability"] for row in rows]),
        pd.Series([row["target_nav_date"] for row in rows]),
    )
    values["positive_effect_accuracy"] = values.pop("direction_accuracy")
    return values


def evaluate_prepared_shadow_candidates(prepared):
    """对调用方提供的暂定影子准备结果执行固定开发折；不读取或修改数据。"""
    protocol = _validate_prepared(prepared)
    samples = prepared["samples"]
    candidates = {
        name: {"folds": [], "oof": [], "label_quality": _QUALITY}
        for name in ("numeric_logistic", "char_tfidf_logistic")
    }
    baseline = {
        "folds": [],
        "oof": [],
        "training_weighting": "equal_target_dates",
        "label_quality": _QUALITY,
    }
    for fold in prepared["folds"]:
        train, valid, fold_id = fold["train_indices"], fold["validation_indices"], fold["fold"]
        if not fold["usable"] or not valid:
            reason = "unusable_training_fold" if not fold["usable"] else "empty_validation_fold"
            for result in [baseline, *candidates.values()]:
                result["folds"].append({"fold": fold_id, "status": "unavailable", "reason": reason})
            continue
        labels = np.asarray([samples[index]["label"] for index in train], dtype=int)
        try:
            dates = Counter(samples[index]["target_nav_date"] for index in train)
            weights = np.asarray(
                [1.0 / dates[samples[index]["target_nav_date"]] for index in train]
            )
            prior = DummyClassifier(strategy="prior")
            prior.fit(np.zeros((len(train), 1)), labels, sample_weight=weights)
            probabilities = prior.predict_proba(np.zeros((len(valid), 1)))[
                :, list(prior.classes_).index(1)
            ]
            if not np.isfinite(probabilities).all():
                raise ValueError("nonfinite baseline probabilities")
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            for result in [baseline, *candidates.values()]:
                result["folds"].append({"fold": fold_id, "status": "failed", "reason": reason})
            continue

        def observation(index, probability, base_probability):
            sample = samples[index]
            return {
                "fold": fold_id,
                "case_id": sample["case_id"],
                "scenario_id": sample["scenario_id"],
                "fund_code": sample["fund_code"],
                "target_nav_date": sample["target_nav_date"],
                "valuation_date": sample["valuation_date"],
                "archive_event_id": sample["archive_event_id"],
                "archive_content_sha256": sample["archive_content_sha256"],
                "archive_receipt_observed_at": sample["archive_receipt_observed_at"],
                "proof_sha256": sample["proof_sha256"],
                "label": sample["label"],
                "probability": float(probability),
                "baseline_probability": float(base_probability),
                "label_quality": _QUALITY,
                "included_in_account_win_rate": False,
            }

        baseline["oof"].extend(
            observation(index, probability, probability)
            for index, probability in zip(valid, probabilities, strict=True)
        )
        baseline["folds"].append(
            {"fold": fold_id, "status": "ok", "n_train": len(train), "n_validation": len(valid)}
        )
        for name, result in candidates.items():
            try:
                train_rows = [samples[index] for index in train]
                test_rows = [samples[index] for index in valid]
                training = trade_learning.candidate_feature_values(train_rows, name)
                testing = trade_learning.candidate_feature_values(test_rows, name)
                if name == "numeric_logistic":
                    model = experiment._pipeline("logistic")
                    training, testing = pd.DataFrame(training), pd.DataFrame(testing)
                else:
                    if not any(value.strip() for value in training):
                        result["folds"].append(
                            {"fold": fold_id, "status": "unavailable", "reason": "no_evidence_text"}
                        )
                        continue
                    model = attitude.build_candidate("char_tfidf_logistic")
                model.fit(training, labels)
                values = model.predict_proba(testing)[:, list(model.classes_).index(1)]
                if (
                    len(values) != len(valid)
                    or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1))
                ):
                    raise ValueError("invalid candidate probabilities")
                result["oof"].extend(
                    observation(index, probability, base)
                    for index, probability, base in zip(valid, values, probabilities, strict=True)
                )
                result["folds"].append(
                    {
                        "fold": fold_id,
                        "status": "ok",
                        "n_train": len(train),
                        "n_validation": len(valid),
                    }
                )
            except Exception as exc:
                result["folds"].append(
                    {"fold": fold_id, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
                )

    for result in [baseline, *candidates.values()]:
        rows = result["oof"]
        failed = any(fold["status"] != "ok" for fold in result["folds"])
        result["status"] = "no_result" if not rows else "partial" if failed else "ok"
        result["metrics"] = _metrics(rows) if rows else None
        result["paired_baseline_metrics"] = (
            _metrics([{**row, "probability": row["baseline_probability"]} for row in rows])
            if rows
            else None
        )
    if prepared["status"] == "insufficient_data":
        status = "insufficient_data"
    elif all(result["status"] == "ok" for result in [baseline, *candidates.values()]):
        status = "completed"
    elif baseline["status"] == "no_result" or all(
        result["status"] == "no_result" for result in candidates.values()
    ):
        status = "failed"
    else:
        status = "partial"
    return {
        "schema": "shadow_trade_evaluation_v1",
        "status": status,
        "evaluation_mode": "development_only",
        "input_authentication": "caller_supplied",
        "protocol": protocol,
        "input_sha256": prepared["input_sha256"],
        "split_sha256": prepared["split_sha256"],
        "preparation_status": prepared["status"],
        "preparation_reasons": prepared["reasons"],
        "sample_counts": {
            "included": len(samples),
            "excluded": len(prepared["excluded"]),
            "target_dates": len({row["target_nav_date"] for row in samples}),
            "scenarios": len({row["scenario_id"] for row in samples}),
        },
        "excluded": prepared["excluded"],
        "folds": prepared["folds"],
        "baseline": baseline,
        "candidates": candidates,
        "label_quality": _QUALITY,
        "zero_effect_policy": "excluded_from_binary_development",
        "included_in_account_win_rate": False,
        "formal_model_authorization": False,
        "source_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "corporate_action_coverage": "unknown",
    }


def evaluate_shadow_candidates(session, *, action, horizon, n_splits=2, min_train_samples=4):
    """读取本机暂定案例，完成锁外评价后重验输入并标记过期结果。"""
    source_hash, environment = _source_hash(), _environment()
    if source_hash != _LOADED_SOURCE_HASH:
        raise RuntimeError("shadow training source changed; reload modules")
    prepared = shadow_trade_learning.prepare_shadow_trade_learning(
        session,
        action=action,
        horizon=horizon,
        n_splits=n_splits,
        min_train_samples=min_train_samples,
    )
    result = evaluate_prepared_shadow_candidates(prepared)
    result.update(
        input_authentication="local_shadow_archive",
        source_sha256=source_hash,
        environment=environment,
    )
    try:
        current = shadow_trade_learning.prepare_shadow_trade_learning(
            session,
            action=action,
            horizon=horizon,
            n_splits=n_splits,
            min_train_samples=min_train_samples,
        )
        if (
            current["input_sha256"] != prepared["input_sha256"]
            or current["split_sha256"] != prepared["split_sha256"]
            or current["protocol"] != prepared["protocol"]
            or _source_hash() != source_hash
            or _environment() != environment
        ):
            raise ValueError("shadow input or training environment changed")
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        result["status"] = "stale"
        result["invalidation"] = f"{type(exc).__name__}: {exc}"
    return result
