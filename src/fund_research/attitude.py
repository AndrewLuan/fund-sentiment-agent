"""功能概述：用人工情绪标签检验非 LLM 标题分类器，不预测基金收益。

validate_samples 保留每条 title/label，拒绝空文本、未知标签和缺少类别；make_folds
复用 sklearn StratifiedGroupKFold，让相同原文的重复行留在同一折，不删除重复。
build_candidate 返回现有 sklearn TF-IDF/LogisticRegression 或 DummyClassifier；
显式 char_tfidf_complement 则复用相同向量器、替换为固定 ComplementNB，供投资表达
诊断与后续评价共用。默认 CANDIDATES 不变，发布者态度评价不隐式加入该候选。
char_tfidf_logistic_balanced复用原管道，仅启用sklearn按训练类别频率计算的权重，
供显式风险表达对照使用；不会隐式改变默认分类器。
evaluate_development 用 cross_val_predict 完成训练折内词表学习与三分类 OOF，
metrics 使用 sklearn 的 macro-F1、accuracy、log_loss 和 confusion_matrix。
evaluate_publisher_test 在全部发布者训练行上拟合，再对固定测试行评分；完全相同的
跨集合标题会在拟合前拒绝，集合内部重复保留。测试集允许缺少类别，训练集须有三类。
代码库关系：该纯计算能力与 sentiment.py 的 Codex 标注分开，不写标注账本、不
导出模型。调用者冻结语料、参数与方法，再保存本函数返回值；没有网络或 LLM。
输入输出与边界：只接受人工情绪标签 0/1/2，不从收益产生标签。无日期的数据只能
做分组分类开发，不能称为时间外验证。失败保留先前候选；cross_val_predict 不返回
未完成候选的部分折概率，因此该候选明确无 OOF，不填零或重跑。结果行号从0开始，
对应传入顺序；不删除文本、不做近似去重，不能排除同作者或近似文本跨折。
"""

from __future__ import annotations

import json
import warnings
from hashlib import sha256
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

LABELS = [0, 1, 2]
CANDIDATES = ("training_prior", "char_tfidf_logistic")
TEXT_PARAMETERS = {
    "analyzer": "char",
    "ngram_range": (2, 4),
    "min_df": 2,
    "max_features": 20000,
    "lowercase": False,
}
CLASSIFIER_PARAMETERS = {
    "C": 1.0,
    "solver": "lbfgs",
    "l1_ratio": 0.0,
    "max_iter": 2000,
    "random_state": 0,
}


def validate_samples(samples: pd.DataFrame, *, require_all_classes: bool = True) -> pd.DataFrame:
    if not isinstance(samples, pd.DataFrame) or samples.empty:
        raise ValueError("情绪分类样本必须是非空 DataFrame")
    if not samples.columns.is_unique or not {"title", "label"}.issubset(samples.columns):
        raise ValueError("必须有唯一 title/label 列")
    frame = samples[["title", "label"]].copy().reset_index(drop=True)
    if not frame.title.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("title 必须为非空原文字符串")
    for text in frame.title:
        text.encode("utf-8", errors="strict")
    if not frame.label.map(
        lambda x: isinstance(x, Integral) and not isinstance(x, bool) and x in LABELS
    ).all():
        raise ValueError("label 必须为整数 0/1/2")
    if require_all_classes and set(frame.label) != set(LABELS):
        raise ValueError("开发样本必须包含全部三个情绪类别")
    return frame


def make_folds(samples: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    frame = validate_samples(samples)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    folds = list(splitter.split(frame.title, frame.label, groups=frame.title))
    for train, validation in folds:
        if set(frame.iloc[train].label) != set(LABELS) or set(frame.iloc[validation].label) != set(
            LABELS
        ):
            raise ValueError("固定折缺少情绪类别；不自动换随机种子")
    return folds


def build_candidate(name: str):
    if name == "training_prior":
        return DummyClassifier(strategy="prior")
    if name == "char_tfidf_logistic":
        return Pipeline(
            [
                ("text", TfidfVectorizer(**TEXT_PARAMETERS)),
                ("classifier", LogisticRegression(**CLASSIFIER_PARAMETERS)),
            ]
        )
    if name == "char_tfidf_complement":
        return build_candidate("char_tfidf_logistic").set_params(
            classifier=ComplementNB(
                alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, norm=False
            )
        )
    if name == "char_tfidf_logistic_balanced":
        return build_candidate("char_tfidf_logistic").set_params(
            classifier__class_weight="balanced"
        )
    raise ValueError("未知情绪分类候选")


def metrics(labels, probabilities: np.ndarray) -> dict:
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(labels), 3) or not np.isfinite(probabilities).all():
        raise ValueError("必须提供三个类别的有限概率")
    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("三分类概率无效")
    predicted = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    return {
        "n": len(labels),
        "macro_f1": float(
            f1_score(labels, predicted, labels=LABELS, average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(labels, predicted)),
        "log_loss": float(log_loss(labels, probabilities, labels=LABELS)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=LABELS).tolist(),
    }


def evaluate_development(samples: pd.DataFrame) -> dict:
    frame = validate_samples(samples)
    folds = make_folds(frame)
    row_folds = np.empty(len(frame), dtype=int)
    for number, (_, validation) in enumerate(folds, 1):
        row_folds[validation] = number
    result = {
        "status": "running",
        "task": "publisher_attitude_label_classification",
        "evaluation_mode": "development_only",
        "independent_test": False,
        "fund_return_prediction": False,
        "chronological_validation": False,
        "labels": {"0": "bearish", "1": "bullish", "2": "neutral"},
        "probability_column_labels": LABELS.copy(),
        "input_sha256": sha256(
            frame.to_json(orient="records", force_ascii=False).encode()
        ).hexdigest(),
        "split": {
            "kind": "StratifiedGroupKFold",
            "n_splits": 3,
            "shuffle": True,
            "random_state": 0,
            "group": "exact original title",
            "rows_deleted": 0,
        },
        "folds": [
            {"fold_id": i, "train_rows": t.tolist(), "validation_rows": v.tolist()}
            for i, (t, v) in enumerate(folds, 1)
        ],
        "candidates": [],
        "auto_adoption": False,
    }
    with threadpool_limits(limits=1):
        for name in CANDIDATES:
            candidate = {
                "name": name,
                "status": "running",
                "oof_predictions": [],
                "metrics": None,
                "text_parameters": TEXT_PARAMETERS.copy()
                if name == "char_tfidf_logistic"
                else None,
                "classifier_parameters": CLASSIFIER_PARAMETERS.copy()
                if name == "char_tfidf_logistic"
                else {"strategy": "prior"},
            }
            result["candidates"].append(candidate)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    probabilities = cross_val_predict(
                        build_candidate(name),
                        frame.title.to_numpy(),
                        frame.label.to_numpy(),
                        cv=folds,
                        method="predict_proba",
                        n_jobs=1,
                    )
                # 全部训练折已确认含0/1/2；sklearn 按排序后的类别顺序输出概率列。
                candidate["metrics"] = metrics(frame.label, probabilities)
                candidate["oof_predictions"] = [
                    {
                        "row_id": i,
                        "fold_id": int(row_folds[i]),
                        "label": int(frame.iloc[i].label),
                        "probabilities": p.tolist(),
                    }
                    for i, p in enumerate(probabilities)
                ]
                candidate["fold_metrics"] = [
                    metrics(frame.iloc[v].label, probabilities[v]) for _, v in folds
                ]
                candidate["status"] = "completed"
            except Exception as error:
                candidate.update(status="failed", error_type=type(error).__name__, error=str(error))
                result["status"] = "failed"
                break
        else:
            result["status"] = "completed"
    return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))


def evaluate_publisher_test(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    training = validate_samples(train)
    testing = validate_samples(test, require_all_classes=False)
    if not set(training.title).isdisjoint(testing.title):
        raise ValueError("训练与测试标题完全重叠；保留原行并停止，不自动删重")
    result = {
        "status": "running",
        "task": "publisher_attitude_label_classification",
        "evaluation_mode": "publisher_fixed_test_once",
        "independence_verified": False,
        "chronological_validation": False,
        "fund_return_prediction": False,
        "probability_column_labels": LABELS.copy(),
        "training_rows": len(training),
        "test_rows": len(testing),
        "rows_deleted": 0,
        "exact_title_overlap": 0,
        "input_sha256": {
            name: sha256(frame.to_json(orient="records", force_ascii=False).encode()).hexdigest()
            for name, frame in [("train", training), ("test", testing)]
        },
        "after_scoring": "seen_test; future changes require new validation data",
        "auto_adoption": False,
        "candidates": [],
    }
    with threadpool_limits(limits=1):
        for name in CANDIDATES:
            candidate = {
                "name": name,
                "status": "running",
                "test_predictions": [],
                "metrics": None,
                "text_parameters": TEXT_PARAMETERS.copy()
                if name == "char_tfidf_logistic"
                else None,
                "classifier_parameters": CLASSIFIER_PARAMETERS.copy()
                if name == "char_tfidf_logistic"
                else {"strategy": "prior"},
            }
            result["candidates"].append(candidate)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator = build_candidate(name)
                    estimator.fit(training.title.to_numpy(), training.label.to_numpy())
                    if list(estimator.classes_) != LABELS:
                        raise ValueError("分类器概率列顺序改变")
                    probabilities = estimator.predict_proba(testing.title.to_numpy())
                candidate["test_predictions"] = [
                    {"row_id": i, "label": int(testing.iloc[i].label), "probabilities": p.tolist()}
                    for i, p in enumerate(probabilities)
                ]
                candidate["metrics"] = metrics(testing.label, probabilities)
                candidate["status"] = "completed"
            except Exception as error:
                candidate.update(status="failed", error_type=type(error).__name__, error=str(error))
                result["status"] = "failed"
                break
        else:
            result["status"] = "completed"
    return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))
