"""对既定投资表达训练集合诊断拟合情况，不使用后续评价集或基金收益。

prepare_training 复用 expression 的输入验证，按含未知标签的唯一日期执行固定
TimeSeriesSplit(2折、gap1)，再映射到确定标签行；保留重复，拒绝跨折主题/原文
重叠、缺类及过少训练正例。返回确定标签表、sklearn 行号及可冻结的日期/身份审计。
evaluate_training 复用 attitude.build_candidate 和 sklearn.cross_validate，返回
训练/验证分数及概率；最后另拟合全部确定训练行，报告明确标为重代入的训练分数。
所有词表和IDF由各自训练折学习；没有调参、后续标签、模型导出、网络或写文件。
交叉验证由包整体执行，失败时不能取得其尚未返回的折结果；保留此前完成候选，
标记失败而不自动重试。调用方负责冻结来源、硬时限和独占结果保存。
build_diagnostic_candidate 可在原Pipeline上仅将字符范围改为1–4；evaluate_training
通过显式 candidate_set="include_unigrams" 增加该固定对照，默认候选保持原样。
此变更同时影响TF-IDF归一化后的权重，不能将比较结果直接归因于某个单字。
include_complement 则保留原2–4字TF-IDF，只将分类器替换为现成ComplementNB；
它与单字变更分别比较，不将两个变化隐式叠加，也不使用重采样或自定义概率公式。
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, log_loss, make_scorer, recall_score
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.naive_bayes import ComplementNB
from threadpoolctl import threadpool_limits

from .attitude import CANDIDATES, build_candidate
from .expression import LABELS, _frame, _hash

SCORING = {
    "macro_f1": make_scorer(f1_score, labels=LABELS, average="macro", zero_division=0),
    "accuracy": make_scorer(accuracy_score),
    "neg_log_loss": make_scorer(
        log_loss, response_method="predict_proba", labels=LABELS, greater_is_better=False
    ),
    "expression_recall": make_scorer(
        recall_score, labels=["investor_expression"], average="macro", zero_division=0
    ),
}


def build_diagnostic_candidate(name):
    if name == "char_1_4_tfidf_logistic":
        return build_candidate("char_tfidf_logistic").set_params(text__ngram_range=(1, 4))
    if name == "char_tfidf_complement":
        return build_candidate("char_tfidf_logistic").set_params(
            classifier=ComplementNB(
                alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, norm=False
            )
        )
    return build_candidate(name)


def prepare_training(samples: pd.DataFrame):
    frame = _frame(samples)
    resolved = frame.loc[frame.label != "unresolved"].reset_index(drop=True)
    dates = np.array(sorted(frame.source_date.unique()))
    folds, audit = [], []
    for train_dates, validation_dates in TimeSeriesSplit(n_splits=2, gap=1).split(dates):
        regions = [dates[train_dates], dates[validation_dates]]
        full_train, full_valid = [frame.loc[frame.source_date.isin(region)] for region in regions]
        if set(full_train.topic_id) & set(full_valid.topic_id) or set(full_train.text) & set(
            full_valid.text
        ):
            raise ValueError("主题或完全相同原文跨诊断训练/验证折")
        train, valid = [np.flatnonzero(resolved.source_date.isin(region)) for region in regions]
        if any(int((resolved.iloc[train].label == label).sum()) < 3 for label in LABELS):
            raise ValueError("每折训练各确定类别至少三条")
        if not len(valid):
            raise ValueError("诊断验证折没有确定标签")
        folds.append((train, valid))
        audit.append(
            {
                "train_ids": resolved.iloc[train].topic_id.tolist(),
                "validation_ids": resolved.iloc[valid].topic_id.tolist(),
                "train_input_rows": len(full_train),
                "validation_input_rows": len(full_valid),
                "train_last_date": str(dates[train_dates[-1]]),
                "validation_first_date": str(dates[validation_dates[0]]),
                "gap_dates": dates[train_dates[-1] + 1 : validation_dates[0]].tolist(),
                "train_labels": resolved.iloc[train].label.value_counts().to_dict(),
                "validation_labels": resolved.iloc[valid].label.value_counts().to_dict(),
            }
        )
    return resolved, folds, audit


def _predictions(estimator, frame):
    classes = list(estimator.classes_)
    if set(classes) != set(LABELS):
        raise ValueError("拟合类别不符")
    probabilities = estimator.predict_proba(frame.text)[
        :, [classes.index(label) for label in LABELS]
    ]
    return [
        {
            "topic_id": row.topic_id,
            "source_date": row.source_date,
            "label": row.label,
            "predicted_label": LABELS[int(np.argmax(probability))],
            "probabilities": probability.tolist(),
        }
        for row, probability in zip(frame.itertuples(), probabilities, strict=True)
    ]


def _scores(values):
    return {
        "macro_f1": float(values["macro_f1"]),
        "accuracy": float(values["accuracy"]),
        "log_loss": -float(values["neg_log_loss"]),
        "investor_expression_recall": float(values["expression_recall"]),
    }


def evaluate_training(samples: pd.DataFrame, *, candidate_set="default") -> dict:
    if candidate_set not in ("default", "include_unigrams", "include_complement"):
        raise ValueError("未知的训练诊断候选集合")
    additional = {
        "default": (),
        "include_unigrams": ("char_1_4_tfidf_logistic",),
        "include_complement": ("char_tfidf_complement",),
    }
    candidates = CANDIDATES + additional[candidate_set]
    frame = _frame(samples)
    resolved, folds, audit = prepare_training(frame)
    result = {
        "task": "provisional_expression_training_diagnostics",
        "evaluation_mode": "training_only_diagnostics",
        "status": "running",
        "input_sha256": _hash(frame),
        "labels": LABELS.copy(),
        "coverage": {
            "input_rows": len(frame),
            "resolved_rows": len(resolved),
            "labels": frame.label.value_counts().to_dict(),
        },
        "folds": audit,
        "candidates": [],
        "model_exported": False,
        "fund_return_prediction": False,
        "independent_human_validation": False,
        "parameter_search": False,
        "candidate_set": candidate_set,
        "source_chronology": "unverified_archive_assumption",
    }
    with threadpool_limits(limits=1):
        for name in candidates:
            candidate = {"name": name, "status": "running", "cv": [], "full_training": None}
            result["candidates"].append(candidate)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    cv = cross_validate(
                        build_diagnostic_candidate(name),
                        resolved.text,
                        resolved.label,
                        cv=folds,
                        scoring=SCORING,
                        n_jobs=1,
                        error_score="raise",
                        return_train_score=True,
                        return_estimator=True,
                    )
                    for i, ((train, valid), estimator) in enumerate(
                        zip(folds, cv["estimator"], strict=True)
                    ):
                        candidate["cv"].append(
                            {
                                "fold_id": i,
                                "train_metrics": _scores({k: cv[f"train_{k}"][i] for k in SCORING}),
                                "validation_metrics": _scores(
                                    {k: cv[f"test_{k}"][i] for k in SCORING}
                                ),
                                "train_predictions": _predictions(estimator, resolved.iloc[train]),
                                "validation_predictions": _predictions(
                                    estimator, resolved.iloc[valid]
                                ),
                            }
                        )
                    estimator = build_diagnostic_candidate(name).fit(resolved.text, resolved.label)
                    candidate["full_training"] = {
                        "role": "resubstitution_not_validation",
                        "metrics": _scores(
                            {
                                k: scorer(estimator, resolved.text, resolved.label)
                                for k, scorer in SCORING.items()
                            }
                        ),
                        "predictions": _predictions(estimator, resolved),
                    }
                candidate["status"] = "completed"
            except Exception as error:
                candidate.update(
                    status="failed", error={"type": type(error).__name__, "message": str(error)}
                )
                result["status"] = "failed"
                break
        else:
            result["status"] = "completed"
    return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))
