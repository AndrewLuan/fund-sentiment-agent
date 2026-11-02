"""检验当前 Codex 试标注的投资表达类别，复用现有非 LLM 文本分类器。

_Sample/_frame 用 Pydantic 验证ID、可见原文、ISO日期及独立的语义标签；内部可传
sample_type 复用字段验证，loss_distress 使用独立二分类子类，缺省三分类不变。不把
原 attitude 模块的看涨/看跌标签重新命名。market_risk 复用内部 _prepare_split 和
_evaluate_split，传入独立二分类Schema、类别与任务名；旧公开入口保持原默认值。
evaluate_expression_split 接收事先
固定的训练和测试集合，检查日期严格分开、原文/主题不跨集合；集合内重复保留。
unresolved 保留在覆盖统计中，不当作负类；训练各类至少三条，测试须有可评分行。
模型直接调用 attitude.build_candidate，概率列按 classes_ 映射到 LABELS；
评分复用 sklearn，词表/IDF/分类器只在训练资料拟合，理由与来源元数据不入模。
可显式选择 balanced 类别权重；只按确定训练标签计算，由 sklearn 负责加权拟合，
训练频率基线不加权，结果记录该选项与实际训练权重以区分方法。
共享评价器也支持显式balanced逻辑回归候选，与未加权候选同场比较；每个逻辑回归
各自记录实际权重，均只使用训练标签，不以评价集类别比例确定权重。
candidate_set="include_complement" 可追加共享的固定ComplementNB，保留原两个
对照与词表记录；该比较不允许同时启用balanced，以免隐式叠加方法变化。
返回候选分数、逐例分类与哈希；候选失败保留先前结果，不自动换参数或重跑。
没有网络、模型导出或文件写入；调用者冻结来源/试标注/方法并保存返回值。
这些是可见文本的暂定类别，不是人工真值、恐慌强度、基金收益或历史舆情快照。
_fit_and_score 仅复用已经检查的确定标签集合进行拟合、评分和失败留存；日期
及集合身份由上层入口负责。原时间切分入口仍先调用 _prepare_split；独立的
market_risk_cases 入口明确用于无时间验证的已审阅案例，不能代替历史切分。
"""

from __future__ import annotations

import json
import warnings
from datetime import date
from hashlib import sha256
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

from .attitude import CANDIDATES, build_candidate

LABELS = ["finance_other", "investor_expression", "nonfinancial"]
COLUMNS = ["topic_id", "source_date", "text", "label"]


class _Sample(BaseModel):
    model_config = ConfigDict(strict=True)
    topic_id: StrictInt = Field(gt=0)
    source_date: StrictStr
    text: StrictStr
    label: Literal["finance_other", "investor_expression", "nonfinancial", "unresolved"]

    @field_validator("source_date")
    @classmethod
    def canonical_date(cls, value):
        if date.fromisoformat(value).isoformat() != value:
            raise ValueError("来源日期必须为 YYYY-MM-DD")
        return value

    @field_validator("text")
    @classmethod
    def visible_text(cls, value):
        if not value.strip():
            raise ValueError("可见文本不能为空")
        value.encode("utf-8", errors="strict")
        return value


def _frame(frame: pd.DataFrame, *, sample_type=_Sample) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("分类资料不能为空")
    if not frame.columns.is_unique or set(COLUMNS) - set(frame.columns):
        raise ValueError("分类资料缺字段或列名重复")
    return pd.DataFrame(
        [sample_type.model_validate(row).model_dump() for row in frame[COLUMNS].to_dict("records")]
    )


def _hash(frame: pd.DataFrame) -> str:
    return sha256(frame.to_json(orient="records", force_ascii=False).encode()).hexdigest()


def evaluate_expression_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    class_weight: Literal["balanced"] | None = None,
    candidate_set: str = "default",
) -> dict:
    """消费固定日期划分，只评价暂定分类标签；没有基金收益或前向推理入口。"""
    if class_weight is not None and class_weight != "balanced":
        raise ValueError("类别权重仅允许 None 或 balanced")
    if candidate_set not in ("default", "include_complement"):
        raise ValueError("未知的投资表达候选集合")
    if candidate_set == "include_complement" and class_weight is not None:
        raise ValueError("ComplementNB对照不能同时改变类别权重")
    candidates = CANDIDATES + (
        ("char_tfidf_complement",) if candidate_set == "include_complement" else ()
    )
    return _evaluate_split(
        _frame(train),
        _frame(test),
        labels=LABELS,
        class_weight=class_weight,
        candidate_set=candidate_set,
        candidates=candidates,
        task="provisional_investor_expression_classification",
    )


def _prepare_split(train, test, labels):
    """校验已做Schema检查的固定集合；未知标签仍参与泄漏检查。"""
    if train.source_date.max() >= test.source_date.min():
        raise ValueError("训练与测试日期必须严格分开，同日不能跨集合")
    if set(train.topic_id) & set(test.topic_id) or set(train.text) & set(test.text):
        raise ValueError("主题或完全相同原文跨训练/测试集合")
    fitting = train.loc[train.label != "unresolved"]
    scoring = test.loc[test.label != "unresolved"]
    if any(int((fitting.label == label).sum()) < 3 for label in labels):
        raise ValueError("训练每个类别至少三条，不能自动换样本或标签")
    if scoring.empty:
        raise ValueError("测试没有可评分标签")
    return fitting, scoring


def _evaluate_split(train, test, *, labels, class_weight, candidate_set, candidates, task):
    """共享固定切分训练与评分；调用方负责独立标签Schema和任务名称。"""
    fitting, scoring = _prepare_split(train, test, labels)
    weights = compute_class_weight(class_weight, classes=np.array(labels), y=fitting.label)
    result = {
        "task": task,
        "status": "running",
        "evaluation_mode": "provisional_label_classification",
        "independent_human_validation": False,
        "fund_return_prediction": False,
        "source_chronology": "unverified_archive_assumption",
        "model_exported": False,
        "auto_adoption": False,
        "labels": labels.copy(),
        "classifier_class_weight": class_weight,
        "candidate_set": candidate_set,
        "training_class_weights": dict(zip(labels, weights.tolist(), strict=True)),
        "train_sha256": _hash(train),
        "test_sha256": _hash(test),
        "date_boundary": {
            "last_train": train.source_date.max(),
            "first_test": test.source_date.min(),
        },
        "coverage": {
            "train_total": len(train),
            "train_labeled": len(fitting),
            "test_total": len(test),
            "test_labeled": len(scoring),
            "train_labels": train.label.value_counts().to_dict(),
            "test_labels": test.label.value_counts().to_dict(),
        },
        "candidates": [],
    }
    return _fit_and_score(
        fitting, scoring, result, labels=labels, class_weight=class_weight, candidates=candidates
    )


def _fit_and_score(fitting, scoring, result, *, labels, class_weight, candidates):
    """共享已校验集合的 sklearn 执行；入口分别负责时间和身份契约。"""
    with threadpool_limits(limits=1):
        for name in candidates:
            candidate = {
                "name": name,
                "status": "running",
                "metrics": None,
                "predictions": [],
                "error": None,
            }
            result["candidates"].append(candidate)
            try:
                estimator = build_candidate(name)
                if name == "char_tfidf_logistic":
                    estimator.set_params(classifier__class_weight=class_weight)
                if name in ("char_tfidf_logistic", "char_tfidf_logistic_balanced"):
                    actual_weight = estimator.named_steps["classifier"].class_weight
                    candidate["classifier_class_weight"] = actual_weight
                    candidate["training_class_weights"] = dict(
                        zip(
                            labels,
                            compute_class_weight(
                                actual_weight, classes=np.array(labels), y=fitting.label
                            ).tolist(),
                            strict=True,
                        )
                    )
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator.fit(fitting.text, fitting.label)
                classes = list(estimator.classes_)
                if set(classes) != set(labels):
                    raise ValueError("拟合类别与声明不符")
                probabilities = estimator.predict_proba(scoring.text)[
                    :, [classes.index(label) for label in labels]
                ]
                predicted = [labels[index] for index in probabilities.argmax(axis=1)]
                candidate["metrics"] = {
                    "n": len(scoring),
                    "macro_f1": float(
                        f1_score(
                            scoring.label,
                            predicted,
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "accuracy": float(accuracy_score(scoring.label, predicted)),
                    "log_loss": float(log_loss(scoring.label, probabilities, labels=labels)),
                    "confusion_matrix": confusion_matrix(
                        scoring.label, predicted, labels=labels
                    ).tolist(),
                    "per_class": classification_report(
                        scoring.label, predicted, labels=labels, output_dict=True, zero_division=0
                    ),
                }
                candidate["predictions"] = [
                    {
                        "topic_id": row.topic_id,
                        "source_date": row.source_date,
                        "label": row.label,
                        "predicted_label": prediction,
                        "probabilities": probs.tolist(),
                    }
                    for row, prediction, probs in zip(
                        scoring.itertuples(), predicted, probabilities, strict=True
                    )
                ]
                if name in (
                    "char_tfidf_logistic",
                    "char_tfidf_logistic_balanced",
                    "char_tfidf_complement",
                ):
                    vectorizer = estimator.named_steps["text"]
                    candidate["vocabulary_size"] = len(vectorizer.vocabulary_)
                    candidate["vocabulary_sha256"] = sha256(
                        json.dumps(
                            [
                                (word, int(index))
                                for word, index in sorted(vectorizer.vocabulary_.items())
                            ]
                        ).encode()
                    ).hexdigest()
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
