"""对当前自身亏损焦虑的暂定标签做二分类诊断，不预测基金收益。

_Sample 继承 expression 的严格ID、日期和可见文本校验，仅改为独立二分类标签；
prepare_training 复用 expression_diagnostics 的两折日期切分、gap、最少类别数量
和跨折重叠拒绝。未知标签参与日期分区，之后不进入拟合或评分，不删除重复表达。
evaluate_training 调用同一 sklearn 训练引擎与三个固定候选，再用 sklearn 补充
正类精确率和混淆矩阵；原三分类入口及默认分数结构不变。SCORING 的内部召回率键
沿用共享引擎，输出明确叫 present_recall，不把标签视为泛指看空或市场恐慌。
结果保留训练/验证身份、概率和失败；全部训练行上的分数明确是重代入。没有网络、
文件写入、模型导出、阈值搜索或额外LLM。调用者冻结来源、协议和代码后运行。
"""

from typing import Literal

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    precision_score,
    recall_score,
)

from . import expression_diagnostics as shared
from .expression import _frame
from .expression import _Sample as ExpressionSample

LABELS = ["absent", "present"]
CANDIDATES = ("training_prior", "char_tfidf_logistic", "char_tfidf_complement")
SCORING = {
    "macro_f1": make_scorer(
        f1_score, labels=LABELS, average="macro", pos_label=None, zero_division=0
    ),
    "accuracy": make_scorer(accuracy_score),
    "neg_log_loss": make_scorer(
        log_loss, response_method="predict_proba", labels=LABELS, greater_is_better=False
    ),
    "expression_recall": make_scorer(
        recall_score, average="binary", pos_label="present", zero_division=0
    ),
}


class _Sample(ExpressionSample):
    label: Literal["absent", "present", "unresolved"]


def prepare_training(samples: pd.DataFrame):
    return shared._prepare_training(_frame(samples, sample_type=_Sample), LABELS)


def _complete_metrics(metrics, predictions):
    actual = [p["label"] for p in predictions]
    predicted = [p["predicted_label"] for p in predictions]
    metrics.update(
        present_precision=float(
            precision_score(actual, predicted, pos_label="present", zero_division=0)
        ),
        confusion_matrix=confusion_matrix(actual, predicted, labels=LABELS).tolist(),
    )


def evaluate_training(samples: pd.DataFrame) -> dict:
    result = shared._evaluate_training(
        _frame(samples, sample_type=_Sample),
        labels=LABELS,
        scoring=SCORING,
        recall_name="present_recall",
        task="provisional_own_loss_distress_diagnostics",
        candidates=CANDIDATES,
        candidate_set="fixed_loss_distress",
    )
    result["auto_adoption"] = False
    for candidate in result["candidates"]:
        for fold in candidate["cv"]:
            for region in ("train", "validation"):
                _complete_metrics(fold[f"{region}_metrics"], fold[f"{region}_predictions"])
        if candidate["full_training"] is not None:
            full = candidate["full_training"]
            _complete_metrics(full["metrics"], full["predictions"])
    return result
