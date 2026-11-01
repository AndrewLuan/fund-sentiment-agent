"""广义市场风险表达的固定来源迁移诊断，不评价基金涨跌。

_Sample 继承现有ID、日期和可见文本验证，只声明本任务的二分类标签。
prepare_split 交给 expression 的共享固定切分检查，返回验证后的两个集合及身份审计；
未知标签保留，精确原文和ID的跨集合重叠仍拒绝。evaluate_transfer 复用同一训练器、
概率顺序和sklearn评分，固定频率基线、字符逻辑回归、ComplementNB三种候选。
任务身份与原本人亏损焦虑、三分类投资表达各自独立；输入理由与元数据不入模。
结果明确为已见暂定标签的开发诊断，无网络、文件写入、模型导出、自动采用或LLM。
调用方须在拟合前冻结原文、标签、协议与代码，并使用既有独占研究运行器保存结果。
"""

from typing import Literal

from . import expression

LABELS = ["absent", "present"]
CANDIDATES = ("training_prior", "char_tfidf_logistic", "char_tfidf_complement")
TASK = "provisional_market_risk_cross_source_classification"


class _Sample(expression._Sample):
    label: Literal["absent", "present", "unresolved"]


def prepare_split(train, later):
    train, later = (expression._frame(frame, sample_type=_Sample) for frame in (train, later))
    fitting, scoring = expression._prepare_split(train, later, LABELS)
    return (train, later), {
        "train_ids": train.topic_id.tolist(),
        "later_ids": later.topic_id.tolist(),
        "train_resolved_ids": fitting.topic_id.tolist(),
        "later_resolved_ids": scoring.topic_id.tolist(),
        "last_train_date": train.source_date.max(),
        "first_later_date": later.source_date.min(),
    }


def evaluate_transfer(train, later):
    frames, _ = prepare_split(train, later)
    result = expression._evaluate_split(
        *frames,
        labels=LABELS,
        class_weight=None,
        candidate_set="fixed_market_risk_transfer",
        candidates=CANDIDATES,
        task=TASK,
    )
    result["evaluation_status"] = "development_reuse"
    return result
