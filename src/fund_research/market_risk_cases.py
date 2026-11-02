"""检查已审阅的小批网页风险表达，允许未知日期，但不声称时间验证。

ReviewedCase 保存来源限定的 case_id、可见原文、暂定标签和可空日期。
prepare_cases 验证集合身份、重复ID、跨集合精确原文及训练类别支持；未知标签
参与重叠检查但不入模或评分，同集合重复原文保留。日期只作来源元数据，不能
据此产生历史可用性或前向成绩。evaluate_reviewed_cases 复用 expression 的
sklearn 执行器，固定 market_risk 三候选；理由、ID、日期均不进入文本模型。
结果保留案例ID、未知日期、覆盖及集合哈希，明确为开发案例诊断，无模型导出、
网络、账本写入或自动采用。原 market_risk.evaluate_transfer 仍强制日期分开。
调用者先冻结原文、标签、代码和协议，再用已有独占运行器执行。
"""

from datetime import date
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, StrictStr, TypeAdapter, field_validator

from . import expression, market_risk

TASK = "reviewed_market_risk_case_diagnostic"


class ReviewedCase(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    case_id: StrictStr
    text: StrictStr
    label: Literal["absent", "present", "unresolved"]
    source_date: StrictStr | None = None

    @field_validator("case_id", "text")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("案例ID和可见文本不能为空")
        value.encode("utf-8", errors="strict")
        return value

    @field_validator("source_date")
    @classmethod
    def known_date(cls, value):
        if value is not None and date.fromisoformat(value).isoformat() != value:
            raise ValueError("已知来源日期必须为 YYYY-MM-DD；未知请用 null")
        return value


def prepare_cases(train: list[dict], cases: list[dict]):
    """校验明确分开的人工选择集合；不推断日期，不认证来源独立性。"""
    frames = []
    for records in (train, cases):
        values = TypeAdapter(list[ReviewedCase]).validate_python(records)
        if not values:
            raise ValueError("案例集合不能为空")
        frame = pd.DataFrame([x.model_dump() for x in values])
        if frame.case_id.duplicated().any():
            raise ValueError("同一集合案例ID重复")
        frames.append(frame.rename(columns={"case_id": "topic_id"}))
    training, review = frames
    if set(training.topic_id) & set(review.topic_id) or set(training.text) & set(review.text):
        raise ValueError("案例ID或精确原文跨训练与审阅集合")
    fitting = training.loc[training.label != "unresolved"]
    scoring = review.loc[review.label != "unresolved"]
    if any(int((fitting.label == label).sum()) < 3 for label in market_risk.LABELS):
        raise ValueError("训练每个类别至少三条")
    if scoring.empty:
        raise ValueError("审阅集合没有可评分标签")
    return training, review, fitting, scoring


def evaluate_reviewed_cases(train: list[dict], cases: list[dict]) -> dict:
    """只输出固定候选的开发案例表现；无时间切分或独立泛化主张。"""
    training, review, fitting, scoring = prepare_cases(train, cases)
    labels = market_risk.LABELS.copy()
    result = {
        "task": TASK,
        "status": "running",
        "evaluation_mode": "reviewed_case_diagnostic",
        "evaluation_status": "development_reuse",
        "source_chronology": "not_evaluated",
        "temporal_validation": False,
        "independent_human_validation": False,
        "fund_return_prediction": False,
        "model_exported": False,
        "auto_adoption": False,
        "labels": labels,
        "classifier_class_weight": None,
        "candidate_set": "fixed_reviewed_market_risk_cases",
        "training_class_weights": dict.fromkeys(labels, 1.0),
        "train_sha256": expression._hash(training),
        "review_sha256": expression._hash(review),
        "review_case_ids": review.topic_id.tolist(),
        "unresolved_case_ids": review.loc[review.label == "unresolved", "topic_id"].tolist(),
        "coverage": {
            "train_total": len(training),
            "train_labeled": len(fitting),
            "review_total": len(review),
            "review_labeled": len(scoring),
            "train_labels": training.label.value_counts().to_dict(),
            "review_labels": review.label.value_counts().to_dict(),
            "review_unknown_dates": int(review.source_date.isna().sum()),
        },
        "candidates": [],
    }
    result = expression._fit_and_score(
        fitting,
        scoring,
        result,
        labels=labels,
        class_weight=None,
        candidates=market_risk.CANDIDATES,
    )
    for candidate in result["candidates"]:
        for prediction in candidate["predictions"]:
            prediction["case_id"] = prediction.pop("topic_id")
    return result
