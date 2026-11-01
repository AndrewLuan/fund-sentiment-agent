"""把固定的投资表达分类器输出接到日频档案研究，不生成正式舆情快照。

prepare_daily 使用 expression._frame 验证既定训练标签，复用共享 ComplementNB
和 forum_archive.daily_forum_text 的日期、原文及重复保留规则。仅接受晚于全部
训练日期的 main 原文，按训练时相同的前1000字符计算概率；拒绝跨集合主题/原文
重叠和缺少类别，不用后续标签拟合。概率与数量通过 pandas 按来源日期聚合。
返回每日原文、原始概率均值、log1p数量、逐帖概率和训练身份；词表与IDF只在
固定训练文本学习。未知训练标签保留在身份统计，拟合时排除。重复帖子照常计数，
没有无帖子日填零、阈值筛选、情绪方向推断、网络、文件或模型导出。运行外壳负责
来源版本、协议冻结、时限和保存；历史可用时间仍是假设，概率不是恐慌程度。
"""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .attitude import build_candidate
from .expression import LABELS, _frame, _hash
from .forum_archive import daily_forum_text


def prepare_daily(train: pd.DataFrame, events: pd.DataFrame) -> dict:
    training = _frame(train)
    fitting = training.loc[training.label != "unresolved"]
    if any(int((fitting.label == label).sum()) < 3 for label in LABELS):
        raise ValueError("训练每类至少三条")
    if events.empty or not events.part.eq("main").all():
        raise ValueError("仅接收非空main事件")
    frame = events.copy()
    # 复用已有时间/来源验证；保留原事件顺序供逐条概率交接。
    daily_forum_text(frame)
    frame["source_date"] = (
        pd.to_datetime(frame.assumed_source_available_at, utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.strftime("%Y-%m-%d")
    )
    if frame.source_date.min() <= training.source_date.max():
        raise ValueError("事件须晚于全部分类训练日期")
    frame["text"] = frame.text.str.slice(0, 1000)
    if not frame.text.str.strip().ne("").all():
        raise ValueError("事件原文不能为空")
    if set(training.topic_id) & set(frame.topic_id) or set(training.text) & set(frame.text):
        raise ValueError("训练与事件主题或原文重叠")
    with threadpool_limits(limits=1):
        model = build_candidate("char_tfidf_complement").fit(fitting.text, fitting.label)
        classes = list(model.classes_)
        if set(classes) != set(LABELS):
            raise ValueError("拟合类别不符")
        probabilities = model.predict_proba(frame.text)[:, [classes.index(x) for x in LABELS]]
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("分类概率无效")
    frame["expression_probability"] = probabilities[:, LABELS.index("investor_expression")]
    daily = daily_forum_text(frame)
    averages = frame.groupby("source_date").expression_probability.mean()
    daily["expression_probability_mean"] = daily.source_date.dt.strftime("%Y-%m-%d").map(averages)
    daily["expression_log_posts"] = np.log1p(daily.event_count)
    vectorizer = model.named_steps["text"]
    return {
        "status": "completed",
        "task": "archival_expression_features",
        "train_sha256": _hash(training),
        "training_rows": len(training),
        "resolved_training_rows": len(fitting),
        "last_training_date": training.source_date.max(),
        "labels": LABELS.copy(),
        "vocabulary_sha256": sha256(
            json.dumps(
                [(word, int(index)) for word, index in sorted(vectorizer.vocabulary_.items())]
            ).encode()
        ).hexdigest(),
        "daily": json.loads(
            daily.to_json(orient="records", date_format="iso", double_precision=15)
        ),
        "events": [
            {
                "topic_id": int(row.topic_id),
                "line": int(row.line),
                "raw_line_sha256": row.raw_line_sha256,
                "source_date": row.source_date,
                "text_sha256": sha256(row.text.encode()).hexdigest(),
                "probabilities": probability.tolist(),
            }
            for row, probability in zip(frame.itertuples(), probabilities, strict=True)
        ],
        "source_chronology": "unverified_archive_assumption",
        "evaluation_status": "development_reuse",
        "model_exported": False,
        "fund_return_prediction": False,
    }
