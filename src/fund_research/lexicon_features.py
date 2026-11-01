"""将已完成的标题关联与词频计数转换为固定数值特征，不调用模型或网络。

build_lexicon_features 校验两份同顺序输入、原行数量和空日语义，保留基金日期键。
VOLUME_FEATURES 描述标题量及上游 token 量；POLARITY_FEATURES 描述命中词的正负
平衡与占 token 比例。numpy 负责变换；未知极性保留 NaN，留给训练折内填补。
此处不证明计数与文本内容一致，调用者必须绑定 lexicon.py 的输入哈希及原行引用。
重复标题不去除；source_row_present 只表示声明子集完整，不表示全网覆盖。
"""

import numpy as np
import pandas as pd

VOLUME_FEATURES = ("lex_log_titles", "lex_log_tokens")
POLARITY_FEATURES = ("lex_balance", "lex_hit_rate")


def build_lexicon_features(rows: list[dict], counts: list[dict]) -> pd.DataFrame:
    """按位置关联已核验的计数；缺失、负数或不一致输入整体拒绝。"""
    if not isinstance(rows, list) or not isinstance(counts, list) or len(rows) != len(counts):
        raise ValueError("标题与计数必须是等长列表")
    output = []
    for row, count in zip(rows, counts, strict=True):
        if row.get("source_row_present") is not True or not isinstance(row.get("daily_text"), str):
            raise ValueError("来源或原文未知，不能编码为零")
        n = row.get("title_count")
        refs = row.get("source_row_refs")
        if type(n) is not int or n < 0 or not isinstance(refs, list) or len(refs) != n:
            raise ValueError("标题数必须与原行引用数量一致")
        if set(count) != {"words", "sentences", "pos", "neg"} or any(
            type(value) is not int or value < 0 for value in count.values()
        ):
            raise ValueError("词频必须是非负整数")
        words, pos, neg = (count[key] for key in ("words", "pos", "neg"))
        if pos + neg > words:
            raise ValueError("极性命中不能超过 token 数")
        if n == 0 and (row["daily_text"] != "" or any(count.values())):
            raise ValueError("零标题日必须为空原文和全零计数")
        if n > 0 and (not row["daily_text"].strip() or words == 0):
            raise ValueError("有标题日不能缺少文本或 token")
        if not isinstance(row.get("fund_code"), str) or not row["fund_code"].strip():
            raise ValueError("缺少基金代码")
        day = pd.Timestamp(row.get("base_nav_date"))
        if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
            raise ValueError("基础净值日期必须是无时区的有效日期")
        hits = pos + neg
        output.append(
            {
                "fund_code": row["fund_code"],
                "base_nav_date": day,
                "lex_log_titles": np.log1p(n),
                "lex_log_tokens": np.log1p(words),
                "lex_balance": (pos - neg) / hits if hits else np.nan,
                "lex_hit_rate": hits / words if words else np.nan,
            }
        )
    frame = pd.DataFrame(
        output, columns=["fund_code", "base_nav_date", *VOLUME_FEATURES, *POLARITY_FEATURES]
    )
    if frame.duplicated(["fund_code", "base_nav_date"]).any():
        raise ValueError("基金日期键重复")
    return frame
