"""复用 cnsenti 的正负词频计数，为档案研究提供无 LLM 的文本统计。

count_lexicon_texts 接收原样文本和显式正负词表，返回顺序不变的计数及输入哈希。
_validate 拒绝未知文本、含空白的词条和未声明的极性冲突；不修剪或去重输入。
_worker 在独立 Python 子进程内使用 cnsenti.Sentiment.sentiment_count，临时写入
自定义词表后删除，避免 jieba 全局用户词典跨调用累积。它不下载数据、不训练模型。
子进程失败或超时整体报错，不生成空文本或零情绪作为替代。调用者另行保留来源、
时间与词典版本依据；计数不认证历史可用性，也不直接接入正式预测或账本情绪标注。
words 保留上游的分词数量（含标点、空白），不是自然语言词数。只计字面词频，
不调用 sentiment_calculate，不解释否定、反讽或情绪对应的收益方向。
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal


def _encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _validate(texts, positive, negative, overlap_policy):
    if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
        raise ValueError("texts 必须是字符串列表；未知文本不能替换为空字符串")
    for name, terms in (("positive", positive), ("negative", negative)):
        if not isinstance(terms, list) or not terms:
            raise ValueError(f"{name} 必须是非空词条列表")
        if any(
            not isinstance(term, str) or not term or any(char.isspace() for char in term)
            for term in terms
        ):
            raise ValueError(f"{name} 词条必须是无空白的非空字符串；须先显式记录格式转换")
    if overlap_policy not in ("reject", "positive_first"):
        raise ValueError("overlap_policy 必须是 reject 或 positive_first")
    overlap = sorted(set(positive) & set(negative))
    if overlap and overlap_policy == "reject":
        raise ValueError(f"正负词典含 {len(overlap)} 个重叠词；须显式声明冲突处理规则")
    return overlap


def count_lexicon_texts(
    texts: list[str],
    *,
    positive: list[str],
    negative: list[str],
    overlap_policy: Literal["reject", "positive_first"] = "reject",
    timeout: float = 120,
) -> dict:
    """整批复用库计数；重复文本和词条保留，positive_first 是上游 if/elif 语义。"""
    overlap = _validate(texts, positive, negative, overlap_policy)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout 必须是有限正数")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout 必须是有限正数")
    payload = {"texts": texts, "positive": positive, "negative": negative}
    raw = _encode(payload)
    completed = subprocess.run(
        [sys.executable, "-m", "fund_research.lexicon"],
        input=raw,
        capture_output=True,
        timeout=timeout,
        check=True,
    )
    result = json.loads(completed.stdout)
    counts = result["counts"]
    if len(counts) != len(texts) or any(
        set(row) != {"words", "sentences", "pos", "neg"}
        or any(type(value) is not int or value < 0 for value in row.values())
        or row["pos"] + row["neg"] > row["words"]
        for row in counts
    ):
        raise ValueError("词频子进程返回不完整或无效的计数")
    return {
        **result,
        "provenance": {
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "positive_sha256": hashlib.sha256(_encode(positive)).hexdigest(),
            "negative_sha256": hashlib.sha256(_encode(negative)).hexdigest(),
            "positive_rows": len(positive),
            "negative_rows": len(negative),
            "overlap_policy": overlap_policy,
            "overlap_terms": overlap,
            "counter": "cnsenti.Sentiment.sentiment_count",
            "merge_builtin_lexicon": False,
            "retain_repeated_texts": True,
            "token_count_includes_whitespace_and_punctuation": True,
            "historical_availability": "not_established_by_counting",
        },
    }


def _worker() -> None:
    """只在子进程调用；自定义词典由本函数写入，不能传入任意 pickle。"""
    from cnsenti import Sentiment

    payload = json.loads(sys.stdin.buffer.read())
    _validate(payload["texts"], payload["positive"], payload["negative"], "positive_first")
    with TemporaryDirectory(prefix="fund-lexicon-") as directory:
        root = Path(directory)
        for name in ("positive", "negative"):
            (root / name).write_text("\n".join(payload[name]), encoding="utf-8")
        counter = Sentiment(
            pos=str(root / "positive"),
            neg=str(root / "negative"),
            merge=False,
            encoding="utf-8",
        )
        counts = [counter.sentiment_count(text) for text in payload["texts"]]
    sys.stdout.buffer.write(
        _encode(
            {
                "counts": counts,
                "versions": {name: version(name) for name in ("cnsenti", "jieba", "numpy")},
            }
        )
    )


if __name__ == "__main__":
    _worker()
