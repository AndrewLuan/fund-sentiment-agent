"""用合成词表验证 cnsenti 适配的真实行为、批次隔离与失败边界。

真实子进程检查负面自定义词生效、重复文本保留、空白分母、冲突词显式处理，
以及不同词典调用之间不共享 jieba 用户词状态。其余测试在启动前阻断未知输入，
或模拟子进程超时/失败/损坏结果，确认不能把失败变为零值；不联网、不训练。
可选命中追踪不得改变原计数或默认输入哈希，重复与正优先冲突保持可核对。
"""

import hashlib
import json
import subprocess

import pytest

from fund_research import lexicon


def test_custom_dictionary_counts_preserve_duplicates_and_literal_semantics():
    result = lexicon.count_lexicon_texts(
        ["正向测试词 负向测试词", "正向测试词 负向测试词", "", "不正向测试词", " \n"],
        positive=["正向测试词", "正向测试词"],
        negative=["负向测试词"],
    )
    rows = result["counts"]
    assert rows[0] == rows[1] == {"words": 3, "sentences": 1, "pos": 1, "neg": 1}
    assert rows[2] == {"words": 0, "sentences": 0, "pos": 0, "neg": 0}
    assert rows[3]["pos"] == 1  # 字面词频不把否定自动转换为负面。
    assert rows[4]["words"] == 2 and rows[4]["pos"] == rows[4]["neg"] == 0
    assert result["provenance"]["positive_rows"] == 2
    assert result["versions"]["cnsenti"] == "0.0.7"


def test_batches_do_not_share_jieba_dictionary():
    first = lexicon.count_lexicon_texts(
        ["正向测试词负向测试词"], positive=["正向测试词负向测试词"], negative=["其他测试词"]
    )
    second = lexicon.count_lexicon_texts(
        ["正向测试词负向测试词"], positive=["正向测试词"], negative=["负向测试词"]
    )
    assert first["counts"][0]["words"] == 1
    assert second["counts"] == [{"words": 2, "sentences": 1, "pos": 1, "neg": 1}]
    assert first["provenance"]["input_sha256"] != second["provenance"]["input_sha256"]


def test_overlap_requires_explicit_choice():
    with pytest.raises(ValueError, match="重叠词"):
        lexicon.count_lexicon_texts(
            ["冲突测试词"], positive=["冲突测试词"], negative=["冲突测试词"]
        )
    result = lexicon.count_lexicon_texts(
        ["冲突测试词"],
        positive=["冲突测试词"],
        negative=["冲突测试词"],
        overlap_policy="positive_first",
    )
    assert result["counts"][0]["pos"] == 1 and result["counts"][0]["neg"] == 0
    assert result["provenance"]["overlap_terms"] == ["冲突测试词"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"texts": [None]},
        {"texts": "上涨"},
        {"positive": []},
        {"negative": [None]},
        {"positive": [""]},
        {"positive": [" 上涨"]},
        {"negative": ["下跌\n"]},
        {"positive": ["股价 上涨"]},
        {"overlap_policy": "ignore"},
        {"timeout": 0},
        {"timeout": float("inf")},
        {"timeout": float("nan")},
        {"timeout": True},
        {"include_matches": 1},
        {"include_matches": None},
        {"include_matches": "true"},
    ],
)
def test_invalid_inputs_fail_before_worker(monkeypatch, overrides):
    def forbidden(*args, **kwargs):
        pytest.fail("不合法输入不能启动子进程")

    monkeypatch.setattr(lexicon.subprocess, "run", forbidden)
    arguments = {"texts": ["上涨"], "positive": ["上涨"], "negative": ["下跌"]}
    arguments.update(overrides)
    with pytest.raises(ValueError):
        lexicon.count_lexicon_texts(**arguments)


@pytest.mark.parametrize(
    "failure", [subprocess.TimeoutExpired("worker", 1), subprocess.CalledProcessError(1, "worker")]
)
def test_worker_failure_not_replaced_with_zero(monkeypatch, failure):
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(lexicon.subprocess, "run", fail)
    with pytest.raises(type(failure)):
        lexicon.count_lexicon_texts(["上涨"], positive=["上涨"], negative=["下跌"])


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"words": 1, "sentences": 1, "pos": 2, "neg": 0}],
        [{"words": True, "sentences": 1, "pos": 1, "neg": 0}],
    ],
)
def test_incomplete_or_invalid_worker_counts_fail(monkeypatch, rows):
    monkeypatch.setattr(
        lexicon.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess([], 0, json.dumps({"counts": rows})),
    )
    with pytest.raises(ValueError, match="无效的计数"):
        lexicon.count_lexicon_texts(["上涨"], positive=["上涨"], negative=["下跌"])


def test_optional_matches_preserve_counts_repetition_and_default_identity():
    payload = {
        "texts": ["上涨 下跌 上涨 冲突", ""],
        "positive": ["上涨", "冲突"],
        "negative": ["下跌", "冲突"],
    }
    plain = lexicon.count_lexicon_texts(**payload, overlap_policy="positive_first")
    traced = lexicon.count_lexicon_texts(
        **payload, overlap_policy="positive_first", include_matches=True
    )
    assert traced["counts"] == plain["counts"]
    assert "matched_terms" not in plain
    assert (
        plain["provenance"]["input_sha256"] == hashlib.sha256(lexicon._encode(payload)).hexdigest()
    )
    assert traced["provenance"]["input_sha256"] != plain["provenance"]["input_sha256"]
    assert traced["matched_terms"] == [
        {"pos": ["上涨", "上涨", "冲突"], "neg": ["下跌"]},
        {"pos": [], "neg": []},
    ]


@pytest.mark.parametrize(
    "matches",
    [
        None,
        [],
        [{"pos": [], "neg": []}],
        [{"pos": ["未知"], "neg": []}],
        [{"pos": ["上涨"], "neg": [], "extra": []}],
    ],
)
def test_invalid_match_trace_rejected(monkeypatch, matches):
    output = {
        "counts": [{"words": 1, "sentences": 1, "pos": 1, "neg": 0}],
        "matched_terms": matches,
    }
    monkeypatch.setattr(
        lexicon.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess([], 0, json.dumps(output)),
    )
    with pytest.raises(ValueError, match="命中词"):
        lexicon.count_lexicon_texts(
            ["上涨"], positive=["上涨"], negative=["下跌"], include_matches=True
        )
