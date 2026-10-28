"""用合成检索日志验证追加账本与证据关联，不执行搜索、网络或真实基金研究。

search_setup 提供可控时钟和临时账本；search_input 保留重复 URL 与原查询。
测试覆盖完成/部分失败/失败契约、方法登记顺序、重复执行独立身份与实际登记时间，
以及证据引用的 UUID、严格序号、URL、查询、获取时间和锁内验证后追加。
旧证据缺少检索字段仍可读取与新增；摘要必须由调用者显式提供，不自动生成正文。
原始工具文本测试核对 Unicode/CRLF 精确保留、严格 UTF-8 字节上限与账本派生指纹，
区分旧记录/未提供/空字符串，拒绝非法 Unicode、非字符串和伪造指纹；原结果序号不变。
依赖 models 的 Pydantic 类型、Ledger 的 jsonlines/filelock 和 pytest 临时目录，
全部数据均为固定合成值；仅向 tmp_path 追加 JSONL，无外部服务或模型调用。
"""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from uuid import UUID, uuid4

import jsonlines
import pytest
from pydantic import ValidationError

from fund_research.ledger import Ledger
from fund_research.models import (
    MAX_RAW_RESPONSE_BYTES,
    Evidence,
    EvidenceInput,
    SearchRun,
    SearchRunInput,
)


@pytest.fixture
def search_setup(tmp_path):
    clock = [datetime(2026, 10, 28, 12, tzinfo=timezone.utc)]
    store = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    return store, clock


@pytest.fixture
def search_input():
    return {
        "provider": "codex-search",
        "query": " 行业 情绪 ",
        "started_at": "2026-10-28T11:00:00Z",
        "completed_at": "2026-10-28T11:00:03Z",
        "outcome": "completed",
        "results": [
            {"url": "https://example.com/post", "title": "合成标题", "snippet": "返回的摘要"},
            {"url": "https://example.com/post", "snippet": "重复 URL 的另一条摘要"},
        ],
        "parameters": {"limit": 5, "filters": {"language": "zh", "days": [1, 2]}, "page": None},
    }


def _evidence(run, **overrides):
    values = {
        "url": run.results[0].url,
        "content": run.results[0].snippet,
        "query": run.query,
        "observed_at": run.completed_at,
        "search_run_id": run.search_run_id,
        "search_result_index": 0,
        "source_kind": "search_snippet",
    }
    values.update(overrides)
    return EvidenceInput.model_validate(values)


def test_repeated_runs_and_results_are_preserved(search_setup, search_input):
    store, clock = search_setup
    request = SearchRunInput.model_validate(search_input)
    first = store.add_search_run(request)
    clock[0] += timedelta(seconds=1)
    second = store.add_search_run(request)
    assert isinstance(first.search_run_id, UUID)
    assert first.search_run_id != second.search_run_id
    assert second.recorded_at == clock[0] > first.recorded_at
    assert len(first.results) == 2 and first.results[0].url == first.results[1].url
    assert first.results[1].title == ""
    assert first.query == search_input["query"]
    saved = store.records("search_runs")
    assert [row["search_run_id"] for row in saved] == [
        str(first.search_run_id),
        str(second.search_run_id),
    ]
    assert SearchRun.model_validate(saved[0]) == first
    assert saved[0]["parameters"] == search_input["parameters"]
    assert all(len(row["results"]) == 2 for row in saved)
    assert store.records("evidence") == []


@pytest.mark.parametrize(
    ("outcome", "error", "keep_results"),
    [
        ("completed", None, False),
        ("partial", "工具只显示部分结果", True),
        ("failed", "超时", False),
    ],
)
def test_execution_outcomes_keep_caller_reported_state(
    search_setup, search_input, outcome, error, keep_results
):
    store, _ = search_setup
    values = {**search_input, "outcome": outcome, "error": error}
    if not keep_results:
        values["results"] = []
    result = store.add_search_run(SearchRunInput.model_validate(values))
    assert result.outcome == outcome and result.error == error
    assert bool(result.results) is keep_results
    assert store.records("search_runs")[0] == result.model_dump(mode="json")


@pytest.mark.parametrize(
    "override",
    [
        {"provider": ""},
        {"provider": " \n"},
        {"query": "\t"},
        {"started_at": "2026-10-28T11:00:04Z"},
        {"started_at": "2026-10-28T11:00:00"},
        {"completed_at": "2026-10-28T11:00:03"},
        {"outcome": "completed", "error": ""},
        {"outcome": "completed", "error": "有错误"},
        {"outcome": "partial"},
        {"outcome": "partial", "error": " \t"},
        {"outcome": "failed", "results": []},
        {"outcome": "failed", "error": "超时"},
        {"results": [{"url": "file:///local/page"}]},
        {"parameters": {"not_json": object()}},
        {"search_run_id": str(uuid4())},
        {"recorded_at": "2026-10-28T11:00:03Z"},
    ],
)
def test_search_input_rejects_inconsistent_or_unrecordable_values(search_input, override):
    with pytest.raises(ValidationError):
        SearchRunInput.model_validate({**search_input, **override})


def test_future_search_completion_is_not_appended(search_setup, search_input):
    store, clock = search_setup
    request = SearchRunInput.model_validate(
        {**search_input, "completed_at": clock[0] + timedelta(seconds=1)}
    )
    with pytest.raises(ValueError, match="完成时间不能在未来"):
        store.add_search_run(request)
    assert store.records("search_runs") == []


def test_search_method_must_exist_before_execution(search_setup, search_input):
    store, clock = search_setup
    with pytest.raises(ValueError, match="方法不存在"):
        store.add_search_run(
            SearchRunInput.model_validate({**search_input, "method_id": "unknown"})
        )
    late = store.add_method(name="late", hypothesis="合成检索方法", files={"search.md": "后来修改"})
    with pytest.raises(ValueError, match="开始时间之前或同时"):
        store.add_search_run(
            SearchRunInput.model_validate({**search_input, "method_id": late.method_id})
        )
    assert store.records("search_runs") == []
    clock[0] = datetime(2026, 10, 28, 11, tzinfo=timezone.utc)
    method = store.add_method(
        name="ready", hypothesis="合成检索方法", files={"search.md": "预先指定"}
    )
    clock[0] += timedelta(hours=1)
    result = store.add_search_run(
        SearchRunInput.model_validate({**search_input, "method_id": method.method_id})
    )
    assert result.method_id == method.method_id
    assert result.started_at == method.recorded_at


@pytest.mark.parametrize("outcome", ["completed", "partial"])
def test_evidence_links_exact_result_and_keeps_explicit_snippet(
    search_setup, search_input, outcome
):
    store, _ = search_setup
    run = store.add_search_run(
        SearchRunInput.model_validate(
            {
                **search_input,
                "outcome": outcome,
                "error": "部分结果" if outcome == "partial" else None,
            }
        )
    )
    request = _evidence(run, search_result_index=1, content=run.results[1].snippet)
    first, second = store.add_evidence(request), store.add_evidence(request)
    assert first.evidence_id != second.evidence_id
    assert first.search_run_id == run.search_run_id and first.search_result_index == 1
    assert first.content == run.results[1].snippet
    assert first.source_kind == "search_snippet"
    assert first.observed_at == run.completed_at
    assert len(store.records("evidence")) == 2
    assert Evidence.model_validate(store.records("evidence")[0]) == first


@pytest.mark.parametrize(
    "override",
    [
        {"search_result_index": None},
        {"search_run_id": None},
        {"search_result_index": -1},
        {"search_result_index": True},
        {"search_result_index": 0.0},
        {"search_result_index": "0"},
        {"search_run_id": "not-a-uuid"},
    ],
)
def test_evidence_reference_requires_pair_and_strict_index(search_setup, search_input, override):
    store, _ = search_setup
    run = store.add_search_run(SearchRunInput.model_validate(search_input))
    with pytest.raises(ValidationError):
        _evidence(run, **override)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"search_run_id": uuid4()}, "检索记录不存在"),
        ({"search_result_index": 2}, "结果序号不存在"),
        ({"url": "https://example.com/other"}, "URL.*不一致"),
        ({"query": "行业 情绪"}, "query.*不一致"),
        ({"observed_at": "2026-10-28T11:00:02Z"}, "早于引用的检索完成时间"),
        ({"observed_at": "2026-10-28T12:00:01Z"}, "获取时间不能在未来"),
    ],
)
def test_invalid_search_reference_leaves_evidence_unchanged(
    search_setup, search_input, override, message
):
    store, _ = search_setup
    run = store.add_search_run(SearchRunInput.model_validate(search_input))
    with pytest.raises(ValueError, match=message):
        store.add_evidence(_evidence(run, **override))
    assert store.records("evidence") == []
    assert len(store.records("search_runs")) == 1


def test_failed_run_has_no_result_to_link(search_setup, search_input):
    store, clock = search_setup
    run = store.add_search_run(
        SearchRunInput.model_validate(
            {**search_input, "outcome": "failed", "results": [], "error": "工具错误"}
        )
    )
    request = EvidenceInput(
        url="https://example.com/post",
        content="独立获得的文字",
        query=run.query,
        observed_at=clock[0],
        search_run_id=run.search_run_id,
        search_result_index=0,
    )
    with pytest.raises(ValueError, match="结果序号不存在"):
        store.add_evidence(request)
    assert store.records("evidence") == []


def test_reference_validation_and_append_share_existing_lock(
    search_setup, search_input, monkeypatch
):
    store, _ = search_setup
    run = store.add_search_run(SearchRunInput.model_validate(search_input))
    original_read, original_append = store._read, store._append
    sequence = []

    def locked_read(name):
        assert store.lock.is_locked
        sequence.append(("read", name))
        return original_read(name)

    def locked_append(name, item):
        assert store.lock.is_locked
        sequence.append(("append", name))
        return original_append(name, item)

    monkeypatch.setattr(store, "_read", locked_read)
    monkeypatch.setattr(store, "_append", locked_append)
    store.add_evidence(_evidence(run))
    assert sequence == [("read", "search_runs"), ("append", "evidence")]


def test_legacy_evidence_without_search_reference_remains_readable(search_setup):
    store, clock = search_setup
    legacy = {
        "evidence_id": str(uuid4()),
        "recorded_at": clock[0].isoformat(),
        "observed_at": clock[0].isoformat(),
        "url": "https://example.com/old",
        "content": "旧证据",
        "query": "旧检索",
    }
    with jsonlines.open(store.root / "evidence.jsonl", mode="w") as writer:
        writer.write(legacy)
    parsed = Evidence.model_validate(store.records("evidence")[0])
    assert parsed.search_run_id is None and parsed.search_result_index is None
    added = store.add_evidence(
        EvidenceInput(
            url=parsed.url, content="直接读取的新证据", query="新查询", observed_at=clock[0]
        )
    )
    assert added.search_run_id is None and added.search_result_index is None
    assert store.records("evidence")[0] == legacy
    assert store.records("search_runs") == []


@pytest.mark.parametrize("outcome", ["completed", "partial", "failed"])
def test_raw_tool_text_preserves_unicode_crlf_and_outcome(search_setup, search_input, outcome):
    store, _ = search_setup
    raw = " \t标题😀e\u0301\r\n第二行\r\n尾行\n "
    values = {**search_input, "raw_response": raw, "outcome": outcome}
    if outcome != "completed":
        values["error"] = "工具没有完整完成"
    if outcome == "failed":
        values["results"] = []
    request = SearchRunInput.model_validate(values)
    result = store.add_search_run(request)
    encoded = raw.encode("utf-8")
    assert result.raw_response == raw
    assert result.raw_response_bytes == len(encoded) > len(raw)
    assert result.raw_response_sha256 == sha256(encoded).hexdigest()
    assert result.raw_response_sha256 != sha256(raw.replace("\r\n", "\n").encode()).hexdigest()
    saved = store.records("search_runs")[0]
    assert saved["raw_response"] == raw
    assert SearchRun.model_validate(saved) == result
    assert request.raw_response == raw
    assert saved["results"] == [item.model_dump(mode="json") for item in request.results]


def test_legacy_missing_none_and_empty_raw_response_remain_distinct(search_setup, search_input):
    store, clock = search_setup
    legacy = {
        **search_input,
        "search_run_id": str(uuid4()),
        "recorded_at": clock[0].isoformat(),
    }
    with jsonlines.open(store.root / "search_runs.jsonl", mode="w") as writer:
        writer.write(legacy)
    parsed = SearchRun.model_validate(store.records("search_runs")[0])
    assert parsed.raw_response is parsed.raw_response_sha256 is parsed.raw_response_bytes is None
    missing = store.add_search_run(SearchRunInput.model_validate(search_input))
    explicit_none = store.add_search_run(
        SearchRunInput.model_validate({**search_input, "raw_response": None})
    )
    empty = store.add_search_run(
        SearchRunInput.model_validate({**search_input, "raw_response": ""})
    )
    for result in (missing, explicit_none):
        assert (
            result.raw_response is result.raw_response_sha256 is result.raw_response_bytes is None
        )
    assert empty.raw_response == "" and empty.raw_response_bytes == 0
    assert empty.raw_response_sha256 == sha256(b"").hexdigest()
    assert store.records("search_runs")[0] == legacy
    assert "raw_response" not in store.records("search_runs")[0]


@pytest.mark.parametrize("character", ["a", "😀"])
def test_raw_response_limit_is_exact_utf8_bytes(search_setup, search_input, character):
    store, _ = search_setup
    raw = character * (MAX_RAW_RESPONSE_BYTES // len(character.encode("utf-8")))
    result = store.add_search_run(
        SearchRunInput.model_validate({**search_input, "raw_response": raw})
    )
    assert result.raw_response_bytes == 1024 * 1024
    assert store.records("search_runs")[0]["raw_response"] == raw
    with pytest.raises(ValidationError, match="1 MiB"):
        SearchRunInput.model_validate({**search_input, "raw_response": raw + "é"})
    assert len(store.records("search_runs")) == 1


@pytest.mark.parametrize("raw", [b"text", bytearray(b"text"), 123, True, [], {}])
def test_raw_response_requires_a_strict_string(search_input, raw):
    with pytest.raises(ValidationError):
        SearchRunInput.model_validate({**search_input, "raw_response": raw})


@pytest.mark.parametrize("raw", ["\ud800", "\udfff", "\ud83d\ude00"])
def test_raw_response_rejects_invalid_unicode_surrogates(search_input, raw):
    with pytest.raises(ValidationError, match="严格编码为 UTF-8"):
        SearchRunInput.model_validate({**search_input, "raw_response": raw})


@pytest.mark.parametrize(
    "derived",
    [
        {"raw_response_bytes": 0},
        {"raw_response_sha256": "a" * 64},
        {"raw_response_bytes": None},
        {"raw_response_sha256": None},
    ],
)
def test_input_cannot_supply_derived_response_metadata(search_input, derived):
    with pytest.raises(ValidationError, match="Extra inputs"):
        SearchRunInput.model_validate({**search_input, **derived})


@pytest.mark.parametrize(
    "changes",
    [
        {"raw_response_bytes": True},
        {"raw_response_bytes": -1},
        {"raw_response_bytes": 0.0},
        {"raw_response_bytes": "0"},
        {"raw_response_bytes": 999},
        {"raw_response_bytes": None},
        {"raw_response_sha256": "a" * 64},
        {"raw_response_sha256": b"a" * 64},
        {"raw_response_sha256": None},
        {"raw_response": None},
        {"raw_response": "changed"},
    ],
)
def test_stored_model_rejects_mismatched_or_invalid_fingerprints(
    search_setup, search_input, changes
):
    store, _ = search_setup
    saved = store.add_search_run(
        SearchRunInput.model_validate({**search_input, "raw_response": "原文😀"})
    ).model_dump(mode="json")
    with pytest.raises(ValidationError):
        SearchRun.model_validate({**saved, **changes})


@pytest.mark.parametrize("raw,coercible_size", [("", False), ("a", True), ("a", 1.0), ("a", "1")])
def test_stored_byte_count_is_strict_even_when_coercion_would_match(
    search_setup, search_input, raw, coercible_size
):
    store, _ = search_setup
    saved = store.add_search_run(
        SearchRunInput.model_validate({**search_input, "raw_response": raw})
    ).model_dump(mode="json")
    with pytest.raises(ValidationError, match="raw_response_bytes"):
        SearchRun.model_validate({**saved, "raw_response_bytes": coercible_size})


@pytest.mark.parametrize("raw", ["\ud800", "a" * (1024 * 1024 + 1)])
def test_invalid_raw_response_cannot_append_even_when_model_validation_was_bypassed(
    search_setup, search_input, raw
):
    store, _ = search_setup
    request = SearchRunInput.model_validate(search_input)
    store.add_search_run(request)
    path = store.root / "search_runs.jsonl"
    previous = path.read_bytes()
    with pytest.raises(ValueError):
        store.add_search_run(request.model_copy(update={"raw_response": raw}))
    assert path.read_bytes() == previous
    assert len(store.records("search_runs")) == 1


def test_raw_response_does_not_parse_reorder_or_change_evidence_result_indices(
    search_setup, search_input
):
    store, _ = search_setup
    raw = "额外可见 URL: https://example.com/extra\n原结果 URL 重复出现：https://example.com/post\n"
    run = store.add_search_run(SearchRunInput.model_validate({**search_input, "raw_response": raw}))
    assert len(run.results) == 2 and run.results[0].url == run.results[1].url
    evidence = store.add_evidence(
        _evidence(run, search_result_index=1, content=run.results[1].snippet)
    )
    assert evidence.search_result_index == 1 and evidence.content == "重复 URL 的另一条摘要"
    assert store.records("search_runs")[0]["raw_response"] == raw
    assert store.records("evidence")[0]["search_result_index"] == 1
