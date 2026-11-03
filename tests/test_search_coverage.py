"""验证检索概览的真实边界，不把查询平台或错误页推断为已读人群。

run生成重复URL、合并查询与失败调用；测试核对精确域名、时间交集、UUID选择及
未选记录对输入哈希的影响。CLI用临时Ledger登记记录，验证只读与错误退出。
所有数据均为合成，不调用网页、金融接口或LLM，也不测试固定报告措辞。
"""

import copy
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.coverage import summarize_search_coverage
from fund_research.ledger import Ledger
from fund_research.models import SearchRun, SearchRunInput

AS_OF = "2020-01-02T12:00:00Z"
SINCE = "2020-01-02T10:00:00Z"


def run(identity, urls=(), **extra):
    return {
        "search_run_id": str(UUID(int=identity)),
        "provider": "synthetic",
        "query": "site:one.example OR site:two.example",
        "parameters": {
            "search_query": [
                {"q": "first", "domains": ["one.example"]},
                {"q": "second", "domains": ["two.example"]},
            ]
        },
        "started_at": "2020-01-02T09:00:00Z",
        "completed_at": SINCE,
        "recorded_at": AS_OF,
        "outcome": "completed",
        "results": [{"url": url, "title": "Visible result"} for url in urls],
        **extra,
    }


def test_merged_query_results_remain_exact_hosts_with_repeats_and_failures():
    raw = "Saved tool output is not proof that a URL body was read."
    records = [
        run(
            1,
            ["https://one.example/post"] * 2 + ["https://www.one.example/post"],
            raw_response=raw,
            raw_response_sha256=sha256(raw.encode()).hexdigest(),
            raw_response_bytes=len(raw.encode()),
        ),
        run(
            2, ["https://one.example/error"], outcome="partial", error="Error page, body unreadable"
        ),
        run(3, outcome="failed", error="Fetch failed"),
        run(4),
    ]
    original = copy.deepcopy(records)
    report = summarize_search_coverage(records, as_of=AS_OF)
    assert report["summary"] == {
        "search_runs": 4,
        "result_entries": 4,
        "runs_without_results": 2,
        "runs_with_raw_response": 1,
        "outcomes": {"completed": 2, "partial": 1, "failed": 1},
    }
    assert report["by_source_host"] == [
        {"source_host": "one.example", "result_entries": 3, "search_runs": 2},
        {"source_host": "www.one.example", "result_entries": 1, "search_runs": 1},
    ]
    assert report["runs"][0]["parameters"] == records[0]["parameters"]
    assert report["runs"][1]["error"] == records[1]["error"]
    assert report["runs"][2]["by_source_host"] == []
    # 只有参数提到two.example；不能伪造该平台的返回或把错误URL过滤掉。
    assert all(row["source_host"] != "two.example" for row in report["by_source_host"])
    report["runs"][0]["parameters"]["search_query"].clear()
    assert records == original


def test_explicit_ids_intersect_completed_and_recorded_times_and_keep_input_order():
    records = [
        run(1),
        run(2, recorded_at="2020-01-03T00:00:00Z"),
        run(3, completed_at="2020-01-03T00:00:00Z", recorded_at="2020-01-03T01:00:00Z"),
        run(4, completed_at="2020-01-02T09:59:59Z"),
        run(5),
    ]
    report = summarize_search_coverage(
        records,
        as_of="2020-01-02T20:00:00+08:00",
        completed_since=SINCE,
        search_run_ids=[row["search_run_id"] for row in reversed(records)],
    )
    assert report["selected_search_run_ids"] == [
        records[0]["search_run_id"],
        records[4]["search_run_id"],
    ]
    assert report["excluded_records"] == 3
    one = summarize_search_coverage(
        records, as_of=AS_OF, search_run_ids=[records[1]["search_run_id"]]
    )
    assert one["summary"]["search_runs"] == 0
    assert one["input_records_sha256"] == report["input_records_sha256"]
    records[1]["query"] = "changed excluded query"
    changed = summarize_search_coverage(records, as_of=AS_OF)
    assert changed["input_records_sha256"] != report["input_records_sha256"]


@pytest.mark.parametrize(
    "selection",
    [
        [],
        ["invalid"],
        [str(UUID(int=9))],
        [str(UUID(int=1)), str(UUID(int=1))],
        ["00000000-0000-0000-0000-00000000000A", "00000000-0000-0000-0000-00000000000a"],
    ],
)
def test_invalid_explicit_ids_rejected(selection):
    with pytest.raises(ValueError):
        summarize_search_coverage([run(1), run(10)], as_of=AS_OF, search_run_ids=selection)


def test_invalid_input_and_time_are_not_hidden_by_selection():
    with pytest.raises(ValueError, match="不能重复"):
        summarize_search_coverage([run(1), run(1)], as_of=AS_OF)
    with pytest.raises(ValueError):
        summarize_search_coverage([], as_of="2020-01-02T12:00:00")
    with pytest.raises(ValueError):
        summarize_search_coverage([], as_of=AS_OF, completed_since="2020-01-03T00:00:00Z")
    with pytest.raises(ValueError):
        summarize_search_coverage(
            [run(1), run(2, raw_response="tampered")],
            as_of=AS_OF,
            search_run_ids=[str(UUID(int=1))],
        )
    empty = summarize_search_coverage([], as_of=AS_OF)
    assert empty["runs"] == empty["by_source_host"] == empty["selected_search_run_ids"] == []
    assert empty["summary"]["result_entries"] == 0
    model = SearchRun.model_validate(run(1))
    assert summarize_search_coverage([model], as_of=AS_OF)["summary"]["search_runs"] == 1


def test_cli_reads_selected_calls_without_changing_ledger(tmp_path):
    ledger = Ledger(tmp_path, clock=lambda: datetime(2020, 1, 2, 12, tzinfo=timezone.utc))
    payload = run(1, ["https://one.example/post"])
    del payload["search_run_id"], payload["recorded_at"]
    first = ledger.add_search_run(SearchRunInput.model_validate(payload))
    second = ledger.add_search_run(SearchRunInput.model_validate(payload))
    path = tmp_path / "search_runs.jsonl"
    before = path.read_bytes()
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    args = [
        "--config",
        str(config),
        "--data-dir",
        str(tmp_path),
        "search-coverage",
        "--as-of",
        AS_OF,
    ]
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            *args,
            "--completed-since",
            SINCE,
            "--search-run-id",
            str(second.search_run_id),
            "--search-run-id",
            str(first.search_run_id),
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["selected_search_run_ids"] == [
        str(first.search_run_id),
        str(second.search_run_id),
    ]
    missing = runner.invoke(app, [*args, "--search-run-id", str(UUID(int=99))])
    assert missing.exit_code != 0 and "检索ID不存在" in missing.output
    naive = runner.invoke(app, [*args, "--completed-since", "2020-01-02T10:00:00"])
    assert naive.exit_code != 0
    assert path.read_bytes() == before
