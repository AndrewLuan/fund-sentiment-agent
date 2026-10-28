"""验证检索日志经 CLI 登记后能被证据精确引用，并保留重复调用和结果。

使用 Typer runner 与真实临时账本，全部来源、时间和文字为合成输入；禁止网络请求。
覆盖 Schema、登记、读取和错误引用的交接，不运行搜索器或任何模型。
"""

import json
from hashlib import sha256
from pathlib import Path

from typer.testing import CliRunner

from fund_research.cli import app


def test_cli_search_run_evidence_round_trip(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("search-run only records supplied results")

    monkeypatch.setattr("requests.sessions.Session.request", no_network)
    runner = CliRunner()
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    prefix = ["--config", str(config), "--data-dir", str(tmp_path / "ledger")]

    def call(*args):
        return runner.invoke(app, prefix + list(args))

    schema = call("schema", "search")
    assert schema.exit_code == 0, schema.output
    properties = json.loads(schema.stdout)["properties"]
    assert {"provider", "query", "results", "raw_response"}.issubset(properties)
    assert "raw_response_sha256" not in properties
    assert "raw_response_bytes" not in properties
    request = {
        "provider": "synthetic-provider",
        "query": "合成查询",
        "started_at": "2020-01-01T01:00:00Z",
        "completed_at": "2020-01-01T01:00:02Z",
        "outcome": "partial",
        "parameters": {"limit": 2},
        "raw_response": "  原始返回 🌏\r\n重复结果\r\n重复结果\n",
        "error": "合成来源只返回部分可见结果",
        "results": [
            {"url": "https://example.com/item", "title": "重复结果", "snippet": "可见摘要"},
            {"url": "https://example.com/item", "title": "重复结果", "snippet": "可见摘要"},
        ],
    }
    path = tmp_path / "search.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    saved = []
    for _ in range(2):
        result = call("search-run", str(path))
        assert result.exit_code == 0, result.output
        saved.append(json.loads(result.stdout))
    assert saved[0]["search_run_id"] != saved[1]["search_run_id"]
    assert saved[0]["results"] == saved[1]["results"] == request["results"]
    raw = request["raw_response"].encode("utf-8")
    for record in saved:
        assert record["raw_response"] == request["raw_response"]
        assert record["raw_response_sha256"] == sha256(raw).hexdigest()
        assert record["raw_response_bytes"] == len(raw)
    records = call("records", "search_runs")
    assert records.exit_code == 0, records.output
    assert json.loads(records.stdout) == saved

    evidence = {
        "url": "https://example.com/item",
        "query": request["query"],
        "content": "可见摘要",
        "source_kind": "search_snippet",
        "observed_at": "2020-01-01T01:00:02Z",
        "search_run_id": saved[0]["search_run_id"],
        "search_result_index": 1,
    }
    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    accepted = call("evidence", str(evidence_path))
    assert accepted.exit_code == 0, accepted.output
    assert json.loads(accepted.stdout)["search_result_index"] == 1
    assert json.loads(accepted.stdout)["search_run_id"] == saved[0]["search_run_id"]
    evidence["url"] = "https://example.com/not-returned"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    rejected = call("evidence", str(evidence_path))
    assert rejected.exit_code != 0
    assert len(json.loads(call("records", "evidence").stdout)) == 1
