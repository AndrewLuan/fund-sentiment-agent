"""网页证据草稿的离线交接测试。

使用临时 Ledger 登记合成页面调用，验证原串及调用字段绑定、重复来源、页面序号、
摘录元数据和 EvidenceInput 实际登记。错误输入必须在生成草稿前失败；测试不访问网络。
"""

import json
from copy import deepcopy
from datetime import datetime, timezone

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, SearchRunInput
from fund_research.web_capture import prepare_web_capture, prepare_web_evidence_draft

SEP = "-" * 80 + "\n"


def block(body):
    return f"标题 (https://example.org/a)\n\ue200cite\ue202source\ue201 [wordlim: 200]\n{body}\n"


@pytest.fixture
def setup(tmp_path):
    capture = {
        "started_at": "2025-01-01T01:00:00Z",
        "completed_at": "2025-01-01T01:00:01Z",
        "parameters": {"open": [{"ref_id": "https://example.org/a"}]},
        "result": SEP.join([block("L0: 甲\nL1: 乙"), block("L0: 重复")]),
    }
    ledger = Ledger(tmp_path, clock=lambda: datetime(2025, 1, 2, tzinfo=timezone.utc))
    report = prepare_web_capture(capture, outcome="completed")
    run = ledger.add_search_run(SearchRunInput.model_validate(report["search_run"]))
    return capture, ledger, run


def draft(setup, **kwargs):
    capture, ledger, run = setup
    args = dict(source_index=0, start_line=0, end_line=2, related_funds=["003096"])
    return prepare_web_evidence_draft(capture, ledger, str(run.search_run_id), **(args | kwargs))


def test_registration_and_duplicates(setup):
    result = draft(setup)
    assert result["excerpt"]["content"] == "甲\n乙"
    assert result["source_map"][1]["search_result_index"] == 1
    assert (
        result["evidence"]["provenance"]["serialized_fragment_sha256"]
        == result["excerpt"]["source_fragment_sha256"]
    )
    assert (
        setup[1].add_evidence(EvidenceInput.model_validate(result["evidence"])).search_result_index
        == 0
    )
    assert draft(setup, source_index=1, end_line=1)["evidence"]["search_result_index"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("result", "altered"),
        ("started_at", "2025-01-01T00:59:00Z"),
        ("parameters", {"open": [{"ref_id": "https://example.org/b"}]}),
    ],
)
def test_capture_mismatch(setup, field, value):
    capture, ledger, run = setup
    altered = deepcopy(capture)
    altered[field] = value
    with pytest.raises(ValueError):
        prepare_web_evidence_draft(
            altered,
            ledger,
            str(run.search_run_id),
            source_index=0,
            start_line=0,
            end_line=1,
            related_funds=[],
        )


def test_missing_line_and_invalid_date(setup):
    with pytest.raises(ValueError):
        draft(setup, end_line=3)
    with pytest.raises(ValueError):
        draft(setup, published_at="2025-02-01T00:00:00Z")


def test_pdf(setup):
    capture, ledger, _ = setup
    capture["result"] = block("L0@P0: 第一页\nL1@P1: 第二页")
    run = ledger.add_search_run(
        SearchRunInput.model_validate(
            prepare_web_capture(capture, outcome="completed")["search_run"]
        )
    )
    result = prepare_web_evidence_draft(
        capture,
        ledger,
        str(run.search_run_id),
        source_index=0,
        start_line=0,
        end_line=2,
        related_funds=[],
    )
    assert result["excerpt"]["pdf_page_spans"] == [
        {"page_index": 0, "line_interval": [0, 1]},
        {"page_index": 1, "line_interval": [1, 2]},
    ]


def test_error_block_mapping(setup):
    capture, ledger, _ = setup
    capture["result"] = SEP.join(
        ["标题 ()\n\ue200cite\ue202source\ue201 [wordlim: 200]\nerror\n", block("L0: 原文")]
    )
    run = ledger.add_search_run(
        SearchRunInput.model_validate(
            prepare_web_capture(capture, outcome="partial", error="首块失败")["search_run"]
        )
    )
    result = prepare_web_evidence_draft(
        capture,
        ledger,
        str(run.search_run_id),
        source_index=1,
        start_line=0,
        end_line=1,
        related_funds=[],
    )
    assert result["source_map"][0]["search_result_index"] is None
    assert result["evidence"]["search_result_index"] == 0


def test_registered_result_mismatch(setup):
    capture, ledger, run = setup
    path = ledger.root / "search_runs.jsonl"
    import json

    record = json.loads(path.read_text())
    record["results"][0]["title"] = "篡改"
    path.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="不一致"):
        draft((capture, ledger, run))


def test_rewritten_summary_representation_survives_registration(setup):
    capture, ledger, _ = setup
    capture["result"] = block("L0: 摘要").replace(
        "https://example.org/a)",
        "https://example.org/a ; rewritten summary of https://example.org/original)",
    )
    run = ledger.add_search_run(
        SearchRunInput.model_validate(
            prepare_web_capture(capture, outcome="completed")["search_run"]
        )
    )
    result = prepare_web_evidence_draft(
        capture,
        ledger,
        str(run.search_run_id),
        source_index=0,
        start_line=0,
        end_line=1,
        related_funds=[],
    )
    saved = ledger.add_evidence(EvidenceInput.model_validate(result["evidence"]))
    assert saved.provenance.source_representation.kind == "rewritten_summary"
    assert (
        str(saved.provenance.source_representation.original_url) == "https://example.org/original"
    )
    assert (
        ledger.records("evidence")[-1]["provenance"]["source_representation"]["kind"]
        == "rewritten_summary"
    )


def test_cli_produces_draft_without_appending(setup, tmp_path):
    capture, ledger, run = setup
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(capture), encoding="utf-8")
    before = (ledger.root / "search_runs.jsonl").read_bytes()
    result = CliRunner().invoke(
        app,
        [
            "--data-dir",
            str(ledger.root),
            "prepare-web-evidence",
            str(path),
            "--search-run-id",
            str(run.search_run_id),
            "--source-index",
            "0",
            "--start-line",
            "0",
            "--end-line",
            "2",
            "--fund",
            "003096",
        ],
    )
    assert result.exit_code == 0, result.output
    request = EvidenceInput.model_validate(json.loads(result.output)["evidence"])
    assert request.content == "甲\n乙"
    assert (ledger.root / "search_runs.jsonl").read_bytes() == before
    assert ledger.records("evidence") == []
