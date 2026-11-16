"""只读来源声明审计的合成测试：验证结果序号、声明差异和不可判定原因。"""

import json
from datetime import datetime, timezone

from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.evidence_source_audit import audit_evidence_sources
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, SearchRunInput
from fund_research.web_capture import prepare_web_capture, prepare_web_evidence_draft


def test_representation_and_duplicate_url(tmp_path):
    head = "标题 (https://example.org/a ; rewritten summary of https://example.org/original)\n\ue200cite\ue202source\ue201 [wordlim: 200]\nL0: 摘要\n"
    plain = "标题 (https://example.org/a)\n\ue200cite\ue202source\ue201 [wordlim: 200]\nL0: 正文\n"
    capture = {
        "started_at": "2025-01-01T01:00:00Z",
        "completed_at": "2025-01-01T01:00:01Z",
        "parameters": {"open": [{"ref_id": "https://example.org/a"}]},
        "result": head + "-" * 80 + "\n" + plain,
    }
    ledger = Ledger(tmp_path, clock=lambda: datetime(2025, 1, 2, tzinfo=timezone.utc))
    run = ledger.add_search_run(
        SearchRunInput.model_validate(
            prepare_web_capture(capture, outcome="completed")["search_run"]
        )
    )
    records = []
    for i in range(2):
        draft = prepare_web_evidence_draft(
            capture,
            ledger,
            str(run.search_run_id),
            source_index=i,
            start_line=0,
            end_line=1,
            related_funds=[],
        )
        records.append(
            ledger.add_evidence(EvidenceInput.model_validate(draft["evidence"])).model_dump(
                mode="json"
            )
        )
    assert [r["status"] for r in audit_evidence_sources(records, [run])] == ["match", "match"]
    before = (ledger.root / "evidence.jsonl").read_bytes()
    result = CliRunner().invoke(
        app,
        [
            "--data-dir",
            str(ledger.root),
            "audit-evidence-sources",
            "--evidence-id",
            records[0]["evidence_id"],
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["results"][0]["status"] == "match"
    assert (ledger.root / "evidence.jsonl").read_bytes() == before
    records[0]["provenance"]["source_representation"] = None
    assert audit_evidence_sources(records, [run])[0]["status"] == "mismatch"
    records[0]["provenance"]["source_representation"] = {
        "kind": "rewritten_summary",
        "original_url": "https://example.org/wrong",
    }
    assert audit_evidence_sources(records, [run])[0]["reason"] == "representation_differs"
    assert audit_evidence_sources(records, [run, run])[0]["reason"] == "duplicate_search_run_id"
    assert (
        audit_evidence_sources([records[0], records[0]], [run])[0]["reason"]
        == "duplicate_evidence_id"
    )
    records[0]["search_run_id"] = records[0]["search_result_index"] = None
    assert audit_evidence_sources(records, [run])[0]["reason"] == "no_search_reference"
    assert audit_evidence_sources([], [run]) == []


def test_unverifiable_raw_and_format(tmp_path):
    capture = {
        "started_at": "2025-01-01T01:00:00Z",
        "completed_at": "2025-01-01T01:00:01Z",
        "parameters": {"open": [{"ref_id": "https://example.org/a"}]},
        "result": "标题 (https://example.org/a)\n\ue200cite\ue202source\ue201 [wordlim: 200]\nL0: 正文\n",
    }
    ledger = Ledger(tmp_path, clock=lambda: datetime(2025, 1, 2, tzinfo=timezone.utc))
    run = ledger.add_search_run(
        SearchRunInput.model_validate(
            prepare_web_capture(capture, outcome="completed")["search_run"]
        )
    )
    draft = prepare_web_evidence_draft(
        capture,
        ledger,
        str(run.search_run_id),
        source_index=0,
        start_line=0,
        end_line=1,
        related_funds=[],
    )
    item = ledger.add_evidence(EvidenceInput.model_validate(draft["evidence"]))
    no_raw = run.model_copy(
        update={"raw_response": None, "raw_response_sha256": None, "raw_response_bytes": None}
    )
    assert audit_evidence_sources([item], [no_raw])[0]["reason"] == "missing_raw_response"
    from hashlib import sha256

    raw = "unknown format"
    bad = run.model_copy(
        update={
            "raw_response": raw,
            "raw_response_sha256": sha256(raw.encode()).hexdigest(),
            "raw_response_bytes": len(raw),
        }
    )
    assert audit_evidence_sources([item], [bad])[0]["status"] == "unverifiable"
    search = run.model_copy(update={"parameters": {"search_query": [{"q": "x"}]}})
    assert audit_evidence_sources([item], [search])[0]["reason"] == "non_page_or_unknown_parameters"
    assert audit_evidence_sources([item], [])[0]["reason"] == "missing_search_run"
    wrong_url = item.model_copy(update={"url": "https://example.org/other"})
    assert audit_evidence_sources([wrong_url], [run])[0]["reason"] == "evidence_result_url_mismatch"
    out_of_range = item.model_copy(update={"search_result_index": 3})
    assert audit_evidence_sources([out_of_range], [run])[0]["reason"] == "result_index_out_of_range"
    empty = run.model_copy(update={"results": []})
    assert audit_evidence_sources([item], [empty])[0]["reason"] == "result_index_out_of_range"
    failed = run.model_copy(update={"outcome": "failed", "error": "访问失败", "results": []})
    assert audit_evidence_sources([item], [failed])[0]["status"] == "unverifiable"
