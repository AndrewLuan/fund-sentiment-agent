"""离线检查目录原件、重复候选及审阅缺口。"""

import copy

import pytest
from test_corporate_action_review import fixture

from fund_research import corporate_action_manifest as module
from fund_research import corporate_action_review as review


def test_duplicate_rows_and_review_gap(tmp_path):
    ledger, content, _, _ = fixture(tmp_path)
    review.append_review(ledger, content)
    result = module.inspect_manifest(ledger, content["scope"], [content["directory"]["capture"]])
    assert result["page_sequence_contiguous"] and len(result["candidates"]) == 2
    assert [c["review_status"] for c in result["candidates"]] == ["replayed", "unknown"]
    assert result["review_gap_count"] == 1 and result["coverage_status"] == "unknown"
    assert result["authority_status"] == "unknown" and result["time_verified"] is False
    review.append_review(ledger, content, action="revoke")
    assert (
        module.inspect_manifest(ledger, content["scope"], [content["directory"]["capture"]])[
            "review_gap_count"
        ]
        == 2
    )


def test_missing_tampered_repeated_pages_and_scope(tmp_path):
    ledger, content, _, capture = fixture(tmp_path)
    scope, ref = content["scope"], content["directory"]["capture"]
    result = module.inspect_manifest(ledger, scope, [ref, ref])
    assert not result["page_sequence_contiguous"] and len(result["candidates"]) == 4
    capture.write_bytes(b"tampered")
    result = module.inspect_manifest(ledger, scope, [ref])
    assert not result["page_sequence_contiguous"] and len(result["failures"]) == 1
    assert result["coverage_status"] == "unknown"
    wrong = copy.deepcopy(scope)
    wrong["share_class"] = "C"
    with pytest.raises(ValueError, match="share"):
        module.inspect_manifest(ledger, wrong, [])


def test_modified_review_source_and_during_read(tmp_path, monkeypatch):
    ledger, content, body, _ = fixture(tmp_path)
    review.append_review(ledger, content)
    body.unlink()
    result = module.inspect_manifest(ledger, content["scope"], [content["directory"]["capture"]])
    assert result["review_gap_count"] == 2
    original = module._page

    def alter(ref, scope, now):
        result = original(ref, scope, now)
        from pathlib import Path

        Path(ref["path"]).write_bytes(b"changed during inspection")
        return result

    monkeypatch.setattr(module, "_page", alter)
    with pytest.raises(ValueError, match="changed"):
        module.inspect_manifest(ledger, content["scope"], [content["directory"]["capture"]])


def test_review_body_changed_after_replay_rejected(tmp_path, monkeypatch):
    ledger, content, body, capture = fixture(tmp_path)
    review.append_review(ledger, content)
    original = review._read_file
    calls = [0]

    def interleaved(ref):
        value = original(ref)
        if ref["path"] == str(capture.resolve()):
            calls[0] += 1
            if calls[0] == 4:
                body.write_bytes(b"changed after final replay")
        return value

    monkeypatch.setattr(review, "_read_file", interleaved)
    with pytest.raises(ValueError, match="review source changed"):
        module.inspect_manifest(ledger, content["scope"], [content["directory"]["capture"]])


def test_manifest_labels_source_recheck_scope(tmp_path):
    ledger, content, _, _ = fixture(tmp_path)
    review.append_review(ledger, content)
    result = module.inspect_manifest(ledger, content["scope"], [content["directory"]["capture"]])
    assert result["source_check_scope"] == "non_atomic_observation"
    assert result["rechecked_at"] >= result["inspected_at"]
    assert result["coverage_status"] == "unknown"
