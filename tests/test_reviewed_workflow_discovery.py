"""仅用临时模拟账本和人工构造捕获验证公告材料发现。"""

import hashlib
import json
from copy import deepcopy

from test_bosera_discovery import sample
from test_provisional_workflow_win_rate import audit
from test_trade_success_reviewed_scope import completed as completed

from fund_research import reviewed_workflow_discovery as discovery
from fund_research import reviewed_workflow_win_rate as workflow
from fund_research.corporate_action_review import append_review
from fund_research.official_announcement_discovery import _request
from fund_research.official_announcement_sink import capture_sink


def setup_audit(completed, monkeypatch, tmp_path):
    session, buy_id, _, ref = completed
    session.root = tmp_path
    source = audit(["8.9"])
    source["observed_at"] = session.clock().isoformat()
    source["batches"][0]["buy_order_id"] = buy_id
    source["batches"][0]["fund_code"] = "023520"
    monkeypatch.setattr(discovery, "audit_proven_workflow", lambda *_: deepcopy(source))
    monkeypatch.setattr(workflow, "audit_proven_workflow", lambda *_: deepcopy(source))
    return session, buy_id, ref


def test_discovers_empty_directory_from_orders_and_capture(completed, monkeypatch, tmp_path):
    session, buy_id, _ = setup_audit(completed, monkeypatch, tmp_path)
    result = discovery.inspect_discovered_workflow(session, [tmp_path])
    assert result["discovery"]["batches"][buy_id]["status"] == "selected"
    row = result["batches"][0]
    assert row["review"]["status"] == "locally_reviewed"
    assert row["review"]["profit_exact"] == "8.900"
    assert result["reviewed_subset"]["completed"] == 1
    assert result["discovery"]["capture_group_authentication"] == "unknown"


def test_discovers_scope_and_capture_from_replayed_review(completed, monkeypatch, tmp_path):
    session, buy_id, scope, _ = completed
    setup_audit(completed, monkeypatch, tmp_path)
    payload = sample()
    payload["data"]["paginator"] = {"total": 1, "page": 1, "totalRecord": 1}
    payload["data"]["resultList"] = payload["data"]["resultList"][:1]
    payload["data"]["resultList"][0]["originalTime"] = "2026-11-10"
    raw = json.dumps(payload).encode()
    method, endpoint, params = _request("bosera", "023520", 1)
    review_dir = tmp_path / "review-capture"
    review_dir.mkdir()
    path = capture_sink(review_dir)(
        {
            "page": 1,
            "method": method,
            "endpoint": endpoint,
            "parameters": params,
            "fetch": {
                "worker_status": "completed",
                "result": {
                    "complete": True,
                    "raw_bytes": raw,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "observed_at": "2026-11-11T11:00:00+00:00",
                },
            },
        }
    )
    ref = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    body = tmp_path / "announcement.pdf"
    body.write_bytes(b"synthetic unrelated announcement")
    append_review(
        session.ledger,
        {
            "scope": scope,
            "directory": {"capture": ref, "position": 0},
            "announcement": {
                "url": "https://www.bosera.com" + payload["data"]["resultList"][0]["url"],
                "file": {
                    "path": str(body.resolve()),
                    "sha256": hashlib.sha256(body.read_bytes()).hexdigest(),
                },
                "location": "page 1",
                "observed_at": "2026-11-11T11:10:00+00:00",
            },
            "event": {"type": "not_relevant"},
            "verified_at": "2026-11-11T11:20:00+00:00",
        },
    )
    result = discovery.inspect_discovered_workflow(session)
    assert result["discovery"]["batches"][buy_id]["status"] == "selected"
    assert result["batches"][0]["review"]["status"] == "locally_reviewed"
    assert result["batches"][0]["review"]["reviewed_notices"] == 1


def test_multiple_page_captures_remain_unknown(completed, monkeypatch, tmp_path):
    session, buy_id, ref = setup_audit(completed, monkeypatch, tmp_path)
    (tmp_path / "capture-extra.json").write_bytes(open(ref["path"], "rb").read())
    result = discovery.inspect_discovered_workflow(session, [tmp_path], record_provisional=True)
    assert "multiple captures" in result["discovery"]["batches"][buy_id]["reason"]
    assert result["unknown_count"] == 1
    assert result["provisional_outbox"]["decision"]["sample"]["completed_associated"] == 1


def test_multiple_review_scopes_remain_unknown(completed, monkeypatch, tmp_path):
    session, buy_id, scope, ref = completed
    session, _, _ = setup_audit(completed, monkeypatch, tmp_path)
    first = {"content": {"scope": scope}}
    second = {"content": {"scope": {**scope, "from_date": "2026-11-03"}}}
    monkeypatch.setattr(
        discovery, "_sources", lambda *_: ([first, second], [{"ref": ref, "group": "group"}])
    )
    result = discovery.inspect_discovered_workflow(session, [])
    assert "multiple applicable" in result["discovery"]["batches"][buy_id]["reason"]
    assert result["batches"][0]["review"]["status"] == "unknown"


def test_missing_directory_preserves_provisional_decision(completed, monkeypatch, tmp_path):
    session, buy_id, _ = setup_audit(completed, monkeypatch, tmp_path)
    result = discovery.inspect_discovered_workflow(session, [tmp_path / "missing"])
    assert "directory unavailable" in result["discovery"]["batches"][buy_id]["reason"]
    assert result["provisional"]["sample"]["completed_associated"] == 1


def test_latest_directory_selected_and_older_preserved(completed, monkeypatch, tmp_path):
    session, buy_id, ref = setup_audit(completed, monkeypatch, tmp_path)
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    capture = json.loads(open(ref["path"]).read())
    (old / "capture-old.json").write_text(json.dumps(capture))
    capture["record"]["fetch"]["result"]["observed_at"] = "2026-11-11T11:30:00+00:00"
    newest = new / "capture-new.json"
    newest.write_text(json.dumps(capture))
    result = discovery.inspect_discovered_workflow(session, [old, new])
    groups = result["discovery"]["batches"][buy_id]["groups"]
    assert len(groups) == 2
    assert next(g for g in groups if g["selected"])["group"] == "directory:" + str(new)
    assert result["batches"][0]["review"]["status"] == "locally_reviewed"
    capture["record"]["fetch"]["result"]["complete"] = False
    newest.write_text(json.dumps(capture))
    broken = discovery.inspect_discovered_workflow(session, [old, new])
    assert broken["unknown_count"] == 1
    assert "incomplete capture" in broken["discovery"]["batches"][buy_id]["reason"]
    assert next(g for g in broken["discovery"]["batches"][buy_id]["groups"] if g["selected"])[
        "group"
    ] == "directory:" + str(new)


def test_persisted_batch_manifest_splits_same_directory(completed, monkeypatch, tmp_path):
    session, buy_id, ref = setup_audit(completed, monkeypatch, tmp_path)
    capture = json.loads(open(ref["path"]).read())
    capture["record"]["fetch"]["result"]["observed_at"] = "2026-11-11T11:30:00+00:00"
    newest = tmp_path / "capture-new.json"
    newest.write_text(json.dumps(capture))
    (tmp_path / "official-capture-batches.json").write_text(
        json.dumps(
            {
                "schema": "official_capture_batches_v1",
                "batches": {"old": [ref["path"]], "new": [str(newest)]},
            }
        )
    )
    result = discovery.inspect_discovered_workflow(session)
    groups = result["discovery"]["batches"][buy_id]["groups"]
    assert next(group for group in groups if group["selected"])["group"] == "batch:new"
    assert result["batches"][0]["review"]["status"] == "locally_reviewed"


def test_unrankable_new_capture_keeps_other_rounds_visible(completed, monkeypatch, tmp_path):
    session, buy_id, ref = setup_audit(completed, monkeypatch, tmp_path)
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    capture = json.loads(open(ref["path"]).read())
    (old / "capture-old.json").write_text(json.dumps(capture))
    del capture["record"]["fetch"]["result"]["observed_at"]
    (new / "capture-new.json").write_text(json.dumps(capture))
    result = discovery.inspect_discovered_workflow(session, [old, new], record_provisional=True)
    diagnosis = result["discovery"]["batches"][buy_id]
    assert diagnosis["reason"] == "capture group timing or identity unavailable"
    assert len(diagnosis["groups"]) == len(diagnosis["unranked"]) == 1
    assert result["unknown_count"] == 1
    assert result["provisional_outbox"]["decision"]["sample"]["completed_associated"] == 1


def test_default_capture_root_is_discovered_without_daily_path(completed, monkeypatch, tmp_path):
    session, buy_id, ref = setup_audit(completed, monkeypatch, tmp_path)
    run_dir = tmp_path / "official-captures" / "run-1"
    run_dir.mkdir(parents=True)
    (run_dir / "capture-1.json").write_bytes(open(ref["path"], "rb").read())
    result = discovery.inspect_discovered_workflow(session)
    assert result["discovery"]["batches"][buy_id]["status"] == "selected"
    assert result["batches"][0]["review"]["status"] == "locally_reviewed"
