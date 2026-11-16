"""离线合成公告原件验证审阅链、撤销及原件变化。"""

import copy
import hashlib
from datetime import datetime, timezone

import pytest
from test_huaan_discovery import HTML, URL

from fund_research import corporate_action_review as review
from fund_research.ledger import Ledger
from fund_research.official_announcement_sink import capture_sink


def ref(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def fixture(tmp_path):
    ledger = Ledger(
        tmp_path / "ledger", clock=lambda: datetime(2026, 11, 17, 1, tzinfo=timezone.utc)
    )
    body = tmp_path / "announcement.pdf"
    body.write_bytes(b"synthetic PDF content")
    record = dict(
        page=1,
        method="GET",
        endpoint=URL,
        parameters={},
        fetch=dict(
            worker_status="completed",
            result=dict(
                complete=True,
                raw_bytes=HTML,
                sha256=hashlib.sha256(HTML).hexdigest(),
                observed_at="2026-11-17T00:00:00+00:00",
            ),
        ),
    )
    capture = capture_sink(tmp_path)(record)
    content = dict(
        scope=dict(
            account_id="frequency",
            fund_code="022653",
            share_class="I",
            from_date="2026-01-01",
            through_date="2026-11-17",
            site="huaan",
        ),
        directory=dict(capture=ref(capture), position=0),
        announcement=dict(
            url="https://www.huaan.com.cn/upload2010/a.pdf",
            file=ref(body),
            location="page 1, paragraph 2",
            observed_at="2026-11-17T00:15:00+00:00",
        ),
        event=dict(type="cash_dividend", amount="0.1"),
        verified_at="2026-11-17T00:30:00+00:00",
    )
    return ledger, content, body, capture


def test_versions_revoke_and_changed_source(tmp_path):
    ledger, content, body, _ = fixture(tmp_path)
    first = review.append_review(ledger, content)
    assert first["created"] and not review.append_review(ledger, content)["created"]
    assert (
        review.replay_reviews(ledger)["reviews"][0]["reason"]
        == "review_replayed_coverage_unverified"
    )
    changed = copy.deepcopy(content)
    changed["event"]["amount"] = "0.2"
    second = review.append_review(ledger, changed)
    assert second["previous_event_id"] == first["event_id"]
    body.write_bytes(b"changed")
    assert review.replay_reviews(ledger)["reviews"][0]["status"] == "unknown"
    with pytest.raises(ValueError):
        review.append_review(ledger, changed)
    revoked = review.append_review(ledger, changed, action="revoke")
    assert revoked["previous_event_id"] == second["event_id"]
    assert review.replay_reviews(ledger)["reviews"][0]["reason"] == "revoked"
    assert review.replay_reviews(ledger)["coverage_status"] == "unknown"


def test_bad_references_and_chain(tmp_path):
    ledger, content, body, capture = fixture(tmp_path)
    for mutation in ("link", "position", "future", "hash", "fund"):
        item = copy.deepcopy(content)
        if mutation == "link":
            item["announcement"]["url"] = "https://example.org/a.pdf"
        if mutation == "position":
            item["directory"]["position"] = 2
        if mutation == "future":
            item["verified_at"] = "2099-01-01T00:00:00+00:00"
        if mutation == "hash":
            item["announcement"]["file"]["sha256"] = "0" * 64
        if mutation == "fund":
            item["scope"]["fund_code"] = "003096"
        with pytest.raises((ValueError, KeyError)):
            review.append_review(ledger, item)
    assert not ledger._read(review._NAME)
    review.append_review(ledger, content)
    archive = ledger.root / (review._NAME + ".jsonl")
    original = archive.read_text()
    archive.write_text(original.replace('"action": "review"', '"action": "revoke"'))
    with pytest.raises(ValueError):
        review.replay_reviews(ledger)


@pytest.mark.parametrize("site,fund,share", [("bosera", "023520", "A"), ("zofund", "003096", "C")])
def test_other_directories_replay(tmp_path, site, fund, share):
    import json

    import test_bosera_discovery
    import test_zofund_discovery

    from fund_research.official_announcement_discovery import _request

    ledger, content, _, _ = fixture(tmp_path)
    sample = test_bosera_discovery.sample() if site == "bosera" else test_zofund_discovery.sample()
    raw = json.dumps(sample, ensure_ascii=False).encode()
    method, endpoint, params = _request(site, fund, 1)
    fetched = dict(
        complete=True,
        raw_bytes=raw,
        sha256=hashlib.sha256(raw).hexdigest(),
        observed_at="2026-11-17T00:00:00+00:00",
    )
    path = capture_sink(tmp_path)(
        dict(
            page=1,
            method=method,
            endpoint=endpoint,
            parameters=params,
            fetch=dict(worker_status="completed", result=fetched),
        )
    )
    content["scope"].update(site=site, fund_code=fund, share_class=share)
    content["directory"]["capture"] = ref(path)
    if site == "bosera":
        url = test_bosera_discovery.parse(sample)["announcements"][0]["url"]
    else:
        url = test_zofund_discovery.parse(sample)["announcements"][0]["url"]
    content["announcement"]["url"] = url
    review.append_review(ledger, content)
    assert (
        review.replay_reviews(ledger)["reviews"][0]["reason"]
        == "review_replayed_coverage_unverified"
    )


def test_revoke_retry_and_invalid_transition(tmp_path):
    ledger, content, body, _ = fixture(tmp_path)
    review.append_review(ledger, content)
    body.unlink()
    first = review.append_review(ledger, content, action="revoke")
    second = review.append_review(ledger, content, action="revoke")
    assert first["created"] and not second["created"]
    assert first["event_id"] == second["event_id"]
    changed = copy.deepcopy(content)
    changed["event"]["amount"] = "0.7"
    with pytest.raises(ValueError, match="active review"):
        review.append_review(ledger, changed, action="revoke")
    assert len(review.replay_reviews(ledger)["events"]) == 2


@pytest.mark.parametrize(
    "damage", ["future_record", "future_verification", "future_body", "initial_revoke"]
)
def test_replay_rejects_rehashed_invalid_timing_and_transition(tmp_path, damage):
    import json

    ledger, content, _, _ = fixture(tmp_path)
    review.append_review(ledger, content)
    path = ledger.root / (review._NAME + ".jsonl")
    event = json.loads(path.read_text())
    if damage == "future_record":
        event["recorded_at"] = "2099-01-01T00:00:00+00:00"
    elif damage == "future_verification":
        event["content"]["verified_at"] = "2026-11-17T02:00:00+00:00"
    elif damage == "future_body":
        event["content"]["announcement"]["observed_at"] = "2026-11-17T00:45:00+00:00"
    else:
        event["action"] = "revoke"
    event["content_sha256"] = review._digest(event["content"])
    event["event_sha256"] = review._digest({k: v for k, v in event.items() if k != "event_sha256"})
    path.write_text(json.dumps(event) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid review chain"):
        review.replay_reviews(ledger)
    assert path.read_bytes() == before
