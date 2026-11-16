"""使用临时 PaperStore 和公告审阅对账合成批次。"""

import copy
from datetime import datetime, timezone
from threading import RLock
from types import SimpleNamespace

import pytest
from test_corporate_action_review import fixture as review_fixture

from fund_research import corporate_action_reconcile as reconcile
from fund_research import corporate_action_review as reviews
from fund_research.paper import PaperStore


def scenario(tmp_path):
    ledger, content, body, _ = review_fixture(tmp_path)
    now = [datetime(2026, 11, 3, 13, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.db", clock=lambda: now[0])
    store.create_account("frequency", "frequency", 100, {"distribution_mode": "cash"})
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    buy = store.submit_order("frequency", "b", "022653", "buy", "2026-11-04", rules, amount="100")
    now[0] = datetime(2026, 11, 5, 13, tzinfo=timezone.utc)
    store.advance(
        [dict(fund_code="022653", nav_date="2026-11-04", nav="1", observed_at=now[0].isoformat())]
    )
    now[0] = datetime(2026, 11, 17, 1, tzinfo=timezone.utc)
    ledger.clock = lambda: now[0]
    content["event"] = dict(
        type="cash_dividend",
        event_id="d1",
        record_date="2026-11-05",
        ex_date="2026-11-18",
        payment_date="2026-11-19",
        amount_per_unit="0.1",
    )
    reviews.append_review(ledger, content)
    event = dict(
        event_id="d1",
        fund_code="022653",
        source_url=content["announcement"]["url"],
        source_sha256=content["announcement"]["file"]["sha256"],
        observed_at=content["announcement"]["observed_at"],
        record_date="2026-11-05",
        ex_date="2026-11-18",
        payment_date="2026-11-19",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )
    live = SimpleNamespace(lock=RLock(), ledger=ledger, paper=store, clock=lambda: now[0])
    return live, now, content, body, event, buy["order_id"]


def test_missing_pending_paid_and_changed(tmp_path):
    live, now, content, body, event, buy = scenario(tmp_path)
    result = reconcile.reconcile_batch(live, "frequency", buy)
    assert result["overall_coverage"] == "unknown" and "missing" in result["events"][0]["reason"]
    live.paper.register_cash_dividend("frequency", event)
    result = reconcile.reconcile_batch(live, "frequency", buy)
    assert result["events"][0]["status"] == "pending"
    assert (
        result["events"][0]["units_exact"] == "100"
        and result["events"][0]["amount_exact"] == "10.0"
    )
    now[0] = datetime(2026, 11, 20, 13, tzinfo=timezone.utc)
    live.paper.advance([])
    assert reconcile.reconcile_batch(live, "frequency", buy)["events"][0]["status"] == "paid"
    body.write_bytes(b"changed")
    assert reconcile.reconcile_batch(live, "frequency", buy)["events"][0]["status"] == "unknown"
    reviews.append_review(live.ledger, content, action="revoke")
    assert reconcile.reconcile_batch(live, "frequency", buy)["events"][0]["reason"] == "revoked"


def test_conflicting_review_and_unhandled_conversion(tmp_path):
    live, _, content, _, event, buy = scenario(tmp_path)
    live.paper.register_cash_dividend("frequency", event)
    changed = copy.deepcopy(content)
    changed["event"]["amount_per_unit"] = "0.2"
    reviews.append_review(live.ledger, changed)
    result = reconcile.reconcile_batch(live, "frequency", buy)
    assert (
        result["events"][0]["status"] == "unknown" and "mismatch" in result["events"][0]["reason"]
    )
    changed["event"] = {"type": "share_conversion", "description": "split"}
    reviews.append_review(live.ledger, changed)
    assert (
        reconcile.reconcile_batch(live, "frequency", buy)["events"][0]["reason"]
        == "share_conversion_unhandled"
    )


def test_view_change_rejected(tmp_path, monkeypatch):
    live, _, _, _, _, buy = scenario(tmp_path)
    original = reconcile.read_account_snapshots
    count = [0]

    def changing(*args):
        result = original(*args)
        count[0] += 1
        if count[0] == 2:
            result["state"]["cash"] = "changed"
        return result

    monkeypatch.setattr(reconcile, "read_account_snapshots", changing)
    with pytest.raises(ValueError, match="changed"):
        reconcile.reconcile_batch(live, "frequency", buy)


def test_conversion_in_another_scope_blocks_cash_entitlement(tmp_path):
    live, _, content, _, event, buy = scenario(tmp_path)
    live.paper.register_cash_dividend("frequency", event)
    other = copy.deepcopy(content)
    other["scope"]["from_date"] = "2025-01-01"
    other["event"] = {"type": "share_conversion", "description": "effective date unknown"}
    reviews.append_review(live.ledger, other)
    result = reconcile.reconcile_batch(live, "frequency", buy)
    cash = next(x for x in result["events"] if "conversion impact" in (x["reason"] or ""))
    assert cash["status"] == "unknown" and result["overall_coverage"] == "unknown"
    assert any(x["reason"] == "share_conversion_unhandled" for x in result["events"])


def test_conversion_for_same_fund_in_other_account_is_conservative(tmp_path):
    live, _, content, _, event, buy = scenario(tmp_path)
    live.paper.register_cash_dividend("frequency", event)
    other = copy.deepcopy(content)
    other["scope"]["account_id"] = "sentiment"
    other["event"] = {"type": "share_conversion", "description": "unrelated account"}
    reviews.append_review(live.ledger, other)
    result = reconcile.reconcile_batch(live, "frequency", buy)
    assert result["events"][0]["status"] == "unknown" and result["overall_coverage"] == "unknown"
    assert "conversion impact" in result["events"][0]["reason"]
