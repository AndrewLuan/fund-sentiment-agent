"""验证 PaperStore 订单身份及模拟生命周期，使用临时账户。"""

import json
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone

import pytest

from fund_research.main_strategy_order_identity import request_matches_order
from fund_research.paper import PaperStore


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_pending_order_rejects_execution_and_settlement_fields(tmp_path, side):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = PaperStore(tmp_path / "paper.sqlite", clock=lambda: now[0])
    store.create_account("sentiment", "Sentiment", "100")
    rules = {
        "calendar": "XSHG",
        "purchase_fee_rate": "0.01",
        "redemption_fee_bands": [{"fee_rate": "0.01"}],
        "confirmation_sessions": 1,
        "redemption_available_sessions": 1,
        "redemption_payment_sessions": 1,
    }
    if side == "sell":
        store.submit_order("sentiment", "seed", "001", "buy", "2026-11-04", rules, amount="10")
        now[0] = datetime(2026, 11, 4, 9, tzinfo=timezone.utc)
        nav = [
            {
                "fund_code": "001",
                "nav_date": "2026-11-04",
                "nav": "1",
                "observed_at": now[0].isoformat(),
            }
        ]
        store.advance(nav)
        now[0] = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
        store.advance(nav)
        with closing(store._connect()) as db:
            units = store._load(db, "sentiment")["lots"][0]["units"]
        order = store.submit_order(
            "sentiment", "target", "001", "sell", "2026-11-06", rules, units=units
        )
    else:
        order = store.submit_order(
            "sentiment", "target", "001", "buy", "2026-11-04", rules, amount="10"
        )
    with closing(store._connect()) as db:
        payload = json.loads(
            db.execute("SELECT payload FROM requests WHERE request='target'").fetchone()[0]
        )
    assert request_matches_order(payload, order)
    for field in ("nav", "fee", "confirm_date", "payment_date"):
        altered = deepcopy(order)
        altered[field] = "1"
        assert not request_matches_order(payload, altered), field
        del altered[field]
        assert not request_matches_order(payload, altered), field
    for field in (
        "available_date",
        "nav_observed_at",
        "executed_recorded_at",
        "confirmed_recorded_at",
        "paid_recorded_at",
        "proceeds",
        "allocations",
        "allocation_policy",
    ):
        altered = {**order, field: "1"}
        assert not request_matches_order(payload, altered), field
