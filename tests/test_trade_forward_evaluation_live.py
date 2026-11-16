"""隔离合成视图验证前向评价的账户一致性和认证关联。"""

from copy import deepcopy
from datetime import datetime, timezone
from threading import RLock
from types import SimpleNamespace

import pytest
import test_live
from test_trade_forward_evaluation import row

from fund_research import trade_forward_evaluation_live as module

rig = test_live.rig


def fixture(monkeypatch):
    signal, case, link = row(1, "2026-01-03", "positive", 0.8)
    signal["event_id"] = "event"
    batch = dict(
        account_id="frequency",
        buy_order_id=case["buy_order_id"],
        status="completed",
        label=case["label"],
        final_profit_exact=case["final_profit_exact"],
        label_available_at=case["label_available_at"],
        reason=None,
    )
    clock = datetime(2026, 4, 1, tzinfo=timezone.utc)
    live = SimpleNamespace(
        lock=RLock(),
        ledger=SimpleNamespace(lock=RLock(), _read=lambda name: []),
        paper=SimpleNamespace(path="unused"),
        clock=lambda: clock,
    )
    supervision = dict(
        generated_at=clock.isoformat(),
        signals=[dict(signal_id=signal["signal_id"], signal_event_id="event", batches=[batch])],
    )
    case_output = dict(generated_at=clock.isoformat(), cases=[case])
    monkeypatch.setattr(
        module.trade_signal_supervision,
        "supervise_live_signals",
        lambda *args: deepcopy(supervision),
    )
    monkeypatch.setattr(
        module.trade_cases, "build_live_trade_cases", lambda *args: deepcopy(case_output)
    )
    monkeypatch.setattr(module.trade_forward_signals, "_records", lambda *args: [deepcopy(signal)])
    monkeypatch.setattr(module, "read_account_snapshots", lambda *a, **k: {"state": "unchanged"})
    return live, supervision, case_output


def test_only_confirmed_association_enters_metrics(monkeypatch):
    live, supervision, cases = fixture(monkeypatch)
    assert module.evaluate_live(live, ["frequency"])["metrics"]["n"] == 1
    supervision["signals"][0]["batches"][0]["reason"] = "unverified"
    result = module.evaluate_live(live, ["frequency"])
    assert result["metrics"] is None and result["exclusions"]["unknown"] == 1


def test_changing_view_and_duplicate_association_rejected(monkeypatch):
    live, supervision, cases = fixture(monkeypatch)
    values = iter([{"state": 1}, {"state": 2}])
    monkeypatch.setattr(module, "read_account_snapshots", lambda *a, **k: next(values))
    with pytest.raises(ValueError, match="view"):
        module.evaluate_live(live, ["frequency"])
    monkeypatch.setattr(module, "read_account_snapshots", lambda *a, **k: {"state": 1})
    supervision["signals"][0]["batches"].append(deepcopy(supervision["signals"][0]["batches"][0]))
    with pytest.raises(ValueError, match="ambiguous"):
        module.evaluate_live(live, ["frequency"])


def test_real_temporary_ledger_and_holding(rig, monkeypatch, tmp_path):
    import sqlite3
    from datetime import timedelta

    from test_trade_candidate_selection import POLICY
    from test_trade_forward_signals import patch_clock
    from test_trade_future_features import fixture_forecast

    from fund_research.trade_forward_signals import freeze_live_signal

    live, clock, _ = rig
    _, forecast = fixture_forecast(live, clock, monkeypatch, tmp_path)
    patch_clock(monkeypatch, clock)
    freeze_live_signal(
        live, forecast.prediction_id, POLICY, mode="local_forward", expected_accounts=["frequency"]
    )
    live.initialize()
    rules = dict(
        calendar="XNYS",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    intent = dict(
        request_id="r",
        fund_code=forecast.fund_code,
        prediction_id=forecast.prediction_id,
        execution_date=forecast.target_nav_date.isoformat(),
        deadline=forecast.deadline.isoformat(),
        probability=forecast.p_up,
        action="buy",
    )
    live.paper.record_advice_batch("frequency", [intent])
    live.paper.submit_order(
        "frequency",
        "r",
        forecast.fund_code,
        "buy",
        forecast.target_nav_date,
        rules,
        amount="100",
        prediction_id=forecast.prediction_id,
    )
    clock[0] += timedelta(days=3)
    live.paper.advance(
        [
            dict(
                fund_code=forecast.fund_code,
                nav_date=forecast.target_nav_date.isoformat(),
                nav="1",
                observed_at=clock[0].isoformat(),
            )
        ]
    )
    result = module.evaluate_live(live, ["frequency"])
    assert result["exclusions"]["pending"] == 1
    assert result["eligible"] == [] and result["metrics"] is None
    with sqlite3.connect(live.paper.path) as db:
        db.execute("UPDATE requests SET order_id='invalid' WHERE account='frequency'")
    changed = module.evaluate_live(live, ["frequency"])
    assert changed["exclusions"]["unknown"] == 1 and changed["metrics"] is None
