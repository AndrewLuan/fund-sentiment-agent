"""离线验证缺证历史读取使用登记时的基金和频率窗口。"""

from datetime import timedelta

import pytest
from test_sentiment_missing_decision import _make_rig

from fund_research import sentiment_missing_decision as decisions
from fund_research import sentiment_missing_frozen_baseline as baseline
from fund_research import sentiment_missing_history as history


def _frozen(tmp_path):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    event = decisions.freeze_missing_decision(live, **ids)
    return live, clock, ids, event["event"]["record_id"]


def test_recorded_decision_survives_fund_and_lookback_changes(tmp_path):
    live, clock, ids, identity = _frozen(tmp_path)
    before = history.read_historical_missing_decision(live, identity)
    assert before["status"] == "recorded"
    clock[0] += timedelta(days=1)
    live._test_fetch_state["last"] = clock[0].date()
    live.cycle()
    live.settings = live.settings.model_copy(update={"lookback_dates": 99})
    live.funds = {ids["fund_code"]: live.funds[ids["fund_code"]]}
    after = history.read_historical_missing_decision(live, identity)
    assert after["status"] == "recorded" and after["event"] == before["event"]
    assert after["execution_authorized"] is False


def test_replaced_historical_baseline_reader_is_rejected(tmp_path, monkeypatch):
    live, _, _, identity = _frozen(tmp_path)
    monkeypatch.setattr(baseline, "read_frozen_baseline", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="loaded dependency"):
        history.read_historical_missing_decision(live, identity)


def test_replaced_ledger_dependency_validator_is_rejected(tmp_path, monkeypatch):
    live, _, _, identity = _frozen(tmp_path)
    monkeypatch.setattr(live.ledger, "validate_forecast_dependencies", lambda *_: None)
    with pytest.raises(ValueError, match="historical cycle reader identity changed"):
        history.read_historical_missing_decision(live, identity)
