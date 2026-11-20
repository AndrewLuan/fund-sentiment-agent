"""以冻结周期和合成净值核对缺证历史基线。"""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from test_sentiment_missing_decision import _make_rig

from fund_research import sentiment_missing_frozen_baseline as historical


def test_history_uses_frozen_funds_and_lookback(tmp_path):
    live, _, _, ids = _make_rig(tmp_path, ticking=True)
    before = historical.read_frozen_baseline(
        live, ids["cycle_id"], ids["fund_code"], dispatch_id=ids["dispatch_id"]
    )
    live.settings = live.settings.model_copy(update={"lookback_dates": 4})
    live.funds = {key: value for key, value in live.funds.items() if key == ids["fund_code"]}
    after = historical.read_frozen_baseline(
        live, ids["cycle_id"], ids["fund_code"], dispatch_id=ids["dispatch_id"]
    )
    assert after == before


def test_history_rejects_changed_method_protocol(tmp_path):
    live, _, _, ids = _make_rig(tmp_path, ticking=True)
    path = live.ledger.root / "methods.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["files"]["protocol.json"] = json.dumps(
        {"fund_codes": [ids["fund_code"]], "lookback_dates": 999}, sort_keys=True
    )
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    with pytest.raises(ValueError, match="method identity"):
        historical.read_frozen_baseline(
            live, ids["cycle_id"], ids["fund_code"], dispatch_id=ids["dispatch_id"]
        )


def test_archived_cycle_remains_valid_after_new_cycle_and_setting_changes(tmp_path):
    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    original = historical.read_frozen_baseline(
        live, ids["cycle_id"], ids["fund_code"], dispatch_id=ids["dispatch_id"]
    )
    clock[0] += timedelta(days=1)
    live._test_fetch_state["last"] = clock[0].date()
    live.cycle()
    live.settings = live.settings.model_copy(update={"lookback_dates": 99})
    live.funds = {ids["fund_code"]: live.funds[ids["fund_code"]]}
    assert (
        historical.read_frozen_baseline(
            live, ids["cycle_id"], ids["fund_code"], dispatch_id=ids["dispatch_id"]
        )
        == original
    )
    snapshot = Path(original[0]["context"]["snapshot_path"])
    snapshot.unlink()
    with pytest.raises((ValueError, OSError)):
        historical.read_frozen_baseline(
            live, ids["cycle_id"], ids["fund_code"], dispatch_id=ids["dispatch_id"]
        )


def test_prediction_ledger_change_during_read_is_rejected(tmp_path, monkeypatch):
    live, _, _, ids = _make_rig(tmp_path, ticking=True)
    validate = live.ledger.validate_forecast_dependencies

    def change_after_validation(forecasts):
        validate(forecasts)
        live.ledger._append("predictions", forecasts[0].model_dump(mode="json"))

    monkeypatch.setattr(live.ledger, "validate_forecast_dependencies", change_after_validation)
    with pytest.raises(ValueError, match="dependencies changed"):
        historical.read_frozen_baseline(
            live, ids["cycle_id"], ids["fund_code"], dispatch_id=ids["dispatch_id"]
        )
