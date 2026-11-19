"""离线验证新预测解析身份在结算及评分中的完整传递。"""

import json
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256

import pandas as pd
import pytest
import test_forward_snapshot_parser

from fund_research import forward, nav_snapshot_csv
from fund_research.ledger import ForecastParserUnavailable, Ledger
from fund_research.models import Forecast
from fund_research.settlement_input_registry import register_settlement_input


@pytest.fixture
def predictions(tmp_path):
    book, path, now, args = test_forward_snapshot_parser.fixture.__wrapped__(tmp_path)
    method = forward.register_forward_method(book, fund_codes=args["fund_codes"], lookback_dates=1)
    predictions = forward.issue_frequency(book, path, method_id=method.method_id, **args)
    book.clock = lambda: now + timedelta(days=3)
    observed = (now + timedelta(days=3)).isoformat()
    raw = (
        "fund_code,nav_date,unit_nav,observed_at,source\n"
        f"000001,2025-02-08,0.1,{observed},NA\n"
        f"000001,2025-03-02,0.11,{observed},NA\n"
        f"000002,2025-02-08,0.1,{observed},123\n"
        f"000002,2025-03-02,0.11,{observed},123\n"
    ).encode()
    history = nav_snapshot_csv.parse_nav_snapshot_csv(raw, now=book.clock())["history"]
    return book, method, predictions, raw, history


def test_new_forecasts_settle_both_paths_and_recompute_score(predictions):
    book, method, forecasts, raw, history = predictions
    assert all(p.snapshot_parser.parser_id == nav_snapshot_csv.PARSER_ID for p in forecasts)
    first = book.settle(forecasts[0].prediction_id, history)
    registration = register_settlement_input(book, raw)["registration"]["registration_id"]
    second = book.settle_registered(forecasts[1].prediction_id, registration, request_id="fixture")
    assert first.status == "settled" and first.source == "NA"
    assert second["outcome"].status == "settled" and second["outcome"].source == "123"
    with book.lock:
        _, verified = book._verified_outcome_rows(with_status=True)
    assert verified[second["outcome"].outcome_id] == "recomputed_current_environment"
    group = book.score()["groups"][f"forward_on_time/{method.method_id}"]
    assert group["settled"] == 2 and group["direction_accuracy"] == 1


def test_drift_makes_new_forecast_settlement_unknown(predictions, monkeypatch):
    book, method, forecasts, raw, history = predictions
    registration = register_settlement_input(book, raw)["registration"]["registration_id"]
    book.settle_registered(forecasts[0].prediction_id, registration, request_id="initial")
    monkeypatch.setattr(nav_snapshot_csv, "PARSER_ID", "changed_parser")
    with pytest.raises(ForecastParserUnavailable, match="冻结身份不一致"):
        book.settle(forecasts[1].prediction_id, history)
    group = book.score()["groups"][f"forward_on_time/{method.method_id}"]
    assert group["settled"] == 0 and group["verification_unknown"] == 1


def test_historical_forecast_retains_loose_snapshot_interpretation(tmp_path):
    now = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    book = Ledger(tmp_path / "ledger", clock=lambda: now)
    method = book.add_method(name="historical", hypothesis="fixture", files={"old": "method"})
    raw = (
        f"fund_code,nav_date,unit_nav,observed_at,source\n"
        f"000001,2025/02/08,1.0,{now.isoformat()},fixture\n"
    ).encode()
    digest = sha256(raw).hexdigest()
    archive = book.root / "snapshots" / f"{digest}.csv"
    archive.parent.mkdir()
    archive.write_bytes(raw)
    old = Forecast(
        fund_code="000001",
        base_nav_date=date(2025, 2, 8),
        target_nav_date=date(2025, 3, 2),
        information_cutoff=now,
        deadline=now,
        p_up=0.8,
        method_id=method.method_id,
        data_snapshot_sha256=digest,
        rationale="historical",
        prediction_id="old-id",
        issued_at=now,
        late=False,
    )
    book._append("predictions", old.model_dump(mode="json", exclude={"snapshot_parser"}))
    before = (book.root / "predictions.jsonl").read_bytes()
    book.clock = lambda: now + timedelta(days=3)
    history = pd.DataFrame(
        [
            {
                "fund_code": "000001",
                "nav_date": day,
                "unit_nav": value,
                "observed_at": book.clock().isoformat(),
                "source": "fixture",
            }
            for day, value in (("2025-02-08", 1.0), ("2025-03-02", 1.1))
        ]
    )
    assert book.settle("old-id", history).status == "settled"
    assert (book.root / "predictions.jsonl").read_bytes() == before
    assert book.score()["groups"][f"forward_on_time/{method.method_id}"]["settled"] == 1


@pytest.mark.parametrize("damage", ["snapshot", "method", "parser"])
def test_tampered_forecast_dependencies_are_rejected(predictions, damage):
    book, _, forecasts, _, history = predictions
    if damage == "snapshot":
        path = book.root / "snapshots" / f"{forecasts[0].data_snapshot_sha256}.csv"
        path.write_bytes(path.read_bytes() + b"\n")
    elif damage == "method":
        path = book.root / "methods.jsonl"
        rows = book._read("methods")
        rows[0]["hypothesis"] = "altered"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        path = book.root / "predictions.jsonl"
        rows = book._read("predictions")
        rows[0]["snapshot_parser"]["source_sha256"]["nav_snapshot_csv.py"] = "0" * 64
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        book.settle(forecasts[0].prediction_id, history)
    assert book.records("outcomes") == []
