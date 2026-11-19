"""用离线快照验证前向解析与历史批次身份的兼容边界。"""

from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path

import pytest

from fund_research import forward, nav_snapshot_csv
from fund_research.ledger import Ledger
from fund_research.models import Forecast, ForecastInput


@pytest.fixture
def fixture(tmp_path):
    now = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    book = Ledger(tmp_path / "ledger", clock=lambda: now)
    path = tmp_path / "history.csv"
    rows = ["fund_code,nav_date,unit_nav,observed_at,source"]
    for fund in ("000001", "000002"):
        for day in range(1, 9):
            value = "0.10000000000000002" if day == 7 else "0.1"
            source = "NA" if fund == "000001" else "123"
            rows.append(f"{fund},2025-02-{day:02},{value},{now.isoformat()},{source}")
    path.write_text("\n".join(rows) + "\n")
    args = dict(
        fund_codes=["000001", "000002"],
        target_nav_date=date(2025, 3, 2),
        information_cutoff=now,
        deadline=now,
        lookback_dates=1,
        expected_base_date=date(2025, 2, 8),
    )
    return book, path, now, args


def test_frequency_and_ledger_use_same_bytes_and_canonical_parser(fixture, monkeypatch):
    book, path, now, args = fixture
    method = forward.register_forward_method(book, fund_codes=args["fund_codes"], lookback_dates=1)
    assert method.files["nav_snapshot_csv.py"] == Path(nav_snapshot_csv.__file__).read_text()
    args["method_id"] = method.method_id
    raw = path.read_bytes()
    original = nav_snapshot_csv.parse_nav_snapshot_csv
    seen = []

    def capture(payload, **kwargs):
        result = original(payload, **kwargs)
        frame = result["history"]
        assert payload == raw and result["snapshot_sha256"] == sha256(raw).hexdigest()
        assert set(frame.source) == {"NA", "123"}
        assert (
            frame.loc[frame.nav_date == date(2025, 2, 7), "unit_nav"].iloc[0] == 0.10000000000000002
        )
        seen.append(result["snapshot_sha256"])
        return result

    monkeypatch.setattr(nav_snapshot_csv, "parse_nav_snapshot_csv", capture)
    forecasts = forward.issue_frequency(book, path, **args)
    assert len(seen) == 3
    assert all(f.data_snapshot_sha256 == sha256(raw).hexdigest() for f in forecasts)
    assert all(f.p_up == 1.0 for f in forecasts)
    assert (book.root / "snapshots" / f"{seen[0]}.csv").read_bytes() == raw


def test_parser_source_drift_changes_method_identity_and_blocks_partial_batch(fixture, monkeypatch):
    book, path, _, args = fixture
    method = forward.register_forward_method(book, fund_codes=args["fund_codes"], lookback_dates=1)
    args["method_id"] = method.method_id
    original_add = book.add_forecast
    original_read = forward.Path.read_text

    def interrupt(request, **kwargs):
        if book.records("predictions"):
            raise RuntimeError("interrupted")
        return original_add(request, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(book, "add_forecast", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            forward.issue_frequency(book, path, **args)
    prior = book.records("predictions")

    def changed_read(file, *pos, **kwargs):
        text = original_read(file, *pos, **kwargs)
        return text + "\n# revision\n" if file.name == "nav_snapshot_csv.py" else text

    monkeypatch.setattr(forward.Path, "read_text", changed_read)
    revised = forward.register_forward_method(book, fund_codes=args["fund_codes"], lookback_dates=1)
    assert revised.method_id != method.method_id
    with pytest.raises(ValueError, match="当前源码与登记方法不一致"):
        forward.issue_frequency(book, path, **args)
    assert book.records("predictions") == prior


@pytest.mark.parametrize("entry", ["frequency", "ledger"])
def test_new_forward_prediction_rejects_noncanonical_date(fixture, entry):
    book, path, now, args = fixture
    method = forward.register_forward_method(book, fund_codes=args["fund_codes"], lookback_dates=1)
    path.write_text(path.read_text().replace("2025-02-08", "2025/02/08"))
    if entry == "frequency":
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            forward.issue_frequency(book, path, method_id=method.method_id, **args)
    else:
        request = ForecastInput(
            fund_code="000001",
            base_nav_date=date(2025, 2, 8),
            target_nav_date=date(2025, 3, 2),
            information_cutoff=now,
            deadline=now,
            p_up=0.5,
            method_id=method.method_id,
            data_snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
            rationale="fixture",
        )
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            book.add_forecast(request, snapshot=path)
    assert book.records("predictions") == []


def test_replay_retains_historical_loose_date_contract(tmp_path):
    now = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    book = Ledger(tmp_path / "ledger", clock=lambda: now)
    method = book.add_method(name="replay", hypothesis="fixture", files={"fixture": "v1"})
    path = tmp_path / "history.csv"
    path.write_text(
        f"fund_code,nav_date,unit_nav,observed_at,source\n000001,2025/02/08,1.0,{now.isoformat()},fixture\n"
    )
    request = ForecastInput(
        fund_code="000001",
        base_nav_date=date(2025, 2, 8),
        target_nav_date=date(2025, 2, 9),
        information_cutoff=now,
        deadline=now,
        p_up=0.5,
        method_id=method.method_id,
        mode="replay",
        data_snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
        rationale="fixture",
    )
    assert book.add_forecast(request, snapshot=path).mode == "replay"


@pytest.mark.parametrize("complete", [False, True])
def test_old_method_batch_keeps_existing_records(fixture, monkeypatch, complete):
    book, path, now, args = fixture
    current_definition = forward._method_definition

    def old_definition(*pos, **kwargs):
        result = current_definition(*pos, **kwargs)
        del result["files"]["nav_snapshot_csv.py"]
        return result

    with monkeypatch.context() as patch:
        patch.setattr(forward, "_method_definition", old_definition)
        method = forward.register_forward_method(
            book, fund_codes=args["fund_codes"], lookback_dates=1
        )
        args["method_id"] = method.method_id
        # 离线直接构造旧格式记录，完整批次的字段和身份均与当年的账本一致。
        for fund in args["fund_codes"] if complete else args["fund_codes"][:1]:
            old = Forecast(
                fund_code=fund,
                base_nav_date=args["expected_base_date"],
                target_nav_date=args["target_nav_date"],
                information_cutoff=now,
                deadline=now,
                p_up=1.0,
                method_id=method.method_id,
                prediction_id=f"historical-{fund}",
                issued_at=now,
                late=False,
                data_snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
                rationale="historical fixture",
            )
            book._append("predictions", old.model_dump(mode="json", exclude={"snapshot_parser"}))
    prior = book.records("predictions")
    if complete:
        path.unlink()
        assert [x.prediction_id for x in forward.issue_frequency(book, path, **args)] == [
            x["prediction_id"] for x in prior
        ]
    else:
        with pytest.raises(ValueError, match="当前源码与登记方法不一致"):
            forward.issue_frequency(book, path, **args)
    assert book.records("predictions") == prior
