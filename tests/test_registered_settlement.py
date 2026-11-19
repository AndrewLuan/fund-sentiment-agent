"""离线验证登记净值字节与结算结果的绑定、兼容和持久化重试。"""

import multiprocessing
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pandas as pd
import pytest

from fund_research.forward import settle_previous_registered
from fund_research.ledger import Ledger
from fund_research.models import ForecastInput
from fund_research.settlement_input_registry import register_settlement_input

INITIAL = datetime(2026, 10, 28, 12, tzinfo=timezone.utc)
FINAL = datetime(2026, 10, 30, 12, tzinfo=timezone.utc)


@pytest.fixture
def rig(tmp_path):
    clock = [INITIAL]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    method = ledger.add_method(name="fixture", hypothesis="fixture", files={"a": "b"})
    history = pd.DataFrame(
        [
            dict(
                fund_code="000001",
                nav_date="2026-10-27",
                unit_nav=1.0,
                observed_at="2026-10-28T11:00:00Z",
                source="fixture",
            ),
            dict(
                fund_code="000001",
                nav_date="2026-10-28",
                unit_nav=1.1,
                observed_at="2026-10-28T11:00:00Z",
                source="fixture",
            ),
        ]
    )
    path = tmp_path / "forecast.csv"
    history.to_csv(path, index=False)
    prediction = ledger.add_forecast(
        ForecastInput(
            fund_code="000001",
            base_nav_date="2026-10-28",
            target_nav_date="2026-10-29",
            information_cutoff="2026-10-28T12:00:00Z",
            deadline="2026-10-28T12:01:00Z",
            p_up=0.8,
            method_id=method.method_id,
            data_snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
            rationale="fixture",
        ),
        snapshot=path,
    )
    clock[0] = FINAL

    def capture(target="1.21", source="fixture", observed="2026-10-30T11:00:00Z"):
        payload = (
            "fund_code,nav_date,unit_nav,observed_at,source\n"
            f"000001,2026-10-28,1.1,{observed},{source}\n"
            f"000001,2026-10-29,{target},{observed},{source}\n"
        ).encode()
        return register_settlement_input(ledger, payload)["registration"]["registration_id"]

    return ledger, clock, prediction, history, capture


def test_legacy_settled_comparison_preserves_outcome_and_score(rig):
    ledger, clock, prediction, history, capture = rig
    later = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    dict(
                        fund_code="000001",
                        nav_date="2026-10-29",
                        unit_nav=1.21,
                        observed_at="2026-10-30T11:00:00Z",
                        source="fixture",
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    old = ledger.settle(prediction.prediction_id, later)
    before = (ledger.root / "outcomes.jsonl").read_bytes()
    score = ledger.score()
    registration = capture("0.99")
    result = ledger.settle_registered(prediction.prediction_id, registration, request_id="legacy-1")
    assert result["kind"] == "observation" and result["outcome"].outcome_id == old.outcome_id
    assert result["observation"].reason == "legacy_comparison_unknown"
    assert (ledger.root / "outcomes.jsonl").read_bytes() == before
    assert ledger.score() == score
    assert (
        ledger.settle_registered(prediction.prediction_id, registration, request_id="legacy-1")[
            "created"
        ]
        is False
    )
    assert len(ledger.records("settlement_observations")) == 1
    with pytest.raises(ValueError, match="request identity conflict"):
        ledger.settle_registered(prediction.prediction_id, capture("1.3"), request_id="legacy-1")


def test_old_pending_first_settled_is_single_bound_row(rig):
    ledger, _, prediction, history, capture = rig
    pending = ledger.settle(prediction.prediction_id, history)
    assert pending.status == "pending"
    registration = capture()
    result = ledger.settle_registered(
        prediction.prediction_id, registration, request_id="capture-1"
    )
    outcome = result["outcome"]
    assert result["kind"] == "outcome" and result["created"]
    assert outcome.previous_outcome_id == pending.outcome_id
    assert outcome.actual_return == pytest.approx(0.1)
    assert outcome.settlement_provenance.registration_id == registration
    assert outcome.settlement_provenance.change_reason == "first_settlement"
    repeated = ledger.settle_registered(
        prediction.prediction_id, registration, request_id="capture-1"
    )
    assert not repeated["created"] and repeated["outcome"] == outcome
    with pytest.raises(ValueError, match="request identity conflict"):
        ledger.settle_registered(
            prediction.prediction_id, registration, request_id="capture-1", events_checked=True
        )
    assert len(ledger.records("outcomes")) == 2


def test_new_input_revision_and_metadata_only_observation(rig):
    ledger, _, prediction, _, capture = rig
    first = ledger.settle_registered(prediction.prediction_id, capture(), request_id="first")[
        "outcome"
    ]
    same = ledger.settle_registered(
        prediction.prediction_id, capture(observed="2026-10-30T11:30:00Z"), request_id="same"
    )
    assert (
        same["kind"] == "observation" and same["observation"].reason == "unchanged_values_new_input"
    )
    assert same["outcome"].outcome_id == first.outcome_id
    changed = ledger.settle_registered(
        prediction.prediction_id, capture("0.99"), request_id="changed"
    )
    assert changed["kind"] == "observation"
    assert changed["observation"].reason == "nav_version_order_unknown"
    assert changed["outcome"].outcome_id == first.outcome_id
    assert changed["observation"].candidate["actual_return"] == pytest.approx(-0.1)
    assert ledger.score()["groups"][f"forward_on_time/{prediction.method_id}"][
        "brier_score"
    ] == pytest.approx(0.04)


def test_older_registered_input_cannot_roll_back_newer_result(rig):
    ledger, clock, prediction, _, capture = rig
    older = capture("0.99", observed="2026-10-30T10:00:00Z")
    clock[0] += timedelta(seconds=1)
    newer = capture("1.21", observed="2026-10-30T11:00:00Z")
    first = ledger.settle_registered(prediction.prediction_id, newer, request_id="newer")["outcome"]
    outcome_bytes = (ledger.root / "outcomes.jsonl").read_bytes()
    result = ledger.settle_registered(prediction.prediction_id, older, request_id="older")
    assert result["kind"] == "observation"
    assert result["observation"].reason == "nav_version_order_unknown"
    assert result["outcome"].outcome_id == first.outcome_id
    assert (ledger.root / "outcomes.jsonl").read_bytes() == outcome_bytes


def test_older_same_price_event_update_does_not_replace_input_provenance(rig):
    ledger, clock, prediction, _, capture = rig
    older = capture("1.21", source="older", observed="2026-10-30T10:00:00Z")
    clock[0] += timedelta(seconds=1)
    newer = capture("1.21", source="newer", observed="2026-10-30T11:00:00Z")
    first = ledger.settle_registered(prediction.prediction_id, newer, request_id="newer")["outcome"]
    before = (ledger.root / "outcomes.jsonl").read_bytes()
    result = ledger.settle_registered(
        prediction.prediction_id,
        older,
        request_id="old-event",
        event_flags=["fixture-event"],
        events_checked=True,
    )
    assert (
        result["kind"] == "observation"
        and result["observation"].reason == "nav_version_order_unknown"
    )
    assert result["outcome"].settlement_provenance.registration_id == newer
    assert (ledger.root / "outcomes.jsonl").read_bytes() == before
    update = ledger.settle_registered(
        prediction.prediction_id,
        newer,
        request_id="current-event",
        event_flags=["fixture-event"],
        events_checked=True,
    )
    assert update["kind"] == "outcome"
    assert update["outcome"].settlement_provenance.registration_id == newer
    assert update["outcome"].settlement_provenance.change_reason == "event_update"
    assert update["outcome"].previous_outcome_id == first.outcome_id


def test_bound_chain_cannot_downgrade_to_legacy_result(rig):
    ledger, clock, prediction, _, capture = rig
    registration = capture()
    first = ledger.settle_registered(prediction.prediction_id, registration, request_id="bound")[
        "outcome"
    ]
    legacy = first.model_dump(mode="json", exclude={"settlement_provenance"})
    legacy.update(
        outcome_id="forged-legacy", previous_outcome_id=first.outcome_id, actual_return=-0.1
    )
    ledger._append("outcomes", legacy)
    saved = (ledger.root / "outcomes.jsonl").read_bytes()
    for read in (
        ledger.score,
        ledger.forecast_report,
        lambda: ledger.forecast_research_feedback(clock[0]),
        lambda: ledger.records("outcomes"),
        lambda: ledger.settle_registered(prediction.prediction_id, registration, request_id="read"),
    ):
        with pytest.raises(ValueError, match="invalid settlement outcome chain"):
            read()
    assert (ledger.root / "outcomes.jsonl").read_bytes() == saved


def test_parser_change_is_independent_observation(rig, monkeypatch):
    from fund_research import nav_snapshot_csv

    ledger, _, prediction, _, capture = rig
    # 模拟此前没有解析器身份的预测，验证历史结算比较语义。
    rows = ledger._read("predictions")
    for row in rows:
        row.pop("snapshot_parser", None)
    import json

    (ledger.root / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    first = ledger.settle_registered(prediction.prediction_id, capture(), request_id="first")[
        "outcome"
    ]
    monkeypatch.setattr(nav_snapshot_csv, "PARSER_ID", "alternate_parser_fixture")
    second = ledger.settle_registered(
        prediction.prediction_id, capture("0.99"), request_id="other-parser"
    )
    assert second["kind"] == "observation" and second["observation"].reason == "parser_reevaluation"
    assert second["outcome"].outcome_id == first.outcome_id
    assert len(ledger.records("outcomes")) == 1


def test_parser_change_cannot_silently_settle_a_bound_pending_result(rig, monkeypatch):
    from fund_research import nav_snapshot_csv

    ledger, _, prediction, _, capture = rig
    # 模拟此前没有解析器身份的预测，保持旧 pending 记录的比较契约。
    rows = ledger._read("predictions")
    for row in rows:
        row.pop("snapshot_parser", None)
    import json

    (ledger.root / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pending_csv = (
        b"fund_code,nav_date,unit_nav,observed_at,source\n"
        b"000001,2026-10-28,1.1,2026-10-30T11:00:00Z,fixture\n"
    )
    pending_input = register_settlement_input(ledger, pending_csv)["registration"][
        "registration_id"
    ]
    pending = ledger.settle_registered(
        prediction.prediction_id, pending_input, request_id="pending"
    )["outcome"]
    assert pending.status == "pending"
    monkeypatch.setattr(nav_snapshot_csv, "PARSER_ID", "alternate_parser_fixture")
    result = ledger.settle_registered(
        prediction.prediction_id, capture(), request_id="different-parser"
    )
    assert result["kind"] == "observation"
    assert result["observation"].reason == "parser_reevaluation"
    assert result["outcome"].outcome_id == pending.outcome_id
    assert len(ledger.records("outcomes")) == 1


def test_same_input_different_calculation_fails_closed(rig, monkeypatch):
    from fund_research import nav_snapshot_csv

    ledger, _, prediction, _, capture = rig
    registration = capture()
    ledger.settle_registered(prediction.prediction_id, registration, request_id="first")
    original = nav_snapshot_csv.parse_nav_snapshot_csv

    def altered(payload, *, now):
        result = original(payload, now=now)
        result["history"].loc[
            result["history"].nav_date.astype(str) == "2026-10-29", "unit_nav"
        ] = 0.99
        return result

    monkeypatch.setattr(nav_snapshot_csv, "parse_nav_snapshot_csv", altered)
    with pytest.raises(ValueError, match="same settlement bytes produced different values"):
        ledger.settle_registered(prediction.prediction_id, registration, request_id="again")
    with pytest.raises(ValueError, match="bound settlement recomputation mismatch"):
        ledger.records("outcomes")
    monkeypatch.setattr(nav_snapshot_csv, "parse_nav_snapshot_csv", original)
    assert len(ledger.records("outcomes")) == 1


def test_outcome_fsync_error_retries_same_row(rig, monkeypatch):
    import os

    ledger, clock, prediction, _, capture = rig
    registration = capture()
    outcome_path = ledger.root / "outcomes.jsonl"
    original = os.fsync

    def fail(fd):
        if outcome_path.exists():
            left, right = os.fstat(fd), outcome_path.stat()
            if (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino):
                raise OSError("outcome fsync failed")
        return original(fd)

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="outcome fsync failed"):
        ledger.settle_registered(prediction.prediction_id, registration, request_id="first")
    original_row = ledger._read("outcomes")[0]
    monkeypatch.setattr(os, "fsync", original)
    clock[0] += timedelta(seconds=1)
    retry = ledger.settle_registered(prediction.prediction_id, registration, request_id="first")
    assert not retry["created"] and retry["outcome"].outcome_id == original_row["outcome_id"]
    assert len(ledger._read("outcomes")) == 1


def test_observation_fsync_error_preserves_legacy_score_and_retries(rig, monkeypatch):
    import os

    ledger, clock, prediction, history, capture = rig
    history = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    dict(
                        fund_code="000001",
                        nav_date="2026-10-29",
                        unit_nav=1.21,
                        observed_at="2026-10-30T11:00:00Z",
                        source="fixture",
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    prior = ledger.settle(prediction.prediction_id, history)
    before = (ledger.root / "outcomes.jsonl").read_bytes()
    registration = capture("0.99")
    path = ledger.root / "settlement_observations.jsonl"
    original = os.fsync

    def fail(fd):
        if path.exists():
            left, right = os.fstat(fd), path.stat()
            if (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino):
                raise OSError("observation fsync failed")
        return original(fd)

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="observation fsync failed"):
        ledger.settle_registered(prediction.prediction_id, registration, request_id="comparison")
    recorded = ledger._read("settlement_observations")[0]
    monkeypatch.setattr(os, "fsync", original)
    clock[0] += timedelta(seconds=1)
    retry = ledger.settle_registered(
        prediction.prediction_id, registration, request_id="comparison"
    )
    assert retry["created"] is False and retry["outcome"].outcome_id == prior.outcome_id
    assert retry["observation"].observation_id == recorded["observation_id"]
    assert (ledger.root / "outcomes.jsonl").read_bytes() == before


def test_written_outcome_source_corruption_blocks_retry_and_score(rig, monkeypatch):
    from fund_research import settlement_input_registry as module

    ledger, _, prediction, _, capture = rig
    registration = capture()
    identity = ledger._read(module._EVENTS)[0]["identity"]
    path = ledger.root / module._ARTIFACTS / f"{identity['snapshot_sha256']}.bin"
    source_bytes = path.read_bytes()
    original = ledger._append

    def append_then_damage(name, value):
        result = original(name, value)
        if name == "outcomes":
            path.write_bytes(b"damaged")
        return result

    monkeypatch.setattr(ledger, "_append", append_then_damage)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ledger.settle_registered(prediction.prediction_id, registration, request_id="first")
    assert len(ledger._read("outcomes")) == 1
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ledger.score()
    monkeypatch.setattr(ledger, "_append", original)
    path.write_bytes(source_bytes)
    retry = ledger.settle_registered(prediction.prediction_id, registration, request_id="first")
    assert retry["created"] is False and len(ledger._read("outcomes")) == 1


def test_corrupt_input_and_half_outcome_are_not_used(rig):
    from fund_research import settlement_input_registry as module

    ledger, _, prediction, _, capture = rig
    registration = capture()
    snapshot = ledger._read(module._EVENTS)[0]["identity"]["snapshot_sha256"]
    path = ledger.root / module._ARTIFACTS / f"{snapshot}.bin"
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ledger.settle_registered(prediction.prediction_id, registration, request_id="first")
    assert ledger._read("outcomes") == []
    (ledger.root / "outcomes.jsonl").write_bytes(b'{"partial":')
    with pytest.raises(ValueError, match="incomplete settlement log"):
        ledger.settle_registered(prediction.prediction_id, registration, request_id="first")


def test_parser_dependency_mismatch_cannot_create_bound_outcome(rig, monkeypatch):
    from fund_research import settlement_input_registry as module

    ledger, _, prediction, _, capture = rig
    registration = capture()
    original = module._source_material

    def changed():
        sources, environment = original()
        return sources, dict(environment, pandas_version="different")

    monkeypatch.setattr(module, "_source_material", changed)
    with pytest.raises(ValueError, match="parser environment differs"):
        ledger.settle_registered(prediction.prediction_id, registration, request_id="first")
    assert ledger._read("outcomes") == []


def test_score_rechecks_bound_input_and_legacy_cannot_bypass(rig):
    from fund_research import settlement_input_registry as module

    ledger, _, prediction, history, capture = rig
    registration = capture()
    ledger.settle_registered(prediction.prediction_id, registration, request_id="first")
    assert ledger.score()["groups"][f"forward_on_time/{prediction.method_id}"]["settled"] == 1
    with pytest.raises(ValueError, match="settle_registered"):
        ledger.settle(prediction.prediction_id, history)
    identity = ledger._read(module._EVENTS)[0]["identity"]
    path = ledger.root / module._ARTIFACTS / f"{identity['snapshot_sha256']}.bin"
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ledger.score()
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ledger.forecast_report()


def test_tampered_bound_outcome_is_not_scored(rig):
    import json

    ledger, _, prediction, _, capture = rig
    ledger.settle_registered(prediction.prediction_id, capture(), request_id="first")
    path = ledger.root / "outcomes.jsonl"
    row = json.loads(path.read_text())
    row["actual_return"] = 99
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="invalid settlement outcome provenance"):
        ledger.score()


def test_rehashed_wrong_outcome_fails_recalculation(rig):
    import json

    from fund_research.ledger import _registered_outcome_sha256

    ledger, _, prediction, _, capture = rig
    ledger.settle_registered(prediction.prediction_id, capture(), request_id="first")
    path = ledger.root / "outcomes.jsonl"
    row = json.loads(path.read_text())
    row["actual_return"] = -0.9
    row["settlement_provenance"]["event_sha256"] = _registered_outcome_sha256(row)
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="recomputation mismatch"):
        ledger.score()
    with pytest.raises(ValueError, match="recomputation mismatch"):
        ledger.forecast_report()


def test_parser_environment_unavailable_marks_bound_result_unknown(rig, monkeypatch):
    from fund_research import settlement_input_registry as module

    ledger, clock, prediction, _, capture = rig
    outcome = ledger.settle_registered(prediction.prediction_id, capture(), request_id="first")[
        "outcome"
    ]
    assert outcome.settlement_provenance.input_persisted_at == outcome.recorded_at
    assert outcome.settlement_provenance.registration_order_status == "unknown"
    original = module._source_material

    def changed():
        sources, environment = original()
        return sources, dict(environment, pandas_version="different")

    monkeypatch.setattr(module, "_source_material", changed)
    group = ledger.score()["groups"][f"forward_on_time/{prediction.method_id}"]
    assert group["settled"] == 0 and group["verification_unknown"] == 1
    assert group["brier_score"] is None
    case = ledger.forecast_report()["cases"][0]
    assert case["feedback_status"] == "unknown" and case["y_up"] is None
    assert case["settlement_verification"]["status"] == "parser_environment_unavailable"
    assert case["settlement_verification"]["registration_order_status"] == "unknown"
    research = ledger.forecast_research_feedback(clock[0])
    assert research["cases"][0]["feedback_status"] == "unknown"
    assert research["summaries"][0]["unknown"] == 1


def test_public_observation_read_rejects_tampered_candidate(rig):
    import json

    ledger, _, prediction, history, capture = rig
    history = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    dict(
                        fund_code="000001",
                        nav_date="2026-10-29",
                        unit_nav=1.21,
                        observed_at="2026-10-30T11:00:00Z",
                        source="fixture",
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    ledger.settle(prediction.prediction_id, history)
    ledger.settle_registered(prediction.prediction_id, capture("0.99"), request_id="comparison")
    path = ledger.root / "settlement_observations.jsonl"
    row = json.loads(path.read_text())
    row["candidate"]["actual_return"] = 999
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="invalid settlement comparison observation"):
        ledger.records("settlement_observations")


@pytest.mark.parametrize("source", ["NA", "123"])
def test_registered_settlement_preserves_literal_source(rig, source):
    ledger, _, prediction, _, capture = rig
    result = ledger.settle_registered(
        prediction.prediction_id, capture(source=source), request_id="first"
    )
    assert result["outcome"].source == source
    assert result["outcome"].settlement_provenance.source_authentication == "unknown"
    assert result["outcome"].settlement_provenance.runtime_source_equivalence == "unknown"


def test_registered_forward_batch_is_idempotent(rig):
    from datetime import date

    ledger, _, prediction, _, capture = rig
    registration = capture()
    args = dict(batch_id="captured-batch", before_target_date=date(2026, 10, 30))
    first = settle_previous_registered(ledger, {"000001": registration}, **args)
    retry = settle_previous_registered(ledger, {"000001": registration}, **args)
    assert first[0]["outcome"].prediction_id == prediction.prediction_id
    assert first[0]["created"] is True and retry[0]["created"] is False
    assert first[0]["outcome"].outcome_id == retry[0]["outcome"].outcome_id


def test_registered_batch_cannot_replace_input_under_same_identity(rig):
    from datetime import date

    ledger, _, prediction, _, capture = rig
    args = dict(batch_id="same-batch", before_target_date=date(2026, 10, 30))
    first = settle_previous_registered(ledger, {"000001": capture()}, **args)
    before = (ledger.root / "outcomes.jsonl").read_bytes()
    with pytest.raises(ValueError, match="request identity conflict"):
        settle_previous_registered(ledger, {"000001": capture("0.99")}, **args)
    assert first[0]["outcome"].prediction_id == prediction.prediction_id
    assert (ledger.root / "outcomes.jsonl").read_bytes() == before


def test_registered_forward_batch_uses_each_available_fund(rig, tmp_path):
    from datetime import date

    ledger, clock, first, history, capture = rig
    clock[0] = INITIAL
    second_history = history.copy()
    second_history["fund_code"] = "000002"
    path = tmp_path / "second.csv"
    second_history.to_csv(path, index=False)
    request = ForecastInput.model_validate(
        first.model_dump(include=set(ForecastInput.model_fields))
        | {"fund_code": "000002", "data_snapshot_sha256": sha256(path.read_bytes()).hexdigest()}
    )
    second = ledger.add_forecast(request, snapshot=path)
    clock[0] = FINAL
    first_input = capture()
    second_csv = (
        b"fund_code,nav_date,unit_nav,observed_at,source\n"
        b"000002,2026-10-28,1.1,2026-10-30T11:00:00Z,fixture\n"
        b"000002,2026-10-29,1.3,2026-10-30T11:00:00Z,fixture\n"
    )
    second_input = register_settlement_input(ledger, second_csv)["registration"]["registration_id"]
    args = dict(batch_id="partial-batch", before_target_date=date(2026, 10, 30))
    partial = settle_previous_registered(ledger, {"000001": first_input}, **args)
    assert len(partial) == 1 and partial[0]["outcome"].prediction_id == first.prediction_id
    assert len(ledger.records("outcomes")) == 1
    complete = settle_previous_registered(
        ledger, {"000001": first_input, "000002": second_input}, **args
    )
    by_prediction = {item["outcome"].prediction_id: item for item in complete}
    assert by_prediction[first.prediction_id]["created"] is False
    assert by_prediction[second.prediction_id]["created"] is True
    assert (
        by_prediction[second.prediction_id]["outcome"].settlement_provenance.registration_id
        == second_input
    )


@pytest.mark.parametrize("partial", [False, True])
def test_old_frequency_method_cannot_mix_after_source_change(tmp_path, monkeypatch, partial):
    from datetime import date
    from pathlib import Path

    from fund_research.forward import issue_frequency, register_forward_method

    ledger = Ledger(tmp_path / "method-ledger", clock=lambda: INITIAL)
    funds = ["000001", "000002"]
    path = tmp_path / "method.csv"
    pd.DataFrame(
        [
            dict(
                fund_code=fund,
                nav_date=day,
                unit_nav=1 + i * 0.01,
                observed_at="2026-10-28T11:00:00Z",
                source="fixture",
            )
            for fund in funds
            for i, day in enumerate(pd.date_range("2026-10-19", periods=10))
        ]
    ).to_csv(path, index=False)
    original_read = Path.read_text

    def old_source(file, *args, **kwargs):
        text = original_read(file, *args, **kwargs)
        return text + "\n# frozen historical source\n" if file.name == "ledger.py" else text

    with monkeypatch.context() as patch:
        from fund_research.models import Forecast

        patch.setattr(Path, "read_text", old_source)
        method = register_forward_method(ledger, fund_codes=funds, lookback_dates=2)
        args = dict(
            fund_codes=funds,
            target_nav_date=date(2026, 10, 29),
            information_cutoff=INITIAL,
            deadline=INITIAL,
            method_id=method.method_id,
            expected_base_date=date(2026, 10, 28),
            lookback_dates=2,
        )
        original = []
        for fund in funds[:1] if partial else funds:
            old = Forecast(
                fund_code=fund,
                base_nav_date=args["expected_base_date"],
                target_nav_date=args["target_nav_date"],
                information_cutoff=INITIAL,
                deadline=INITIAL,
                p_up=1.0,
                method_id=method.method_id,
                prediction_id=f"historical-{fund}",
                issued_at=INITIAL,
                late=False,
                data_snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
                rationale="historical fixture",
            )
            ledger._append("predictions", old.model_dump(mode="json", exclude={"snapshot_parser"}))
            original.append(old)
    before = (ledger.root / "predictions.jsonl").read_bytes()
    new_method = register_forward_method(ledger, fund_codes=funds, lookback_dates=2)
    assert new_method.method_id != method.method_id
    if partial:
        with pytest.raises(ValueError, match="当前源码与登记方法不一致"):
            issue_frequency(ledger, path, **args)
    else:
        assert issue_frequency(ledger, path, **args) == original
    assert (ledger.root / "predictions.jsonl").read_bytes() == before


def _worker(root, prediction_id, registration_id, barrier, queue):
    try:
        ledger = Ledger(root, clock=lambda: FINAL)
        barrier.wait(timeout=10)
        result = ledger.settle_registered(prediction_id, registration_id, request_id="parallel")
        queue.put(("ok", result["created"], result["outcome"].outcome_id))
    except Exception as exc:
        queue.put(("error", repr(exc), None))


def test_concurrent_same_request_creates_one_outcome(rig):
    ledger, _, prediction, _, capture = rig
    registration = capture()
    context = multiprocessing.get_context("spawn")
    barrier, queue = context.Barrier(2), context.Queue()
    workers = [
        context.Process(
            target=_worker,
            args=(ledger.root, prediction.prediction_id, registration, barrier, queue),
        )
        for _ in range(2)
    ]
    try:
        for worker in workers:
            worker.start()
        output = [queue.get(timeout=20) for _ in workers]
        for worker in workers:
            worker.join(timeout=20)
            assert worker.exitcode == 0
        assert all(item[0] == "ok" for item in output), output
        assert sorted(item[1] for item in output) == [False, True]
        assert output[0][2] == output[1][2]
        assert len(ledger._read("outcomes")) == 1
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        queue.close()
