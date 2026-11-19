"""离线核验结算观察独立锚、旧记录边界和中断显式恢复。"""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_registered_settlement import rig as rig


def _setup(rig):
    ledger, clock, prediction, _, capture = rig
    ledger.settle_registered(prediction.prediction_id, capture(), request_id="initial")
    ledger.settle_registered(prediction.prediction_id, capture("0.99"), request_id="comparison")
    return ledger, clock, prediction, capture


def test_anchor_detects_deleted_or_truncated_observations(rig):
    ledger, _, _, _ = _setup(rig)
    assert ledger.settlement_observation_integrity()["status"] == "anchored"
    path = ledger.root / "settlement_observations.jsonl"
    original = path.read_bytes()
    for empty in (False, True):
        if empty:
            path.write_bytes(b"")
        else:
            path.unlink()
        with pytest.raises(ValueError, match="anchor mismatch"):
            ledger.records("settlement_observations")
        path.write_bytes(original)
    assert ledger.settlement_observation_integrity()["anchored_count"] == 1


def test_deleted_anchor_is_legacy_unknown_and_truncated_anchor_fails(rig):
    ledger, clock, prediction, capture = _setup(rig)
    clock[0] += __import__("datetime").timedelta(seconds=1)
    ledger.settle_registered(prediction.prediction_id, capture("1.0"), request_id="comparison-2")
    path = ledger.root / "settlement_observation_anchors.jsonl"
    original = path.read_bytes()
    path.write_bytes(original.splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="anchor mismatch"):
        ledger.settlement_observation_integrity()
    path.unlink()
    status = ledger.settlement_observation_integrity()
    assert status["status"] == "legacy_unknown" and status["legacy_count"] == 2
    assert status["whole_ledger_rollback"] == "unknown"


def test_prepared_but_missing_observation_requires_explicit_recovery(rig, monkeypatch):
    ledger, _, prediction, _, capture = rig
    ledger.settle_registered(prediction.prediction_id, capture(), request_id="initial")
    reg = capture("0.99")
    append = ledger._append

    def interrupted(name, row):
        if name == "settlement_observations":
            raise OSError("synthetic before observation write")
        return append(name, row)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="synthetic"):
        ledger.settle_registered(prediction.prediction_id, reg, request_id="comparison")
    with pytest.raises(ValueError, match="anchor mismatch"):
        ledger.records("settlement_observations")
    monkeypatch.setattr(ledger, "_append", append)
    with pytest.raises(ValueError, match="request mismatch"):
        ledger.recover_settlement_observation("wrong")
    recovery = ledger.recover_settlement_observation("comparison")
    assert recovery["original_persistence_order"] == "unknown" and recovery["created"]
    retry = ledger.recover_settlement_observation("comparison")
    assert not retry["created"] and retry["observation_id"] == recovery["observation_id"]
    assert ledger.settlement_observation_integrity()["status"] == "anchored"
    result = ledger.settle_registered(prediction.prediction_id, reg, request_id="comparison")
    assert (
        not result["created"] and result["observation"].observation_id == recovery["observation_id"]
    )


def test_old_observations_not_retroactively_certified(rig):
    ledger, _, prediction, capture = _setup(rig)
    (ledger.root / "settlement_observation_anchors.jsonl").unlink()
    assert ledger.settlement_observation_integrity()["status"] == "legacy_unknown"
    ledger.settle_registered(prediction.prediction_id, capture("1.0"), request_id="comparison-2")
    status = ledger.settlement_observation_integrity()
    assert status["status"] == "legacy_unknown"
    assert status["legacy_count"] == 1 and status["anchored_count"] == 1


def test_concurrent_identical_request_yields_one_anchor(rig):
    ledger, _, prediction, _, capture = rig
    ledger.settle_registered(prediction.prediction_id, capture(), request_id="initial")
    reg = capture("0.99")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: ledger.settle_registered(
                    prediction.prediction_id, reg, request_id="same"
                ),
                range(2),
            )
        )
    assert sorted(result["created"] for result in results) == [False, True]
    assert ledger.settlement_observation_integrity()["anchored_count"] == 1


def test_corrupt_anchor_line_fails_closed(rig):
    ledger, _, _, _ = _setup(rig)
    path = ledger.root / "settlement_observation_anchors.jsonl"
    row = json.loads(path.read_bytes())
    row["observation"]["candidate"]["actual_return"] = 99
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="anchor chain"):
        ledger.records("settlement_observations")


def test_delete_earlier_observation_preserving_later_row_fails(rig):
    from datetime import timedelta

    ledger, clock, prediction, capture = _setup(rig)
    clock[0] += timedelta(seconds=1)
    ledger.settle_registered(prediction.prediction_id, capture("1.0"), request_id="comparison-2")
    path = ledger.root / "settlement_observations.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[1])
    with pytest.raises(ValueError, match="anchor mismatch"):
        ledger.records("settlement_observations")
