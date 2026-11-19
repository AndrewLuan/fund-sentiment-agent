"""用离线合成账本验证前向周期冻结、完成时点、中断恢复与锁边界。

所有账户、基金行情及日期均为临时测试数据；验证拒绝历史回填、快照篡改和冲突，
不访问真实行情、不创建正式前向预测或真实订单。
"""

import sqlite3
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from fund_research import forward_cycle_registry as registry
from fund_research.ledger import Ledger
from fund_research.models import ForecastInput
from fund_research.paper import PaperStore


@pytest.fixture
def rig(tmp_path):
    now = [datetime(2026, 11, 3, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now[0])
    paper = PaperStore(tmp_path / "paper.sqlite3", clock=lambda: now[0])
    paper.create_account("frequency", "frequency", 100)
    method = ledger.add_method(name="fixture", hypothesis="fixture", files={"rule": "fixture"})
    snapshot = (tmp_path / "market.csv").resolve()
    pd.DataFrame(
        [
            dict(
                fund_code=code,
                nav_date="2026-11-03",
                unit_nav=1.2,
                observed_at=now[0].isoformat(),
                source="fixture",
            )
            for code in ("000001", "000002")
        ]
    ).to_csv(snapshot, index=False)
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[{"fee_rate": "0"}],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    context = dict(
        base_nav_date="2026-11-03",
        target_nav_date="2026-11-04",
        deadline=(now[0] + timedelta(minutes=14)).isoformat(),
        information_cutoff=now[0].isoformat(),
        snapshot_path=str(snapshot),
        snapshot_sha256=sha256(snapshot.read_bytes()).hexdigest(),
        method_id=method.method_id,
        funds={"000001": rules, "000002": rules},
        thresholds={"buy_threshold": 0.55, "sell_threshold": 0.45},
    )
    return ledger, paper, context, now


def record_forecast(ledger, context):
    ledger.add_forecast(
        ForecastInput(
            fund_code="000001",
            base_nav_date=context["base_nav_date"],
            target_nav_date=context["target_nav_date"],
            information_cutoff=context["information_cutoff"],
            deadline=context["deadline"],
            p_up=0.7,
            method_id=context["method_id"],
            data_snapshot_sha256=context["snapshot_sha256"],
            rationale="synthetic",
        ),
        snapshot=Path(context["snapshot_path"]),
    )


def test_freeze_read_idempotency_and_target_conflict(rig, tmp_path):
    ledger, paper, context, now = rig
    first = registry.freeze_cycle(ledger, paper, context)
    assert first["created"] is True
    assert first["context"]["target_nav_date"] == "2026-11-04"
    assert datetime.fromisoformat(first["proof"]["completed_at"]) == now[0]
    assert registry.read_cycle(ledger, first["cycle_id"])["event"] == first["event"]
    assert registry.read_cycle_for_target(ledger, "2026-11-04")["cycle_id"] == first["cycle_id"]
    assert registry.freeze_cycle(ledger, paper, context)["created"] is False
    altered = {**context, "thresholds": {"buy_threshold": 0.6, "sell_threshold": 0.4}}
    with pytest.raises(ValueError, match="different frozen context"):
        registry.freeze_cycle(ledger, paper, altered)
    other = PaperStore(tmp_path / "other.sqlite3", clock=lambda: now[0])
    other.create_account("frequency", "frequency", 100)
    with pytest.raises(ValueError, match="paper guard changed"):
        registry.freeze_cycle(ledger, other, context)
    assert len(ledger._read(registry._EVENTS)) == 1
    assert len(ledger._read(registry._RECEIPTS)) == 1
    assert len(ledger._read(registry._PROOFS)) == 1


@pytest.mark.parametrize("failure_name", [registry._EVENTS, registry._RECEIPTS, registry._PROOFS])
def test_interruption_recovers_only_before_deadline_without_actions(rig, monkeypatch, failure_name):
    ledger, paper, context, _ = rig
    original = ledger._append

    def interrupted(name, item):
        if name == failure_name:
            raise OSError("synthetic interrupt")
        return original(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="interrupt"):
        registry.freeze_cycle(ledger, paper, context)
    monkeypatch.setattr(ledger, "_append", original)
    events = ledger._read(registry._EVENTS)
    if events:
        with pytest.raises(ValueError, match="incomplete"):
            registry.read_cycle(ledger, events[0]["cycle_id"])
    result = registry.freeze_cycle(ledger, paper, context)
    assert result["created"] is (failure_name == registry._EVENTS)
    assert registry.read_cycle(ledger, result["cycle_id"])["proof"] == result["proof"]
    assert len(ledger._read(registry._EVENTS)) == 1
    assert len(ledger._read(registry._RECEIPTS)) == 1
    assert len(ledger._read(registry._PROOFS)) == 1


@pytest.mark.parametrize("stage", [registry._EVENTS, registry._RECEIPTS])
def test_crossing_deadline_cannot_create_completion_proof(rig, monkeypatch, stage):
    ledger, paper, context, now = rig
    original = ledger._append

    def cross(name, item):
        result = original(name, item)
        if name == stage:
            now[0] = datetime.fromisoformat(context["deadline"]) + timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", cross)
    with pytest.raises(ValueError, match="deadline|time window"):
        registry.freeze_cycle(ledger, paper, context)
    event = ledger._read(registry._EVENTS)[0]
    assert ledger._read(registry._PROOFS) == []
    with pytest.raises(ValueError, match="incomplete"):
        registry.read_cycle(ledger, event["cycle_id"])
    with pytest.raises(ValueError, match="deadline"):
        registry.freeze_cycle(ledger, paper, context)


@pytest.mark.parametrize("existing", ["prediction", "advice", "order"])
def test_existing_behavior_refuses_retroactive_registration(rig, existing):
    ledger, paper, context, now = rig
    if existing == "prediction":
        record_forecast(ledger, context)
    elif existing == "advice":
        paper.record_advice_batch(
            "frequency",
            [
                dict(
                    request_id="a",
                    fund_code="000001",
                    prediction_id="p",
                    execution_date="2026-11-04",
                    deadline=context["deadline"],
                    probability=0.8,
                    action="buy",
                )
            ],
        )
    else:
        paper.submit_order(
            "frequency", "a", "000001", "buy", "2026-11-04", context["funds"]["000001"], amount=10
        )
    with pytest.raises(ValueError, match="already exists"):
        registry.freeze_cycle(ledger, paper, context)
    assert ledger._read(registry._EVENTS) == []


def test_incomplete_record_cannot_be_recovered_after_prediction(rig, monkeypatch):
    ledger, paper, context, _ = rig
    original = ledger._append

    def interrupted(name, item):
        if name == registry._RECEIPTS:
            raise OSError("synthetic interrupt")
        return original(name, item)

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError):
        registry.freeze_cycle(ledger, paper, context)
    monkeypatch.setattr(ledger, "_append", original)
    record_forecast(ledger, context)
    with pytest.raises(ValueError, match="prediction already exists"):
        registry.freeze_cycle(ledger, paper, context)
    assert ledger._read(registry._RECEIPTS) == []


def test_snapshot_method_and_timing_validation(rig):
    ledger, paper, context, now = rig
    future = {**context, "information_cutoff": (now[0] + timedelta(minutes=1)).isoformat()}
    with pytest.raises(ValueError, match="information cutoff"):
        registry.freeze_cycle(ledger, paper, future)
    bad_method = {**context, "method_id": "unknown"}
    with pytest.raises(ValueError, match="method"):
        registry.freeze_cycle(ledger, paper, bad_method)
    path = Path(context["snapshot_path"])
    first = registry.freeze_cycle(ledger, paper, context)
    path.write_text("tampered")
    with pytest.raises(ValueError, match="sha256"):
        registry.read_cycle(ledger, first["cycle_id"])


def test_paper_write_lock_held_through_receipt(rig, monkeypatch):
    ledger, paper, context, _ = rig
    original = registry._snapshot
    probes = []

    def probe(*args):
        probes.append(1)
        if len(probes) == 2:
            with sqlite3.connect(paper.path, timeout=0, isolation_level=None) as db:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    db.execute("BEGIN IMMEDIATE")
        return original(*args)

    monkeypatch.setattr(registry, "_snapshot", probe)
    assert registry.freeze_cycle(ledger, paper, context)["receipt"]
    assert len(probes) >= 2


def test_read_does_not_create_artifact_directory(rig):
    ledger, _, _, _ = rig
    with pytest.raises(ValueError, match="unavailable"):
        registry.read_cycle(ledger, "a" * 64)
    assert not (ledger.root / registry._ARTIFACTS).exists()


def test_snapshot_parser_preserves_numeric_source_and_rejects_ambiguous_dates(rig):
    ledger, paper, context, _ = rig
    path = Path(context["snapshot_path"])
    frame = pd.read_csv(path, dtype={"fund_code": str})
    frame["source"] = "123"
    frame.loc[0, "unit_nav"] = 0.10000000000000002
    frame.to_csv(path, index=False)
    context["snapshot_sha256"] = sha256(path.read_bytes()).hexdigest()
    assert registry.freeze_cycle(ledger, paper, context)["created"]

    # 独立账本测试歧义日期拒绝；不能在已有周期上更改快照身份。
    other = Ledger(path.parent / "other-ledger", clock=ledger.clock)
    method = other.add_method(name="fixture", hypothesis="fixture", files={"rule": "fixture"})
    frame["nav_date"] = "20261103"
    frame.to_csv(path, index=False)
    context["snapshot_sha256"] = sha256(path.read_bytes()).hexdigest()
    context["method_id"] = method.method_id
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        registry.freeze_cycle(other, paper, context)


def test_corrupt_existing_prediction_does_not_bypass_preflight(rig):
    ledger, paper, context, _ = rig
    ledger._append("predictions", {"mode": "forward", "fund_code": "000001"})
    with pytest.raises(ValueError):
        registry.freeze_cycle(ledger, paper, context)
    assert ledger._read(registry._EVENTS) == []


def test_clock_rollback_cannot_validate_completed_cycle(rig):
    ledger, paper, context, now = rig
    first = registry.freeze_cycle(ledger, paper, context)
    now[0] -= timedelta(seconds=1)
    with pytest.raises(ValueError, match="cycle event"):
        registry.read_cycle(ledger, first["cycle_id"])


def test_fsync_failure_cannot_create_proof_until_recovery(rig, monkeypatch):
    ledger, paper, context, now = rig
    original = registry._sync_registry
    failure = [True]

    def interrupted(target, check, *, include_v2=False):
        if failure[0] and (target.root / f"{registry._RECEIPTS}.jsonl").exists():
            raise OSError("synthetic receipt fsync failure")
        return original(target, check, include_v2=include_v2)

    monkeypatch.setattr(registry, "_sync_registry", interrupted)
    with pytest.raises(OSError, match="receipt fsync"):
        registry.freeze_cycle(ledger, paper, context)
    assert ledger._read(registry._PROOFS) == []
    failure[0] = False
    now[0] += timedelta(seconds=1)
    result = registry.freeze_cycle(ledger, paper, context)
    assert datetime.fromisoformat(result["proof"]["completed_at"]) == now[0]
