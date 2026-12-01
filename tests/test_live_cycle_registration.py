"""用临时账本验证前向周期证明在预测和模拟指令之前完成。

覆盖 preparing 清单、登记断点、截止、旧周期、时间戳相等和刷新恢复；所有行情、
账户及预测均为受控时钟下的离线合成数据，不访问网络或正式账户。
"""

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
import test_live
from live_proof_fixtures import add_proven_forecast

from fund_research import forward_cycle_registry as registry
from fund_research.models import EvidenceInput, Forecast, ForecastInput
from fund_research.paper import _instant

rig = test_live.rig


def test_registered_context_is_completed_before_predictions_and_orders(rig, monkeypatch):
    live, clock, _ = rig
    from fund_research import live as live_module

    original = live_module.issue_frequency
    calls = []

    def issue(*args, **kwargs):
        cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
        proof = registry.read_cycle(live.ledger, cycle["registry"]["cycle_id"])
        assert proof["context"]["target_nav_date"] == cycle["target_nav_date"]
        assert not live.ledger.records("predictions")
        assert all(
            not live.paper.report(account, [])["orders"] for account in live.paper.accounts()
        )
        calls.append(proof)
        return original(*args, **kwargs)

    monkeypatch.setattr(live_module, "issue_frequency", issue)
    report = live.cycle()
    assert len(calls) == 1
    assert report["cycle_status"]["registry"]["status"] == "complete"
    assert report["cycle_status"]["registry"]["timing"] == "same_instant_unverified"
    assert _instant(calls[0]["proof"]["completed_at"]) == _instant(clock[0])
    assert all(
        _instant(row["issued_at"]) == _instant(clock[0])
        for row in live.ledger.records("predictions")
    )
    assert len(live.paper.report("frequency", [])["orders"]) == 2


def test_strict_clock_order_is_reported_when_observable(rig, monkeypatch):
    live, clock, _ = rig
    original = registry.freeze_cycle

    def freeze(*args, **kwargs):
        result = original(*args, **kwargs)
        clock[0] += timedelta(microseconds=1)
        return result

    monkeypatch.setattr(registry, "freeze_cycle", freeze)
    report = live.cycle()
    assert report["cycle_status"]["registry"]["timing"] == "strict_or_pending"
    proof = registry.read_cycle_for_target(live.ledger, "2025-03-04")
    assert all(
        _instant(row["issued_at"]) > _instant(proof["proof"]["completed_at"])
        for row in live.ledger.records("predictions")
    )


@pytest.mark.parametrize("stage", [registry._EVENTS, registry._RECEIPTS, registry._PROOFS])
def test_interrupted_registration_resumes_from_same_preparing_context(rig, monkeypatch, stage):
    live, _, _ = rig
    original = live.ledger._append

    def interrupted(name, item):
        if name == stage:
            raise SystemExit("synthetic registry interruption")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", interrupted)
    with pytest.raises(SystemExit, match="interruption"):
        live.cycle()
    path = live.root / "cycle-latest.json"
    preparing = json.loads(path.read_bytes())
    assert preparing["baseline_status"] == "preparing" and preparing["registry"]["cycle_id"]
    assert not live.ledger.records("predictions")
    assert all(not live.paper.report(account, [])["orders"] for account in live.paper.accounts())
    monkeypatch.setattr(live.ledger, "_append", original)
    monkeypatch.setattr(live, "fetcher", lambda code: pytest.fail("恢复不可再次取数"))
    report = live.cycle()
    ready = json.loads(path.read_bytes())
    assert ready == {**preparing, "baseline_status": "ready"}
    assert report["cycle_status"]["registry"]["status"] == "complete"
    assert len(live.ledger._read(registry._EVENTS)) == 1
    assert len(live.ledger._read(registry._RECEIPTS)) == 1
    assert len(live.ledger._read(registry._PROOFS)) == 1
    assert len(live.paper.report("frequency", [])["orders"]) == 2


def test_completed_proof_survives_crash_before_first_prediction(rig, monkeypatch):
    live, _, _ = rig
    from fund_research import live as live_module

    original = live_module.issue_frequency

    def interrupted(*args, **kwargs):
        raise SystemExit("synthetic before prediction")

    monkeypatch.setattr(live_module, "issue_frequency", interrupted)
    with pytest.raises(SystemExit):
        live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    assert (
        registry.cycle_registration_status(live.ledger, cycle["target_nav_date"])["status"]
        == "complete"
    )
    assert not live.ledger.records("predictions")
    monkeypatch.setattr(live_module, "issue_frequency", original)
    live.cycle()
    assert len(live.ledger._read(registry._EVENTS)) == 1
    assert len(live.paper.report("frequency", [])["orders"]) == 2


def test_registration_crossing_deadline_creates_no_prediction_or_order(rig, monkeypatch):
    live, clock, _ = rig
    original = live.ledger._append

    def crosses_deadline(name, item):
        result = original(name, item)
        if name == registry._EVENTS:
            clock[0] = clock[0].replace(hour=20, minute=46)
        return result

    monkeypatch.setattr(live.ledger, "_append", crosses_deadline)
    with pytest.raises(ValueError, match="time window|deadline"):
        live.cycle()
    assert not live.ledger.records("predictions")
    assert not live.ledger._read(registry._PROOFS)
    assert all(not live.paper.report(account, [])["orders"] for account in live.paper.accounts())
    assert registry.cycle_registration_status(live.ledger, "2025-03-04")["status"] == "expired"


def test_prediction_timestamp_before_proof_is_rejected(rig):
    live, clock, _ = rig
    live.cycle()
    predictions = live.ledger.records("predictions")
    predictions[0]["issued_at"] = (clock[0] - timedelta(seconds=1)).isoformat()
    path = live.ledger.root / "predictions.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in predictions))
    report = live.write_report(None)
    assert report["cycle_status"]["sentiment_status"] == "unknown"
    assert "早于周期登记完成" in report["cycle_status"]["error"]
    with pytest.raises(ValueError, match="早于周期登记完成"):
        live.cycle()


def test_refresh_does_not_reconstruct_advice_without_proof(rig, monkeypatch):
    live, clock, state = rig
    original = live._record_strategy_intents

    def interrupted(*args, **kwargs):
        raise SystemExit("synthetic before advice")

    monkeypatch.setattr(live, "_record_strategy_intents", interrupted)
    with pytest.raises(SystemExit):
        live.cycle()
    monkeypatch.setattr(live, "_record_strategy_intents", original)
    assert len(live.ledger.records("predictions")) == 2
    (live.ledger.root / f"{registry._PROOFS}.jsonl").unlink()
    clock[0] = clock[0].replace(hour=20, minute=46)
    state["last"] = date(2025, 3, 3)
    report = live.refresh()
    assert report["status"] == "data_error"
    assert "准备周期登记未知" in report["error"]
    assert not live.paper.report("frequency", [])["advices"]
    assert not live.paper.report("frequency", [])["orders"]
    with pytest.raises(ValueError, match="证明尚未完成"):
        live._recover_preparing_intents()


def test_missing_proof_still_allows_existing_order_settlement(rig, monkeypatch):
    live, clock, state = rig
    original = live._orders

    def interrupted(account, *args, **kwargs):
        result = original(account, *args, **kwargs)
        if account == "frequency":
            raise SystemExit("synthetic after existing orders")
        return result

    monkeypatch.setattr(live, "_orders", interrupted)
    with pytest.raises(SystemExit):
        live.cycle()
    monkeypatch.setattr(live, "_orders", original)
    orders = live.paper.report("frequency", [])["orders"]
    assert len(orders) == 2 and all(o["status"] == "pending" for o in orders)
    (live.ledger.root / f"{registry._PROOFS}.jsonl").unlink()
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    report = live.refresh()
    current = next(a for a in report["accounts"] if a["account_id"] == "frequency")
    assert report["status"] == "data_error" and "准备周期登记未知" in report["error"]
    assert {o["order_id"] for o in current["orders"]} == {o["order_id"] for o in orders}
    assert all(o["status"] == "executed" for o in current["orders"])
    assert not next(a for a in report["accounts"] if a["account_id"] == "buy_hold")["orders"]


def test_missing_proof_prevents_all_sentiment_apply_paths(rig):
    live, _, _ = rig
    live.cycle()
    (live.ledger.root / f"{registry._PROOFS}.jsonl").unlink()
    for code in (None, "000001"):
        with pytest.raises(ValueError, match="证明尚未完成"):
            live.apply_sentiment("synthetic-method", fund_code=code)
    assert not live.paper.report("sentiment", [])["orders"]
    assert not live.paper.report("sentiment", [])["advices"]


def test_corrupt_expired_v2_cycle_blocks_new_cycle_without_registry_writes(rig, monkeypatch):
    live, clock, state = rig
    original = live._record_strategy_intents
    monkeypatch.setattr(
        live, "_record_strategy_intents", lambda *a, **k: (_ for _ in ()).throw(SystemExit())
    )
    with pytest.raises(SystemExit):
        live.cycle()
    monkeypatch.setattr(live, "_record_strategy_intents", original)
    old = (live.root / "cycle-latest.json").read_bytes()
    (live.ledger.root / f"{registry._PROOFS}.jsonl").unlink()
    ledger_names = (
        registry._EVENTS,
        registry._RECEIPTS,
        registry._PROOFS,
        registry._V2_OBSERVATIONS,
        registry._V2_EXPIRIES,
        registry._V2_EXPIRY_ANCHORS,
    )

    def contents():
        return {
            name: path.read_bytes()
            if (path := live.ledger.root / f"{name}.jsonl").exists()
            else None
            for name in ledger_names
        }

    before = contents()
    predictions = live.ledger.records("predictions")
    accounts = {account: live.paper.report(account, []) for account in live.paper.accounts()}
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    with pytest.raises(ValueError, match="invalid cycle proof observation"):
        live.cycle()
    assert (live.root / "cycle-latest.json").read_bytes() == old
    assert contents() == before
    assert live.ledger.records("predictions") == predictions
    assert {
        account: live.paper.report(account, []) for account in live.paper.accounts()
    } == accounts
    report = json.loads((live.root / "report.json").read_bytes())
    assert report["status"] == "data_error"
    assert "invalid cycle proof observation" in report["error"]


def test_absent_marker_with_existing_registry_fails_closed(rig):
    live, _, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    del cycle["registry"]
    path.write_text(json.dumps(cycle))
    report = live.write_report(None)
    assert report["cycle_status"]["sentiment_status"] == "unknown"
    assert "缺少登记标记" in report["cycle_status"]["error"]
    with pytest.raises(ValueError, match="缺少登记标记"):
        live.cycle()


def test_legacy_ready_cycle_remains_unverified_without_backfill(rig, monkeypatch):
    live, _, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    del cycle["registry"]
    path.write_text(json.dumps(cycle))
    for name in (registry._EVENTS, registry._RECEIPTS, registry._PROOFS):
        (live.ledger.root / f"{name}.jsonl").unlink()
    before = live.ledger.records("predictions")
    monkeypatch.setattr(live, "_run_shadow", lambda *a, **k: pytest.fail("旧周期不得新增影子场景"))
    report = live.cycle()
    assert report["cycle_status"]["registry"]["status"] == "legacy_unverified"
    assert live.ledger.records("predictions") == before
    assert (
        registry.cycle_registration_status(live.ledger, cycle["target_nav_date"])["status"]
        == "absent"
    )


def test_refresh_uses_verified_relocated_legacy_snapshot(rig):
    live, _, _ = rig
    live.cycle()
    manifest = live.root / "cycle-latest.json"
    cycle = json.loads(manifest.read_bytes())
    snapshot = Path(cycle["snapshot"])
    cycle["snapshot"] = str(live.root / "former-location" / "market" / snapshot.name)
    del cycle["registry"], cycle["snapshot_sha256"]
    for name in (registry._EVENTS, registry._RECEIPTS, registry._PROOFS):
        (live.ledger.root / f"{name}.jsonl").unlink()
    manifest.write_text(json.dumps(cycle))
    original = manifest.read_bytes()
    with pytest.raises(FileNotFoundError):
        live._cycle_history(cycle)  # strict source contract never substitutes a migrated path
    with pytest.raises(FileNotFoundError):
        live._cycle_history_with_legacy_location({**cycle, "registry": {"cycle_id": "registered"}})
    assert live.refresh()["cycle_status"]["error"] is None
    assert manifest.read_bytes() == original
    snapshot.write_bytes(snapshot.read_bytes() + b"\n")
    assert live.write_report(None)["cycle_status"]["error"]


def test_legacy_preparing_cycle_keeps_predictions_without_new_advice(rig, monkeypatch):
    live, clock, state = rig
    original = live._record_strategy_intents
    monkeypatch.setattr(
        live, "_record_strategy_intents", lambda *a, **k: (_ for _ in ()).throw(SystemExit())
    )
    with pytest.raises(SystemExit):
        live.cycle()
    monkeypatch.setattr(live, "_record_strategy_intents", original)
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    del cycle["registry"]
    path.write_text(json.dumps(cycle))
    for name in (registry._EVENTS, registry._RECEIPTS, registry._PROOFS):
        (live.ledger.root / f"{name}.jsonl").unlink()
    clock[0] = clock[0].replace(hour=20, minute=46)
    state["last"] = date(2025, 3, 3)
    report = live.refresh()
    assert report["cycle_status"]["registry"]["status"] == "legacy_unverified"
    advices = live.paper.report("frequency", [])["advices"]
    assert advices == []
    assert len(live.ledger.records("predictions")) == 2
    assert (
        registry.cycle_registration_status(live.ledger, cycle["target_nav_date"])["status"]
        == "absent"
    )


def test_missing_marker_before_first_registry_event_cannot_issue(rig, monkeypatch):
    live, _, _ = rig
    original = registry.freeze_cycle

    def interrupted(*args, **kwargs):
        raise SystemExit("before registry event")

    monkeypatch.setattr(registry, "freeze_cycle", interrupted)
    with pytest.raises(SystemExit, match="before registry event"):
        live.cycle()
    monkeypatch.setattr(registry, "freeze_cycle", original)
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    del cycle["registry"]
    path.write_text(json.dumps(cycle))
    report = live.cycle()
    assert report["cycle_status"]["registry"]["status"] == "legacy_unverified"
    assert (
        registry.cycle_registration_status(live.ledger, cycle["target_nav_date"])["status"]
        == "absent"
    )
    assert not live.ledger.records("predictions")
    assert all(not live.paper.report(account, [])["advices"] for account in live.paper.accounts())
    assert all(not live.paper.report(account, [])["orders"] for account in live.paper.accounts())


def test_corrupt_marker_does_not_prevent_existing_orders_from_settling(rig, monkeypatch):
    live, clock, state = rig
    original = live._orders

    def interrupted(account, *args, **kwargs):
        result = original(account, *args, **kwargs)
        if account == "frequency":
            raise SystemExit("after frequency orders")
        return result

    monkeypatch.setattr(live, "_orders", interrupted)
    with pytest.raises(SystemExit):
        live.cycle()
    monkeypatch.setattr(live, "_orders", original)
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    cycle["registry"]["cycle_id"] = "a" * 64
    path.write_text(json.dumps(cycle))
    old_orders = live.paper.report("frequency", [])["orders"]
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    report = live.refresh()
    assert report["status"] == "data_error"
    assert "准备周期登记未知" in report["error"]
    current = next(a for a in report["accounts"] if a["account_id"] == "frequency")
    assert {x["order_id"] for x in current["orders"]} == {x["order_id"] for x in old_orders}
    assert all(order["status"] == "executed" for order in current["orders"])
    assert not next(a for a in report["accounts"] if a["account_id"] == "buy_hold")["orders"]


@pytest.mark.parametrize("damage", ["invalid_json", "missing_target", "wrong_shape"])
def test_damaged_preparing_file_does_not_block_existing_orders(rig, monkeypatch, damage):
    live, clock, state = rig
    original = live._orders

    def interrupted(account, *args, **kwargs):
        result = original(account, *args, **kwargs)
        if account == "frequency":
            raise SystemExit("after frequency orders")
        return result

    monkeypatch.setattr(live, "_orders", interrupted)
    with pytest.raises(SystemExit):
        live.cycle()
    monkeypatch.setattr(live, "_orders", original)
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    if damage == "invalid_json":
        path.write_text("{broken")
    elif damage == "missing_target":
        del cycle["target_nav_date"]
        path.write_text(json.dumps(cycle))
    else:
        path.write_text("[]")
    before = live.paper.report("frequency", [])["orders"]
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    report = live.refresh()
    assert report["status"] == "data_error" and "准备周期登记未知" in report["error"]
    current = next(a for a in report["accounts"] if a["account_id"] == "frequency")
    assert {o["order_id"] for o in current["orders"]} == {o["order_id"] for o in before}
    assert all(o["status"] == "executed" for o in current["orders"])
    assert not next(a for a in report["accounts"] if a["account_id"] == "buy_hold")["orders"]


@pytest.mark.parametrize("damage", ["marker", "snapshot_hash", "missing_proof", "empty_object"])
def test_damaged_ready_cycle_reports_error_and_settles_existing_orders(rig, damage):
    live, clock, state = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    assert cycle["baseline_status"] == "ready"
    if damage == "marker":
        cycle["registry"]["cycle_id"] = "a" * 64
    elif damage == "snapshot_hash":
        cycle["snapshot_sha256"] = "a" * 64
    elif damage == "missing_proof":
        (live.ledger.root / f"{registry._PROOFS}.jsonl").unlink()
    else:
        cycle = {}
    path.write_text(json.dumps(cycle))
    before = {a: live.paper.report(a, []) for a in live.paper.accounts()}
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    report = live.refresh()
    assert report["status"] == "data_error" and "准备周期登记未知" in report["error"]
    for account in ("frequency", "buy_hold"):
        current = next(a for a in report["accounts"] if a["account_id"] == account)
        assert {o["order_id"] for o in current["orders"]} == {
            o["order_id"] for o in before[account]["orders"]
        }
        assert all(o["status"] == "executed" for o in current["orders"])
        assert len(current["advices"]) == len(before[account]["advices"])
    assert not next(a for a in report["accounts"] if a["account_id"] == "sentiment")["orders"]


@pytest.mark.parametrize("damage", ["marker", "missing_marker", "missing_proof"])
def test_new_cycle_preserves_damaged_previous_ready_registration(rig, monkeypatch, damage):
    live, clock, state = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    assert cycle["baseline_status"] == "ready"
    if damage == "marker":
        cycle["registry"]["cycle_id"] = "a" * 64
    elif damage == "missing_marker":
        del cycle["registry"]
    else:
        (live.ledger.root / f"{registry._PROOFS}.jsonl").unlink()
    path.write_text(json.dumps(cycle))
    damaged_bytes = path.read_bytes()
    predictions = live.ledger.records("predictions")
    accounts = {a: live.paper.report(a, []) for a in live.paper.accounts()}
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    monkeypatch.setattr(live, "fetcher", lambda code: pytest.fail("损坏周期不可启动新采集"))

    with pytest.raises(ValueError, match="周期登记|已有周期登记"):
        live.cycle()

    assert path.read_bytes() == damaged_bytes
    assert live.ledger.records("predictions") == predictions
    for account, before in accounts.items():
        after = live.paper.report(account, [])
        assert after["orders"] == before["orders"]
        assert after["advices"] == before["advices"]
    report = json.loads((live.root / "report.json").read_bytes())
    assert report["status"] == "data_error"
    assert "周期登记" in report["error"]


def test_legacy_apply_only_reuses_completed_application_read_only(rig):
    live, clock, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic",
            content="synthetic",
            query="fixture",
            observed_at=clock[0],
            related_funds=list(live.funds),
        )
    )
    method = live.ledger.add_method(
        name="legacy fixture", hypothesis="fixture", files={"source": "fixture"}
    )
    for row in live.ledger.records("predictions"):
        baseline = Forecast.model_validate(row)
        request = baseline.model_dump(include=set(ForecastInput.model_fields))
        request.update(
            method_id=method.method_id,
            p_up=0.8,
            evidence_ids=[evidence.evidence_id],
            information_cutoff=clock[0],
            rationale="synthetic",
        )
        add_proven_forecast(live, clock, cycle, request)
    live.apply_sentiment(method.method_id)
    before = live.paper.report("sentiment", [])
    del cycle["registry"]
    path.write_text(json.dumps(cycle))
    for name in (registry._EVENTS, registry._RECEIPTS, registry._PROOFS):
        (live.ledger.root / f"{name}.jsonl").unlink()
    assert (
        live.apply_sentiment(method.method_id)["cycle_status"]["registry"]["status"]
        == "legacy_unverified"
    )
    assert (
        live.apply_sentiment(method.method_id, fund_code="000001")["cycle_status"]["registry"][
            "status"
        ]
        == "legacy_unverified"
    )
    assert live.paper.report("sentiment", []) == before


def test_legacy_apply_without_existing_result_creates_nothing(rig):
    live, _, _ = rig
    live.cycle()
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    del cycle["registry"]
    path.write_text(json.dumps(cycle))
    for name in (registry._EVENTS, registry._RECEIPTS, registry._PROOFS):
        (live.ledger.root / f"{name}.jsonl").unlink()
    for code in (None, "000001"):
        with pytest.raises(ValueError, match="旧周期未认证"):
            live.apply_sentiment("new-method", fund_code=code)
    assert not live.paper.report("sentiment", [])["advices"]
    assert not live.paper.report("sentiment", [])["orders"]


def test_legacy_partial_apply_reads_only_preexisting_fund(tmp_path):
    import test_workflow_cycle_integration

    live, cycles = test_workflow_cycle_integration.sentiment_cycles.__wrapped__(tmp_path)
    path = live.root / "cycle-latest.json"
    cycle = json.loads(path.read_bytes())
    del cycle["registry"]
    path.write_text(json.dumps(cycle))
    for name in (registry._EVENTS, registry._RECEIPTS, registry._PROOFS):
        (live.ledger.root / f"{name}.jsonl").unlink()
    method_id = cycles["sell"][1].method_id
    before = live.paper.report("sentiment", [])
    result = live.apply_sentiment(method_id, fund_code="000001")
    assert result["cycle_status"]["registry"]["status"] == "legacy_unverified"
    for code in (None, "000002"):
        with pytest.raises(ValueError, match="旧周期未认证"):
            live.apply_sentiment(method_id, fund_code=code)
    assert live.paper.report("sentiment", []) == before
