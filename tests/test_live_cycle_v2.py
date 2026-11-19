"""离线验证 LiveSession 新周期绑定 v2 账户快照与冻结清单恢复。"""

import json
from datetime import timedelta
from hashlib import sha256

import pytest
from test_live import rig as rig

from fund_research import forward_cycle_registry as registry
from fund_research.forward import register_forward_method
from fund_research.paired_portfolio_protocol import _digest


def test_new_cycle_freezes_full_v2_context_before_predictions(rig, monkeypatch):
    live, _, _ = rig
    original = registry.freeze_cycle
    captures = []

    def inspect(ledger, paper, context):
        saved = json.loads((live.root / "cycle-latest.json").read_bytes())
        marker = saved["registry"]
        assert saved["baseline_status"] == "preparing"
        assert marker["schema"] == "forward_cycle_registry_v2"
        assert marker["context"] == context
        assert marker["cycle_id"] == _digest(context)
        assert not ledger.records("predictions")
        assert all(not paper.report(account, [])["orders"] for account in paper.accounts())
        captures.append(marker)
        return original(ledger, paper, context)

    monkeypatch.setattr(registry, "freeze_cycle", inspect)
    report = live.cycle()
    assert len(captures) == 1
    proof = registry.read_cycle(live.ledger, captures[0]["cycle_id"])
    assert proof["context"] == captures[0]["context"]
    assert proof["account_snapshot"]["accounts"]
    assert proof["initial_account_creation_authentication"] == "unknown"
    assert report["cycle_status"]["registry"]["independent_time_authentication"] == "unknown"
    assert report["cycle_status"]["registry"]["timing"] == "same_instant_unverified"


def test_saved_preparing_is_reused_after_crash(rig, monkeypatch):
    live, _, _ = rig
    original = live._write_cycle

    def crash(path, value):
        original(path, value)
        if value["baseline_status"] == "preparing":
            raise SystemExit("saved preparing")

    monkeypatch.setattr(live, "_write_cycle", crash)
    with pytest.raises(SystemExit, match="saved preparing"):
        live.cycle()
    path = live.root / "cycle-latest.json"
    initial = path.read_bytes()
    saved = json.loads(initial)
    assert saved["registry"]["schema"] == "forward_cycle_registry_v2"
    assert not live.ledger.records("predictions")
    monkeypatch.setattr(live, "_write_cycle", original)
    monkeypatch.setattr(live, "fetcher", lambda code: pytest.fail("unexpected refetch"))
    prepared = registry.prepare_cycle_v2
    monkeypatch.setattr(
        registry, "prepare_cycle_v2", lambda *a, **k: pytest.fail("unexpected reprepare")
    )
    report = live.cycle()
    assert report["cycle_status"]["registry"]["status"] == "complete"
    assert json.loads(path.read_bytes()) == {**saved, "baseline_status": "ready"}
    assert (
        registry.read_cycle(live.ledger, saved["registry"]["cycle_id"])["context"]
        == saved["registry"]["context"]
    )
    assert len(live.ledger._read(registry._EVENTS)) == 1
    monkeypatch.setattr(registry, "prepare_cycle_v2", prepared)


@pytest.mark.parametrize(
    "stage", [registry._EVENTS, registry._RECEIPTS, registry._PROOFS, registry._V2_OBSERVATIONS]
)
def test_interruption_before_log_write_resumes_or_stays_unknown(rig, monkeypatch, stage):
    live, _, _ = rig
    append = live.ledger._append

    def crash(name, value):
        if name == stage:
            raise SystemExit("interrupted")
        return append(name, value)

    monkeypatch.setattr(live.ledger, "_append", crash)
    with pytest.raises(SystemExit, match="interrupted"):
        live.cycle()
    path = live.root / "cycle-latest.json"
    before = path.read_bytes()
    saved = json.loads(before)
    assert not live.ledger.records("predictions")
    monkeypatch.setattr(live.ledger, "_append", append)
    if stage == registry._V2_OBSERVATIONS:
        with pytest.raises(ValueError, match="observation unavailable"):
            live.cycle()
        assert path.read_bytes() == before
        assert not live.ledger.records("predictions")
    else:
        live.cycle()
        assert json.loads(path.read_bytes())["registry"] == saved["registry"]
        assert len(live.ledger._read(registry._EVENTS)) == 1


def test_late_proof_never_issues_prediction_or_order(rig, monkeypatch):
    live, clock, _ = rig
    append = live.ledger._append

    def crosses(name, value):
        result = append(name, value)
        if name == registry._PROOFS:
            clock[0] = clock[0].replace(hour=20, minute=46)
        return result

    monkeypatch.setattr(live.ledger, "_append", crosses)
    with pytest.raises(ValueError, match="deadline"):
        live.cycle()
    assert not live.ledger.records("predictions")
    assert all(not live.paper.report(account, [])["orders"] for account in live.paper.accounts())
    monkeypatch.setattr(live.ledger, "_append", append)
    clock[0] -= timedelta(minutes=2)
    with pytest.raises(ValueError, match="deadline expired"):
        live.cycle()
    assert not live.ledger.records("predictions")


def test_old_v1_preparing_cycle_keeps_its_original_identity(rig):
    live, clock, _ = rig
    live.initialize()
    base, target = clock[0].date(), clock[0].date() + timedelta(days=1)
    path, history = live._fetch()
    method = register_forward_method(live.ledger, fund_codes=list(live.funds), lookback_dates=3)
    deadline = live._deadline(bootstrap=False)
    cycle = dict(
        generated_at=clock[0].isoformat(),
        base_nav_date=str(base),
        target_nav_date=str(target),
        snapshot=str(path.absolute()),
        snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
        frequency_method_id=method.method_id,
        fund_rules={code: fund.rules.model_dump(mode="json") for code, fund in live.funds.items()},
        strategy_thresholds={
            "buy_threshold": live.settings.buy_threshold,
            "sell_threshold": live.settings.sell_threshold,
        },
        deadline=deadline.isoformat(),
        bootstrap=False,
        information_cutoff=clock[0].isoformat(),
        baseline_status="preparing",
        sentiment_status="awaiting_codex_forecasts",
        shadow_config={"enabled": False},
    )
    context = live._cycle_registry_context(cycle)
    cycle["registry"] = {"schema": "forward_cycle_registry_v1", "cycle_id": _digest(context)}
    original_context = json.dumps(
        context, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    proof = registry.freeze_cycle(live.ledger, live.paper, context)
    live._write_cycle(live.root / "cycle-latest.json", cycle)
    report = live.cycle()
    assert report["cycle_status"]["registry"]["timing"] == "legacy_unverified"
    assert registry.read_cycle(live.ledger, proof["cycle_id"])["context"] == context
    assert (
        live.ledger.root / registry._ARTIFACTS / f"{proof['cycle_id']}.bin"
    ).read_bytes() == original_context
    assert not ledger_has_v2_observation(live)


def ledger_has_v2_observation(live):
    return bool(live.ledger._read(registry._V2_OBSERVATIONS))


@pytest.mark.parametrize("damage", ["identity", "context", "account"])
def test_preparing_damage_never_creates_new_actions(rig, monkeypatch, damage):
    live, _, _ = rig
    original = live._write_cycle

    def stop(path, value):
        original(path, value)
        if value["baseline_status"] == "preparing":
            raise SystemExit("saved")

    monkeypatch.setattr(live, "_write_cycle", stop)
    with pytest.raises(SystemExit):
        live.cycle()
    monkeypatch.setattr(live, "_write_cycle", original)
    path = live.root / "cycle-latest.json"
    saved = json.loads(path.read_bytes())
    if damage == "identity":
        saved["registry"]["cycle_id"] = "0" * 64
        original(path, saved)
    elif damage == "context":
        saved["registry"]["context"]["thresholds"]["buy_threshold"] = 0.8
        original(path, saved)
    else:
        with live.paper._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            state = live.paper._load(db, "sentiment")
            state["initial_cash"] = "1"
            live.paper._save(db, state)
            db.commit()
    with pytest.raises(ValueError):
        live.cycle()
    assert not live.ledger.records("predictions")
    assert all(not live.paper.report(account, [])["orders"] for account in live.paper.accounts())


def test_failed_directory_sync_of_saved_preparing_does_not_register(rig, monkeypatch):
    live, _, _ = rig
    original = live._write_cycle

    def stop(path, value):
        original(path, value)
        if value["baseline_status"] == "preparing":
            raise SystemExit("saved")

    monkeypatch.setattr(live, "_write_cycle", stop)
    with pytest.raises(SystemExit):
        live.cycle()
    monkeypatch.setattr(live, "_write_cycle", original)
    before = (live.root / "cycle-latest.json").read_bytes()
    from fund_research import paired_portfolio_protocol as directories

    monkeypatch.setattr(
        directories,
        "_sync_ledger_directory",
        lambda _: (_ for _ in ()).throw(OSError("sync failed")),
    )
    with pytest.raises(OSError, match="sync failed"):
        live.cycle()
    assert (live.root / "cycle-latest.json").read_bytes() == before
    assert not live.ledger._read(registry._EVENTS)
    assert not live.ledger.records("predictions")


def test_old_unproven_v1_cycle_can_archive_without_fabricating_advice(rig):
    live, clock, state = rig
    live.initialize()
    path, _ = live._fetch()
    method = register_forward_method(live.ledger, fund_codes=list(live.funds), lookback_dates=3)
    deadline = live._deadline(bootstrap=False)
    cycle = dict(
        generated_at=clock[0].isoformat(),
        base_nav_date="2025-03-03",
        target_nav_date="2025-03-04",
        snapshot=str(path.absolute()),
        snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
        frequency_method_id=method.method_id,
        fund_rules={code: fund.rules.model_dump(mode="json") for code, fund in live.funds.items()},
        strategy_thresholds={
            "buy_threshold": live.settings.buy_threshold,
            "sell_threshold": live.settings.sell_threshold,
        },
        deadline=deadline.isoformat(),
        bootstrap=False,
        information_cutoff=clock[0].isoformat(),
        baseline_status="preparing",
        sentiment_status="awaiting_codex_forecasts",
        shadow_config={"enabled": False},
    )
    context = live._cycle_registry_context(cycle)
    cycle["registry"] = {"schema": "forward_cycle_registry_v1", "cycle_id": _digest(context)}
    registry.freeze_cycle(live.ledger, live.paper, context)
    live._write_cycle(live.root / "cycle-latest.json", cycle)
    old = (live.root / "cycle-latest.json").read_bytes()
    (live.ledger.root / f"{registry._PROOFS}.jsonl").unlink()
    clock[0] += timedelta(days=1)
    state["last"] = clock[0].date()
    report = live.cycle()
    current = json.loads((live.root / "cycle-latest.json").read_bytes())
    assert (live.root / current["previous_incomplete"]["path"]).read_bytes() == old
    assert current["previous_incomplete"]["registry"]["status"] == "unknown"
    assert report["cycle_status"]["registry"]["status"] == "complete"
    assert all(
        item["intent"]["execution_date"] == "2025-03-05"
        for item in live.paper.report("frequency", [])["advices"]
    )


def test_orphan_proof_observation_blocks_direct_v2_prepare_and_freeze(rig):
    live, _, _ = rig
    live.cycle()
    saved = json.loads((live.root / "cycle-latest.json").read_bytes())
    context = saved["registry"]["context"]
    base = {key: value for key, value in context.items() if key != "account_snapshot_sha256"}
    base["schema_version"] = 1
    (live.ledger.root / f"{registry._PROOFS}.jsonl").unlink()
    names = (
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
            for name in names
        }

    before = contents()
    with pytest.raises(ValueError, match="invalid cycle proof observation"):
        registry.validate_v2_registry(live.ledger)
    with pytest.raises(ValueError, match="invalid cycle proof observation"):
        registry.prepare_cycle_v2(live.ledger, live.paper, base)
    with pytest.raises(ValueError, match="invalid cycle proof observation"):
        registry.freeze_cycle(live.ledger, live.paper, context)
    assert contents() == before
