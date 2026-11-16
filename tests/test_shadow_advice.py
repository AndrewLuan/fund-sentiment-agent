"""使用临时影子数据库和合成快照验证适配、截止与恢复。"""

import hashlib
import sqlite3
from datetime import datetime, timezone

import pytest
from test_live import rig as rig

from fund_research.shadow import ShadowStore
from fund_research.shadow_advice import prepare


def test_preparation_and_recovery(tmp_path, monkeypatch):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = ShadowStore(tmp_path / "shadow.db", lambda: now[0])
    file = tmp_path / "cycle.json"
    file.write_text('{"synthetic":true}')
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    intent = dict(
        request_id="r",
        fund_code="f",
        prediction_id="prediction",
        execution_date="2026-11-04",
        deadline="2026-11-03T13:00:00+00:00",
        probability=0.6,
        action="buy",
    )
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    args = dict(
        intent=intent,
        strategy_account="strategy",
        method_id="method",
        snapshot_path=file,
        snapshot_sha256=digest,
        rules=rules,
        buy_amount="100",
    )
    result = prepare(store, **args)
    assert result["status"] == "dependency_verification_pending"
    assert store.paper.find_order_by_request(result["scenario_id"], result["scenario_id"]) is None
    with sqlite3.connect(store.path) as db:
        assert [x[0] for x in db.execute("SELECT status FROM shadow_advice_events")] == [
            "prepared",
            "dependency_verification_pending",
        ]
    file.unlink()
    missing = prepare(store, **args)
    assert missing["status"] == "dependency_verification_pending"
    assert "snapshot unavailable" in missing["detail"]
    file.write_text("changed")
    mismatch = prepare(store, **args)
    assert mismatch["status"] == "dependency_verification_pending"
    assert "sha256 mismatch" in mismatch["detail"]
    file.write_text('{"synthetic":true}')
    assert prepare(store, **args)["status"] == "dependency_verification_pending"
    now[0] = datetime(2026, 11, 3, 14, tzinfo=timezone.utc)
    assert prepare(store, **args)["status"] == "expired"


def test_hold_missing_and_closed(tmp_path):
    now = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
    store = ShadowStore(tmp_path / "shadow.db", lambda: now)
    path = tmp_path / "cycle.json"
    path.write_text("x")
    intent = dict(
        request_id="r",
        fund_code="f",
        prediction_id="p",
        execution_date="2026-11-04",
        deadline="2026-11-03T13:00:00+00:00",
        probability=0.6,
        action="hold",
    )
    rules = dict(
        calendar="XSHG",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(fee_rate="0")],
        confirmation_sessions=1,
        redemption_payment_sessions=1,
    )
    args = dict(
        intent=intent,
        strategy_account="strategy",
        method_id="m",
        snapshot_path=path,
        snapshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rules=rules,
        buy_amount="100",
    )
    assert prepare(store, **args)["status"] == "skipped_hold"
    assert (
        prepare(store, **dict(args, intent=dict(intent, action="sell", request_id="s")))["status"]
        == "missing_sell_assumption"
    )
    assert (
        prepare(
            store,
            **dict(
                args,
                intent=dict(intent, action="buy", request_id="c"),
                rules=dict(rules, subscription_allowed=False),
            ),
        )["status"]
        == "fund_closed"
    )


def test_verified_cycle_submits_and_recovers(tmp_path, rig, monkeypatch):
    import json
    from pathlib import Path

    live, clock, _ = rig
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = live.paper._load(db, "frequency")
        state["advices"][0]["status"] = "blocked"
        state["advices"][0]["result"] = {"reason": "synthetic_block"}
        advice = state["advices"][0]["intent"]
        live.paper._save(db, state)
        db.commit()
    fund = advice["fund_code"]
    shadow = ShadowStore(tmp_path / "isolated-shadow.db", lambda: clock[0])
    args = dict(
        intent=advice,
        strategy_account="frequency",
        method_id=cycle["frequency_method_id"],
        snapshot_path=cycle["snapshot"],
        snapshot_sha256=cycle["snapshot_sha256"],
        rules=live.funds[fund].rules,
        buy_amount="100",
        live_session=live,
    )
    original_records = live.ledger.records

    def records_with_unrelated(name):
        rows = original_records(name)
        return rows + [{"evidence_id": "unrelated-synthetic"}] if name == "evidence" else rows

    monkeypatch.setattr(live.ledger, "records", records_with_unrelated)
    original = shadow.create_buy

    def fail_after(*a, **kw):
        original(*a, **kw)
        raise RuntimeError("after order")

    def fail_before(*a, **kw):
        raise RuntimeError("before order")

    monkeypatch.setattr(shadow, "create_buy", fail_before)
    with pytest.raises(RuntimeError, match="before order"):
        prepare(shadow, **args)
    monkeypatch.setattr(shadow, "create_buy", fail_after)
    assert prepare(shadow, **args)["status"] == "submitted"
    monkeypatch.setattr(shadow, "create_buy", original)
    with sqlite3.connect(shadow.path) as db:
        proof = json.loads(db.execute("SELECT proof FROM shadow_advice_verified").fetchone()[0])
    assert all(e["evidence_id"] != "unrelated-synthetic" for e in proof["evidence"])
    (live.root / "cycle-latest.json").write_text('{"new_cycle": true}')
    clock[0] = clock[0].replace(hour=21)
    snapshot = Path(cycle["snapshot"])
    snapshot.write_bytes(b"corrupted")
    result = prepare(shadow, **args)
    assert result["status"] == "submitted"
    snapshot.unlink()
    assert prepare(shadow, **args) == result
    with sqlite3.connect(shadow.path) as db:
        scenario = json.loads(
            db.execute(
                "SELECT payload FROM scenarios WHERE id=?", (result["scenario_id"],)
            ).fetchone()[0]
        )
        scenario["amount"] = "999"
        db.execute(
            "UPDATE scenarios SET payload=? WHERE id=?",
            (json.dumps(scenario), result["scenario_id"]),
        )
    with pytest.raises(ValueError, match="amount mismatch"):
        prepare(shadow, **args)


def test_cycle_lock_prevents_concurrent_verification(tmp_path, rig):
    import threading

    from filelock import Timeout

    live, clock, _ = rig
    live.cycle()
    import json

    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    with live.paper._connect() as db:
        advice = live.paper._load(db, "frequency")["advices"][0]["intent"]
    shadow = ShadowStore(tmp_path / "lock-shadow.db", lambda: clock[0])
    args = dict(
        intent=advice,
        strategy_account="frequency",
        method_id=cycle["frequency_method_id"],
        snapshot_path=cycle["snapshot"],
        snapshot_sha256=cycle["snapshot_sha256"],
        rules=live.funds[advice["fund_code"]].rules,
        buy_amount="100",
        live_session=live,
    )
    entered, release = threading.Event(), threading.Event()

    def lock_holder():
        with live.lock:
            entered.set()
            assert release.wait(5)

    worker = threading.Thread(target=lock_holder)
    worker.start()
    try:
        assert entered.wait(5)
        with pytest.raises(Timeout):
            prepare(shadow, **args)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    ledger_entered, ledger_release, task_started = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def ledger_holder():
        with live.ledger.lock:
            ledger_entered.set()
            assert ledger_release.wait(5)

    def attempt():
        task_started.set()
        assert prepare(shadow, **args)["status"] == "submitted"

    ledger_thread = threading.Thread(target=ledger_holder)
    ledger_thread.start()
    assert ledger_entered.wait(5)
    task = threading.Thread(target=attempt)
    task.start()
    assert task_started.wait(5)
    ledger_release.set()
    ledger_thread.join(5)
    task.join(5)
    assert not ledger_thread.is_alive() and not task.is_alive()
    with live.lock:
        assert prepare(shadow, **args)["status"] == "submitted"


def test_sell_recovery_checks_distribution_and_nav_fund(tmp_path, rig):
    import json

    live, clock, _ = rig
    original_fetcher = live.fetcher

    def falling(code):
        frame = original_fetcher(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        return frame

    live.fetcher = falling
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    with live.paper._connect() as db:
        advice = live.paper._load(db, "frequency")["advices"][0]["intent"]
    assert advice["action"] == "sell"
    shadow = ShadowStore(tmp_path / "sell-shadow.db", lambda: clock[0])
    fund = advice["fund_code"]
    assumption = dict(
        units="10",
        cost="11",
        confirm_date="2025-02-01",
        available_date="2025-02-03",
        nav_observation=dict(
            fund_code=fund, nav_date="2025-02-28", nav="1", observed_at="2025-02-28T12:00:00+00:00"
        ),
        nav_source="fixture",
        distribution_mode="cash",
    )
    args = dict(
        intent=advice,
        strategy_account="frequency",
        method_id=cycle["frequency_method_id"],
        snapshot_path=cycle["snapshot"],
        snapshot_sha256=cycle["snapshot_sha256"],
        rules=live.funds[fund].rules,
        sell_assumption=assumption,
        live_session=live,
    )
    result = prepare(shadow, **args)
    assert result["status"] == "submitted"
    with sqlite3.connect(shadow.path) as db:
        payload = json.loads(
            db.execute(
                "SELECT payload FROM scenarios WHERE id=?", (result["scenario_id"],)
            ).fetchone()[0]
        )
        payload["distribution_mode"] = None
        db.execute(
            "UPDATE scenarios SET payload=? WHERE id=?",
            (json.dumps(payload), result["scenario_id"]),
        )
    with pytest.raises(ValueError, match="distribution mode"):
        prepare(shadow, **args)
    with sqlite3.connect(shadow.path) as db:
        payload["distribution_mode"] = "cash"
        payload["initial"]["fund_code"] = "wrong"
        db.execute(
            "UPDATE scenarios SET payload=? WHERE id=?",
            (json.dumps(payload), result["scenario_id"]),
        )
    with pytest.raises(ValueError, match="holding NAV"):
        prepare(shadow, **args)
    with sqlite3.connect(shadow.path) as db:
        payload["initial"]["fund_code"] = fund
        payload["initial"]["initial_holding_id"] = "wrong"
        db.execute(
            "UPDATE scenarios SET payload=? WHERE id=?",
            (json.dumps(payload), result["scenario_id"]),
        )
    with pytest.raises(ValueError, match="initial identity"):
        prepare(shadow, **args)
    with sqlite3.connect(shadow.path) as db:
        payload["initial"]["initial_holding_id"] = result["scenario_id"]
        payload["action"] = "buy"
        db.execute(
            "UPDATE scenarios SET payload=? WHERE id=?",
            (json.dumps(payload), result["scenario_id"]),
        )
    with pytest.raises(ValueError, match="initial identity"):
        prepare(shadow, **args)


def test_sentiment_method_closure():
    from fund_research.shadow_advice import _snapshot_method_closure

    snapshot = {
        "result": {
            "manifest": {"annotation_method_id": "annotation", "feature_method_id": "feature"}
        }
    }
    methods = {
        "prediction": object(),
        "annotation": object(),
        "feature": object(),
        "unrelated": object(),
    }
    assert _snapshot_method_closure({"prediction"}, [snapshot], methods) == {
        "prediction",
        "annotation",
        "feature",
    }
    del methods["feature"]
    with pytest.raises(ValueError, match="feature_method_id"):
        _snapshot_method_closure({"prediction"}, [snapshot], methods)


def test_real_sentiment_ledger_dependencies_and_corruption(tmp_path, rig, monkeypatch):
    import json
    from pathlib import Path

    import fund_research.sentiment as sentiment_module
    from fund_research.context_adjustment import adjusted_probability, read_policy
    from fund_research.models import EvidenceInput, Forecast, ForecastInput
    from fund_research.sentiment import AnnotationInput, SnapshotInput

    live, clock, _ = rig
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    baselines = [Forecast.model_validate(p) for p in live.ledger.records("predictions")]
    baseline = baselines[0]
    annotation_method = live.ledger.add_method(
        name="synthetic annotation", hypothesis="synthetic", files={"rubric.md": "synthetic"}
    )
    feature_method = live.ledger.add_method(
        name="synthetic feature",
        hypothesis="synthetic",
        files={"sentiment.py": Path(sentiment_module.__file__).read_text()},
    )
    method = live.ledger.add_method(
        name="synthetic bounded prediction",
        hypothesis="synthetic",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic",
            content="synthetic sentiment",
            query="fixture",
            observed_at=clock[0],
            related_funds=[baseline.fund_code],
        )
    )
    annotation = live.ledger.add_annotation(
        AnnotationInput(
            evidence_id=evidence.evidence_id,
            fund_code=baseline.fund_code,
            method_id=annotation_method.method_id,
            polarity=-1,
            panic_level=0.9,
            relevance=0.6,
            rationale="synthetic",
        )
    )
    snapshot = live.ledger.build_sentiment(
        SnapshotInput(
            annotation_ids=[annotation.annotation_id],
            fund_code=baseline.fund_code,
            base_nav_date=baseline.base_nav_date,
            cutoff_at=clock[0],
            annotation_method_id=annotation_method.method_id,
            feature_method_id=feature_method.method_id,
        )
    )
    request = baseline.model_dump(include=set(ForecastInput.model_fields))
    request.update(
        method_id=method.method_id,
        evidence_ids=[evidence.evidence_id],
        sentiment_snapshot_ids=[snapshot["snapshot_id"]],
        information_cutoff=clock[0],
        p_up=adjusted_probability(baseline.p_up, -0.1, read_policy(method)),
        rationale="synthetic",
        context_adjustment={
            "baseline_prediction_id": baseline.prediction_id,
            "delta": -0.1,
            "support": "directional",
        },
    )
    prediction = live.ledger.add_forecast(
        ForecastInput.model_validate(request), snapshot=Path(cycle["snapshot"])
    )
    advice = dict(
        request_id="sentiment:test",
        fund_code=prediction.fund_code,
        prediction_id=prediction.prediction_id,
        execution_date=str(prediction.target_nav_date),
        deadline=prediction.deadline.isoformat(),
        probability=prediction.p_up,
        action="buy",
    )
    live.paper.record_advice_batch("sentiment", [advice])
    shadow = ShadowStore(tmp_path / "sentiment-shadow.db", lambda: clock[0])
    args = dict(
        intent=advice,
        strategy_account="sentiment",
        method_id=method.method_id,
        snapshot_path=cycle["snapshot"],
        snapshot_sha256=cycle["snapshot_sha256"],
        rules=live.funds[baseline.fund_code].rules,
        buy_amount="100",
        live_session=live,
    )
    import fund_research.shadow_advice as adapter

    called = {"ledger": 0, "adjustment": 0}
    original_validate = live.ledger.validate_forecast_dependencies
    original_adjustment = adapter.validate_adjustment

    def track_ledger(predictions):
        called["ledger"] += 1
        return original_validate(predictions)

    def track_adjustment(*pos, **kw):
        called["adjustment"] += 1
        return original_adjustment(*pos, **kw)

    monkeypatch.setattr(live.ledger, "validate_forecast_dependencies", track_ledger)
    monkeypatch.setattr(adapter, "validate_adjustment", track_adjustment)
    result = prepare(shadow, **args)
    assert result["status"] == "submitted"
    assert called["ledger"] >= 1 and called["adjustment"] == 1
    with sqlite3.connect(shadow.path) as db:
        proof = json.loads(
            db.execute(
                "SELECT proof FROM shadow_advice_verified WHERE id=?", (result["scenario_id"],)
            ).fetchone()[0]
        )
    assert set(proof["methods"]) >= {
        method.method_id,
        annotation_method.method_id,
        feature_method.method_id,
    }
    assert [x["snapshot_id"] for x in proof["sentiment_snapshots"]] == [snapshot["snapshot_id"]]
    assert [x["annotation_id"] for x in proof["annotations"]] == [annotation.annotation_id]
    assert [x["evidence_id"] for x in proof["evidence"]] == [evidence.evidence_id]
    original_records = live.ledger.records

    def records_with_fault(name, mode):
        assert live.lock.is_locked and live.ledger.lock.is_locked
        rows = original_records(name)
        if name == "evidence":
            if mode == "missing":
                return []
            if mode == "duplicate":
                return rows + rows
            if mode == "failure":
                raise OSError("injected proof read failure")
        if name == "annotations" and mode == "missing_annotation":
            return []
        return rows

    for mode in ("missing", "duplicate", "failure", "missing_annotation"):
        monkeypatch.setattr(
            live.ledger, "records", lambda name, m=mode: records_with_fault(name, m)
        )
        outcome = prepare(shadow, **dict(args, scenario_version=mode))
        assert outcome["status"] == "dependency_verification_pending"
        assert outcome["detail"]
        assert (
            shadow.paper.find_order_by_request(outcome["scenario_id"], outcome["scenario_id"])
            is None
        )
    monkeypatch.setattr(live.ledger, "records", original_records)
    path = live.ledger.root / "sentiment_snapshots.jsonl"
    corrupted = json.loads(path.read_text())
    corrupted["result"]["csv"] = "corrupted"
    path.write_text(json.dumps(corrupted, ensure_ascii=False) + "\n")
    retry = prepare(shadow, **dict(args, scenario_version="damaged"))
    assert retry["status"] == "dependency_verification_pending"
    assert shadow.paper.find_order_by_request(retry["scenario_id"], retry["scenario_id"]) is None


def test_concurrent_pending_cannot_overwrite_expired(tmp_path, monkeypatch):
    import threading
    from pathlib import Path

    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    store = ShadowStore(tmp_path / "shadow.db", lambda: now[0])
    path = tmp_path / "cycle.json"
    path.write_text("x")
    args = dict(
        intent=dict(
            request_id="r",
            fund_code="f",
            prediction_id="p",
            execution_date="2026-11-04",
            deadline="2026-11-03T13:00:00+00:00",
            probability=0.6,
            action="buy",
        ),
        strategy_account="a",
        method_id="m",
        snapshot_path=path,
        snapshot_sha256=hashlib.sha256(b"x").hexdigest(),
        rules=dict(
            calendar="XSHG",
            purchase_fee_rate="0",
            redemption_fee_bands=[dict(fee_rate="0")],
            confirmation_sessions=1,
            redemption_payment_sessions=1,
        ),
        buy_amount="100",
    )
    entered, release = threading.Event(), threading.Event()
    original = Path.read_bytes

    def blocked_read(self):
        if threading.current_thread().name == "delayed" and self == path:
            entered.set()
            assert release.wait(5)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", blocked_read)
    results = []
    worker = threading.Thread(target=lambda: results.append(prepare(store, **args)), name="delayed")
    worker.start()
    try:
        assert entered.wait(5)
        now[0] = datetime(2026, 11, 3, 14, tzinfo=timezone.utc)
        assert prepare(store, **args)["status"] == "expired"
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert results[0]["status"] == "expired"
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT status FROM shadow_advice").fetchone()[0] == "expired"
