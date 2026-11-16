"""临时账本验证可信案例到离线开发评价的冻结和恢复。"""

from datetime import date, timedelta

import pytest
from test_live import rig as rig

from fund_research.trade_research import research_live_trade_cases


def test_real_case_chain_insufficient_and_idempotent(rig):
    live, clock, market = rig
    live.cycle()
    before_orders = live.paper.report("frequency", [])["orders"]
    before_predictions = live.ledger.records("predictions")
    first = research_live_trade_cases(live, ["frequency"])
    assert (
        first["status"] == "insufficient_data"
        and first["result"]["evaluation_mode"] == "development_only"
    )
    assert first["identity"]["case_events"] and first["result"]["excluded"]
    again = research_live_trade_cases(live, ["frequency"])
    assert not again["created"] and again["event_id"] == first["event_id"]
    assert len(live.ledger._read("trade_research")) == 1
    assert before_orders == live.paper.report("frequency", [])["orders"]
    assert before_predictions == live.ledger.records("predictions")
    changed = research_live_trade_cases(live, ["frequency"], min_train_samples=5)
    assert changed["created"] and changed["run_id"] != first["run_id"]
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 4)
    live.refresh()
    clock[0] += timedelta(days=1)
    market["last"] = date(2025, 3, 5)
    live.refresh()
    with live.paper._connect() as db:
        state = live.paper._load(db, "frequency")
    buy = next(o for o in state["orders"] if o["fund_code"] == "000001")
    live.paper.submit_order(
        "frequency",
        "sale",
        "000001",
        "sell",
        "2025-03-06",
        live.funds["000001"].rules,
        units=buy["units"],
    )
    clock[0] += timedelta(days=1)
    live.paper.advance(
        [
            dict(
                fund_code="000001",
                nav_date="2025-03-06",
                nav="1.2",
                observed_at=clock[0].isoformat(),
            )
        ]
    )
    later = research_live_trade_cases(live, ["frequency"])
    assert later["created"] and later["run_id"] != first["run_id"]
    assert len(live.ledger._read("trade_research")) == 3
    clock[0] += timedelta(days=4)
    live.paper.advance(
        [
            dict(
                fund_code="000001",
                nav_date="2025-03-06",
                nav="1.2",
                observed_at=clock[0].isoformat(),
            )
        ]
    )
    live.paper.submit_order(
        "frequency",
        "new-buy",
        "000002",
        "buy",
        "2025-03-11",
        live.funds["000002"].rules,
        amount="1",
    )
    expanded = research_live_trade_cases(live, ["frequency"])
    assert expanded["created"] and expanded["run_id"] != later["run_id"]
    assert len(expanded["identity"]["case_events"]) == len(later["identity"]["case_events"]) + 1


def test_interrupted_result_append_recovers(rig, monkeypatch):
    live, _, _ = rig
    live.cycle()
    append = live.ledger._append

    def fail_once(name, item):
        if name == "trade_research":
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("synthetic interruption")
        return append(name, item)

    monkeypatch.setattr(live.ledger, "_append", fail_once)
    with pytest.raises(OSError, match="interruption"):
        research_live_trade_cases(live, ["frequency"])
    result = research_live_trade_cases(live, ["frequency"])
    assert result["created"] and len(live.ledger._read("trade_research")) == 1
    assert not research_live_trade_cases(live, ["frequency"])["created"]


def test_invalid_inputs_and_source_change(rig, monkeypatch):
    import fund_research.trade_research as research

    live, _, _ = rig
    live.cycle()
    with pytest.raises(ValueError, match="strategy"):
        research_live_trade_cases(live, ["buy_hold"])
    with pytest.raises(TypeError):
        research_live_trade_cases(live, ["frequency"], cases=[])
    monkeypatch.setattr(research, "_method_hash", lambda: "changed")
    with pytest.raises(RuntimeError, match="source changed"):
        research_live_trade_cases(live, ["frequency"])
    assert live.ledger._read("trade_research") == []


def test_interrupted_after_fsync_reuses_result(rig, monkeypatch):
    import fund_research.trade_research as research

    monkeypatch.setattr(
        research.trade_training,
        "evaluate_trade_candidates",
        lambda *a, **k: {
            "evaluation_mode": "development_only",
            "preparation_status": "ready",
            "baseline": {"status": "ok"},
            "candidates": {"model": {"status": "ok"}},
        },
    )
    live, _, _ = rig
    live.cycle()
    append = live.ledger._append

    def after_append(name, item):
        saved = append(name, item)
        if name == "trade_research":
            monkeypatch.setattr(live.ledger, "_append", append)
            raise OSError("after durable write")
        return saved

    monkeypatch.setattr(live.ledger, "_append", after_append)
    with pytest.raises(OSError, match="after durable"):
        research_live_trade_cases(live, ["frequency"])
    recovered = research_live_trade_cases(live, ["frequency"])
    assert not recovered["created"] and len(live.ledger._read("trade_research")) == 1


def test_future_evidence_excluded_from_training(rig, monkeypatch):
    import json
    from hashlib import sha256

    import fund_research.trade_research as research
    from fund_research.daily_supervision import refresh
    from fund_research.models import EvidenceInput

    live, clock, market = rig
    live.cycle()
    for day in (date(2025, 3, 4), date(2025, 3, 5)):
        clock[0] += timedelta(days=1)
        market["last"] = day
        live.refresh()
    with live.paper._connect() as db:
        state = live.paper._load(db, "frequency")
    buy = next(o for o in state["orders"] if o["fund_code"] == "000001")
    live.paper.submit_order(
        "frequency",
        "sale-future-evidence",
        "000001",
        "sell",
        "2025-03-06",
        live.funds["000001"].rules,
        units=buy["units"],
    )
    clock[0] += timedelta(days=1)
    sale = dict(
        fund_code="000001", nav_date="2025-03-06", nav="2", observed_at=clock[0].isoformat()
    )
    live.paper.advance([sale])
    clock[0] += timedelta(days=4)
    live.paper.advance([sale])
    source = live.root / "case.csv"
    source.write_text("synthetic")
    nav = dict(fund_code="000001", nav_date="2025-03-10", nav="2", observed_at=clock[0].isoformat())
    coverage = dict(
        fund_code="000001",
        from_date="2025-03-04",
        through_date="2025-03-10",
        observed_at=clock[0].isoformat(),
        source="synthetic",
        complete=True,
        event_types=["cash_dividend", "share_conversion"],
        share_conversion_verified=True,
        share_conversion_unhandled=False,
    )
    refresh(
        live.paper,
        "frequency",
        buy["order_id"],
        "2025-03-10",
        nav,
        coverage,
        source=dict(path=str(source), sha256=sha256(source.read_bytes()).hexdigest()),
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/future",
            content="late",
            observed_at=clock[0],
            query="synthetic",
            related_funds=["000001"],
        )
    )
    with live.ledger.lock:
        rows = live.ledger._read("predictions")
        for row in rows:
            if row["prediction_id"] == buy["prediction_id"]:
                row["evidence_ids"] = [evidence.evidence_id]
        (live.ledger.root / "predictions.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    original = research.trade_training.evaluate_trade_candidates
    captured = []

    def inspect(data, **kwargs):
        captured.extend(data["cases"])
        return original(data, **kwargs)

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", inspect)
    result = research_live_trade_cases(live, ["frequency"])
    target = next(c for c in captured if c["buy_order_id"] == buy["order_id"])
    assert target["status"] == "unresolved" and target["label"] == "unknown"
    assert all(
        item["buy_order_id"] != buy["order_id"]
        for candidate in result["result"]["candidates"].values()
        for item in candidate["oof"]
    )


def test_evaluation_releases_cycle_lock_and_concurrent_success(rig, monkeypatch):
    import threading

    import fund_research.trade_research as research

    live, _, _ = rig
    live.cycle()
    entered, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return {
            "evaluation_mode": "development_only",
            "preparation_status": "ready",
            "baseline": {"status": "ok"},
            "candidates": {"model": {"status": "ok"}},
        }

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", slow)
    results, errors = [], []

    def work():
        try:
            results.append(research_live_trade_cases(live, ["frequency"]))
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=work)
    worker.start()
    try:
        assert entered.wait(5)
        with live.lock:
            pass
        # 另一调用完成并发的相同运行，先写入成功结果。
        monkeypatch.setattr(
            research.trade_training,
            "evaluate_trade_candidates",
            lambda *a, **k: {
                "evaluation_mode": "development_only",
                "preparation_status": "ready",
                "baseline": {"status": "ok"},
                "candidates": {"model": {"status": "ok"}},
            },
        )
        first = research_live_trade_cases(live, ["frequency"])
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and not errors
    assert (
        first["created"]
        and not results[0]["created"]
        and results[0]["event_id"] == first["event_id"]
    )
    assert len(live.ledger._read("trade_research")) == 1


def test_failure_retry_and_candidate_status(rig, monkeypatch):
    import fund_research.trade_research as research

    live, _, _ = rig
    live.cycle()

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic fit failure")

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", fail)
    first = research_live_trade_cases(live, ["frequency"])
    assert first["status"] == "failed" and first["attempt"] == 1
    all_failed = {
        "evaluation_mode": "development_only",
        "preparation_status": "ready",
        "baseline": {"status": "ok"},
        "candidates": {"a": {"status": "no_result"}, "b": {"status": "no_result"}},
    }
    monkeypatch.setattr(
        research.trade_training, "evaluate_trade_candidates", lambda *a, **k: all_failed
    )
    second = research_live_trade_cases(live, ["frequency"])
    assert (
        second["status"] == "failed"
        and second["run_id"] == first["run_id"]
        and second["attempt"] == 2
    )
    partial = dict(all_failed, candidates={"a": {"status": "ok"}, "b": {"status": "partial"}})
    monkeypatch.setattr(
        research.trade_training, "evaluate_trade_candidates", lambda *a, **k: partial
    )
    third = research_live_trade_cases(live, ["frequency"])
    assert third["status"] == "partial" and third["attempt"] == 3
    success = dict(all_failed, candidates={"a": {"status": "ok"}, "b": {"status": "ok"}})
    monkeypatch.setattr(
        research.trade_training, "evaluate_trade_candidates", lambda *a, **k: success
    )
    fourth = research_live_trade_cases(live, ["frequency"])
    assert fourth["status"] == "completed" and fourth["attempt"] == 4
    assert not research_live_trade_cases(live, ["frequency"])["created"]


def _completed_fixture(live, clock, market):
    from hashlib import sha256

    from fund_research.daily_supervision import refresh

    live.cycle()
    for d in (date(2025, 3, 4), date(2025, 3, 5)):
        clock[0] += timedelta(days=1)
        market["last"] = d
        live.refresh()
    with live.paper._connect() as db:
        state = live.paper._load(db, "frequency")
    buy = next(o for o in state["orders"] if o["fund_code"] == "000001")
    live.paper.submit_order(
        "frequency",
        "sale",
        "000001",
        "sell",
        "2025-03-06",
        live.funds["000001"].rules,
        units=buy["units"],
    )
    clock[0] += timedelta(days=1)
    live.paper.advance(
        [dict(fund_code="000001", nav_date="2025-03-06", nav="2", observed_at=clock[0].isoformat())]
    )
    clock[0] += timedelta(days=4)
    live.paper.advance(
        [dict(fund_code="000001", nav_date="2025-03-06", nav="2", observed_at=clock[0].isoformat())]
    )
    path = live.root / "source.csv"
    path.write_text("synthetic source")
    nav = dict(fund_code="000001", nav_date="2025-03-10", nav="2", observed_at=clock[0].isoformat())
    coverage = dict(
        fund_code="000001",
        from_date="2025-03-04",
        through_date="2025-03-10",
        observed_at=clock[0].isoformat(),
        source="synthetic",
        complete=True,
        event_types=["cash_dividend", "share_conversion"],
        share_conversion_verified=True,
        share_conversion_unhandled=False,
    )
    refresh(
        live.paper,
        "frequency",
        buy["order_id"],
        "2025-03-10",
        nav,
        coverage,
        source=dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest()),
    )
    prediction = next(
        p for p in live.ledger.records("predictions") if p["prediction_id"] == buy["prediction_id"]
    )
    return path, live.ledger.root / "snapshots" / (prediction["data_snapshot_sha256"] + ".csv"), buy


@pytest.mark.parametrize(
    "damage", ["source_change", "source_delete", "forecast_change", "new_case"]
)
def test_during_fit_case_sources_revalidated(rig, monkeypatch, damage):
    import fund_research.trade_research as research

    live, clock, market = rig
    path, archive, buy = _completed_fixture(live, clock, market)

    if damage == "forecast_change":
        # 仅供离线竞态测试：模拟未来可重验覆盖，令预测原件成为案例依赖。
        from fund_research import trade_cases
        from fund_research.daily_supervision import read_account_snapshots

        original_audit = trade_cases.audit_batches

        def synthetic_audit(account, records, state):
            result = original_audit(account, records, state)
            for batch in result["batches"]:
                if batch["buy_order_id"] == buy["order_id"] and batch["reasons"] == [
                    "coverage_verification_unavailable"
                ]:
                    snapshot = next(
                        r for r in records if r["result"]["buy_order_id"] == buy["order_id"]
                    )
                    batch.update(
                        status="completed",
                        reasons=[],
                        verified_snapshot=snapshot,
                        final_profit_exact=snapshot["result"]["final_profit_exact"],
                    )
            return result

        assert read_account_snapshots(live.paper.path, "frequency")["snapshots"]
        monkeypatch.setattr(trade_cases, "audit_batches", synthetic_audit)

    def evaluate(data, **kwargs):
        case = next(c for c in data["cases"] if c["buy_order_id"] == buy["order_id"])
        if damage == "forecast_change":
            assert case["status"] == "completed" and case["prediction"] is not None
        else:
            assert case["status"] == "unresolved" and case["label"] == "unknown"
            assert case["reasons"] == ["coverage_verification_unavailable"]
        if damage == "source_change":
            path.write_text("changed")
        elif damage == "source_delete":
            path.unlink()
        elif damage == "forecast_change":
            archive.write_text("damaged")
        else:
            live.paper.submit_order(
                "frequency",
                "new",
                "000002",
                "buy",
                "2025-03-11",
                live.funds["000002"].rules,
                amount="1",
            )
        return dict(
            evaluation_mode="development_only",
            preparation_status="ready",
            baseline={"status": "ok"},
            candidates={"model": {"status": "ok"}},
        )

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", evaluate)
    outcome = research_live_trade_cases(live, ["frequency"])
    assert outcome["status"] == "stale" and "changed" in outcome["result"]["invalidation"]
    assert live.ledger._read("trade_research")[-1]["status"] == "stale"
    events = live.ledger._read("trade_case_archive")
    assert any(e["previous_event_id"] is not None for e in events) or damage == "new_case"
    monkeypatch.setattr(
        research.trade_training,
        "evaluate_trade_candidates",
        lambda *a, **k: dict(
            evaluation_mode="development_only",
            preparation_status="insufficient_data",
            baseline={"status": "no_result"},
            candidates={"model": {"status": "no_result"}},
        ),
    )
    next_run = research_live_trade_cases(live, ["frequency"])
    assert next_run["run_id"] != outcome["run_id"]


@pytest.mark.parametrize("dependency", ["trade_success", "models", "live", "paired_action_rules"])
def test_during_fit_dependency_source_change_is_stale(rig, monkeypatch, dependency):
    from pathlib import Path

    import fund_research.trade_research as research

    live, _, _ = rig
    live.cycle()
    original = Path.read_bytes
    altered = [False]

    def reading(path):
        data = original(path)
        return (
            data + b"altered"
            if altered[0] and path == Path(getattr(research, dependency).__file__)
            else data
        )

    monkeypatch.setattr(Path, "read_bytes", reading)

    def evaluate(*args, **kwargs):
        altered[0] = True
        return dict(
            evaluation_mode="development_only",
            preparation_status="ready",
            baseline={"status": "ok"},
            candidates={"model": {"status": "ok"}},
        )

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", evaluate)
    result = research_live_trade_cases(live, ["frequency"])
    assert result["status"] == "stale" and "source changed" in result["result"]["invalidation"]


def test_stale_revokes_prior_success_and_late_worker_cannot_restore(rig, monkeypatch):
    import threading

    import fund_research.trade_research as research

    live, _, _ = rig
    live.cycle()
    entered_a, entered_c = threading.Event(), threading.Event()
    release_a, release_c = threading.Event(), threading.Event()
    bad_a = threading.Event()
    original_hash = research._method_hash

    def hash_by_thread():
        if threading.current_thread().name == "worker-a" and bad_a.is_set():
            return "changed"
        return original_hash()

    def evaluate(*args, **kwargs):
        name = threading.current_thread().name
        if name == "worker-a":
            entered_a.set()
            assert release_a.wait(5)
            bad_a.set()
        elif name == "worker-c":
            entered_c.set()
            assert release_c.wait(5)
        return dict(
            evaluation_mode="development_only",
            preparation_status="ready",
            baseline={"status": "ok"},
            candidates={"model": {"status": "ok"}},
        )

    monkeypatch.setattr(research, "_method_hash", hash_by_thread)
    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", evaluate)
    values, errors = {}, []

    def work(key):
        try:
            values[key] = research_live_trade_cases(live, ["frequency"])
        except Exception as exc:
            errors.append(exc)

    a = threading.Thread(target=work, args=("a",), name="worker-a")
    c = threading.Thread(target=work, args=("c",), name="worker-c")
    a.start()
    assert entered_a.wait(5)
    c.start()
    assert entered_c.wait(5)
    try:
        first = research_live_trade_cases(live, ["frequency"])
        assert first["status"] == "completed"
        release_a.set()
        a.join(5)
        assert not a.is_alive() and values["a"]["status"] == "stale"
        release_c.set()
        c.join(5)
        assert not c.is_alive() and values["c"]["status"] == "stale" and not values["c"]["created"]
    finally:
        release_a.set()
        release_c.set()
        a.join(5)
        c.join(5)
    assert not errors
    again = research_live_trade_cases(live, ["frequency"])
    assert again["status"] == "completed" and again["created"] and again["attempt"] == 3
    final = research_live_trade_cases(live, ["frequency"])
    assert (
        final["status"] == "completed"
        and not final["created"]
        and final["event_id"] == again["event_id"]
    )
    assert [event["status"] for event in live.ledger._read("trade_research")] == [
        "completed",
        "stale",
        "completed",
    ]


def test_case_input_manifest_reconstructs_for_success_insufficient_and_failure(rig, monkeypatch):
    from fund_research import trade_research as research
    from fund_research.trade_case_archive import read_trade_case_archive
    from fund_research.trade_learning import _hash

    live, _, _ = rig
    live.cycle()
    initial = research_live_trade_cases(live, ["frequency"])
    assert initial["status"] == "insufficient_data"

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic evaluation failure")

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", fail)
    failed = research_live_trade_cases(live, ["frequency"], min_train_samples=5)
    assert failed["status"] == "failed"
    monkeypatch.setattr(
        research.trade_training,
        "evaluate_trade_candidates",
        lambda *args, **kwargs: dict(
            evaluation_mode="development_only",
            preparation_status="ready",
            baseline={"status": "ok"},
            candidates={"model": {"status": "ok"}},
        ),
    )
    success = research_live_trade_cases(live, ["frequency"], min_train_samples=6)
    assert success["status"] == "completed"
    events = {e["event_id"]: e for e in read_trade_case_archive(live.ledger)}
    for item in (initial, failed, success):
        manifest = item["result"]["case_input_manifest"]
        reconstructed = dict(
            generated_at=manifest["generated_at"],
            cases=[events[eid]["case"] for eid in manifest["event_ids"]],
        )
        assert _hash(reconstructed) == manifest["input_sha256"]
        assert research._digest(item["result"]) == item["result_sha256"]
        if "input_sha256" in item["result"]:
            assert item["result"]["input_sha256"] == manifest["input_sha256"]
