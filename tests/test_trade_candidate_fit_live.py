"""以合成 Ledger 验证内存拟合锁边界、失效与回退。"""

import threading
from copy import deepcopy
from datetime import timedelta

import test_live
from test_trade_candidate_live import setup_run
from test_trade_candidate_selection import POLICY

from fund_research import trade_candidate_fit_live as module

rig = test_live.rig


def test_fit_and_no_orders(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    with live.paper._connect() as db:
        before = list(db.iterdump())
    result = module.fit_live_candidate(live, run["run_id"], POLICY)
    assert result["status"] == "provisional" and result["model"] is not None
    assert result["manifest"]["target"] == "positive_final_net_profit_among_completed_nonzero_cases"
    with live.paper._connect() as db:
        assert list(db.iterdump()) == before


def test_concurrent_stale_discards_model(rig, monkeypatch):
    live, clock, _ = rig
    run, _, _ = setup_run(live, clock, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    original = module.trade_candidate_fit.fit_candidate

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(module.trade_candidate_fit, "fit_candidate", slow)
    output = []
    thread = threading.Thread(
        target=lambda: output.append(module.fit_live_candidate(live, run["run_id"], POLICY))
    )
    thread.start()
    try:
        assert entered.wait(5)
        with live.lock:
            with live.ledger.lock:
                live.ledger._append(
                    "trade_research", dict(run, event_id="stale", attempt=2, status="stale")
                )
    finally:
        release.set()
        thread.join(5)
    assert (
        not thread.is_alive() and output[0]["selected"] == "baseline" and output[0]["model"] is None
    )


def test_changed_source_or_clock_discards_model(rig, monkeypatch):
    live, clock, _ = rig
    run, payload, _ = setup_run(live, clock, monkeypatch)
    original = module.trade_candidate_fit.fit_candidate

    def changed(*args, **kwargs):
        fitted = original(*args, **kwargs)
        mutated = deepcopy(payload)
        mutated["cases"][0]["label"] = "zero"
        monkeypatch.setattr(
            module.trade_candidate_live, "build_live_trade_cases", lambda *a: mutated
        )
        return fitted

    monkeypatch.setattr(module.trade_candidate_fit, "fit_candidate", changed)
    result = module.fit_live_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline" and result["model"] is None
    monkeypatch.setattr(
        module.trade_candidate_live, "build_live_trade_cases", lambda *a: deepcopy(payload)
    )

    def backwards(*args, **kwargs):
        fitted = original(*args, **kwargs)
        clock[0] -= timedelta(days=1)
        return fitted

    monkeypatch.setattr(module.trade_candidate_fit, "fit_candidate", backwards)
    result = module.fit_live_candidate(live, run["run_id"], POLICY)
    assert result["selected"] == "baseline" and result["model"] is None


def test_real_account_source_changed_during_fit_discards_model(rig, monkeypatch):
    from test_trade_research import _completed_fixture

    from fund_research import trade_research as research

    live, clock, market = rig
    source, _, buy = _completed_fixture(live, clock, market)

    def fake_development(data, **kwargs):
        return dict(
            evaluation_mode="development_only",
            preparation_status="ready",
            input_sha256=research._digest(data),
            baseline={"status": "ok"},
            candidates={"model": {"status": "ok"}},
        )

    monkeypatch.setattr(research.trade_training, "evaluate_trade_candidates", fake_development)
    run = research.research_live_trade_cases(live, ["frequency"])
    assert run["status"] == "completed"
    with live.paper._connect() as db:
        orders_before = live.paper._load(db, "frequency")["orders"]
    monkeypatch.setattr(
        module.trade_candidate_selection,
        "plan_candidate",
        lambda *args: {"selected": "numeric_logistic"},
    )

    def during(*args, **kwargs):
        source.write_text("modified")
        return object(), {"case": "synthetic"}

    monkeypatch.setattr(module.trade_candidate_fit, "fit_candidate", during)
    result = module.fit_live_candidate(live, run["run_id"], POLICY)
    assert result["model"] is None and result["selected"] == "baseline"
    assert "changed" in result["reasons"][0]
    with live.paper._connect() as db:
        assert live.paper._load(db, "frequency")["orders"] == orders_before
