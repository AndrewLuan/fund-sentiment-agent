"""对合成前向账户验证缺证回退的共享执行与互斥。"""

import sys
from datetime import datetime, timedelta

import pytest
from test_sentiment_missing_decision import _make_rig
from test_sentiment_missing_decision import missing_rig as missing_rig

from fund_research import sentiment_missing_apply as apply
from fund_research import sentiment_missing_decision as missing


def _simulate_legacy_pending_advice(live):
    """模拟旧版本先提交订单、后保存建议结果前中断的账户状态。"""
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = live.paper._load(db, "sentiment")
        rows = [row for row in state["advices"] if row["status"] == "submitted"]
        assert len(rows) == 1 and len(state["orders"]) == 1
        rows[0]["status"] = "pending"
        rows[0]["result"] = None
        live.paper._save(db, state)
        db.commit()


def test_baseline_fallback_executes_once_and_is_not_sentiment_success(missing_rig):
    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    first = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert first["status"] == "submitted"
    assert first["sentiment_success_eligible"] is False
    assert first["evidence_status"] == "missing_for_current_round"
    assert (
        first["advice"]["intent"]["prediction_id"]
        == decision["event"]["identity"]["baseline_prediction"]["prediction_id"]
    )
    second = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert second["status"] == "submitted"
    report = live.paper.report("sentiment", [])
    assert len(report["orders"]) == 1
    assert report["orders"][0]["order_id"] == first["advice"]["result"]["order_id"]


def test_order_and_advice_rollback_together_on_interruption(missing_rig, monkeypatch):
    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    original = live.paper.clock
    resolve_code = type(live.paper)._resolve_advice_tx.__code__

    def interrupted():
        if sys._getframe(1).f_code is resolve_code:
            raise RuntimeError("synthetic interruption")
        return original()

    monkeypatch.setattr(live.paper, "clock", interrupted)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert live.paper.report("sentiment", [])["orders"] == []
    monkeypatch.setattr(live.paper, "clock", original)
    result = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert result["status"] == "submitted"
    assert len(live.paper.report("sentiment", [])["orders"]) == 1


def test_completed_transaction_survives_report_failure_and_expiry(missing_rig, monkeypatch):
    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    original = live.write_report

    def interrupted(*args, **kwargs):
        raise RuntimeError("synthetic post-commit interruption")

    monkeypatch.setattr(live, "write_report", interrupted)
    with pytest.raises(RuntimeError, match="post-commit"):
        apply.apply_missing_decision(live, decision["event"]["record_id"])
    monkeypatch.setattr(live, "write_report", original)
    clock[0] += timedelta(days=1)
    result = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert result["status"] == "expired" and result["order"] is not None
    with live.paper._connect() as db:
        state = live.paper._load(db, "sentiment")
    assert len(state["orders"]) == 1
    assert state["advices"][0]["status"] == "submitted"


def test_legacy_pending_order_reconciles_after_expiry(missing_rig, monkeypatch):
    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    first = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert first["status"] == "submitted"
    _simulate_legacy_pending_advice(live)
    clock[0] += timedelta(days=1)
    recovered = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert recovered["status"] == "expired" and recovered["order"] is not None
    with live.paper._connect() as db:
        state = live.paper._load(db, "sentiment")
    assert len(state["orders"]) == 1
    assert state["advices"][0]["status"] == "submitted"
    assert datetime.fromisoformat(state["advices"][0]["result"]["recorded_at"]) == clock[0]


@pytest.mark.parametrize("falling", [False, True])
def test_hold_fallback_records_advice_without_order(tmp_path, falling):
    live, clock, _, ids = _make_rig(tmp_path, action="hold", falling=falling)
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    result = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert result["status"] == "hold"
    assert result["advice"]["intent"]["action"] == "hold"
    probability = result["advice"]["intent"]["probability"]
    assert (
        probability <= live.settings.sell_threshold
        if falling
        else probability >= live.settings.buy_threshold
    )
    assert result["advice"]["result"]["reason"] == "missing_evidence_policy_hold"
    assert live.paper.report("sentiment", [])["orders"] == []


def test_apply_rejects_forged_advice(missing_rig):
    live, clock, _, ids = missing_rig
    clock[0] += timedelta(minutes=5)
    saved = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    proof = missing.read_missing_decision(live, saved["event"]["record_id"])
    identity = proof["event"]["identity"]
    cycle, _, _ = missing._cycle_baseline(live, ids["cycle_id"], ids["fund_code"])
    policy_proof = missing.policies.read_missing_policy(live, ids["policy_id"])
    advice = apply._advice(identity)
    advice["action"] = "sell" if advice["action"] != "sell" else "buy"
    with pytest.raises(ValueError, match="differs from frozen decision"):
        apply._transaction(
            live,
            proof,
            cycle,
            advice,
            policy_proof["event"]["identity"]["dependencies"],
            lambda db: None,
        )
    assert live.paper.report("sentiment", [])["orders"] == []


def test_normal_input_and_fallback_compete_for_same_fund(missing_rig):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from fund_research import sentiment_input_registry
    from fund_research.models import EvidenceInput

    live, clock, _, ids = missing_rig
    method = live.ledger.add_method(
        name="synthetic-sentiment", hypothesis="fixture", files={"prompt": "fixture"}
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://fixture.invalid/normal",
            content="synthetic material",
            observed_at=clock[0],
            query="fixture",
            related_funds=[ids["fund_code"]],
        )
    )
    clock[0] += timedelta(minutes=5)
    barrier = Barrier(2)

    def run_fallback():
        barrier.wait(timeout=5)
        try:
            return "fallback", missing.freeze_missing_decision(live, **ids)["status"]
        except ValueError as exc:
            return "fallback", str(exc)

    def run_normal():
        barrier.wait(timeout=5)
        try:
            result = sentiment_input_registry.freeze_sentiment_inputs(
                live.ledger,
                live.paper,
                cycle_id=ids["cycle_id"],
                fund_code=ids["fund_code"],
                method_id=method.method_id,
                evidence_ids=[evidence.evidence_id],
                information_cutoff=clock[0],
            )
            return "normal", result["completion_persistence_status"]
        except ValueError as exc:
            return "normal", str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_fallback), pool.submit(run_normal)]
        outcomes = dict(future.result(timeout=15) for future in futures)
    fallback_rows = live.ledger._read(missing._EVENTS)
    normal_rows = live.ledger._read(sentiment_input_registry._EVENTS)
    assert len(fallback_rows) + len(normal_rows) == 1, outcomes
    assert ("observed" in outcomes.values()) or ("within_cutoff" in outcomes.values()), outcomes


def test_hold_cannot_resolve_without_authentic_decision_observation(tmp_path):
    from copy import deepcopy

    live, clock, _, ids = _make_rig(tmp_path, action="hold")
    clock[0] += timedelta(minutes=5)
    saved = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    decision = missing.read_missing_decision(live, saved["event"]["record_id"])
    identity = decision["event"]["identity"]
    cycle, manifest, baseline = missing._cycle_baseline(live, ids["cycle_id"], ids["fund_code"])
    policy_proof = missing.policies.read_missing_policy(live, ids["policy_id"])
    advice = apply._advice(identity)
    recorded = live.paper.record_advice_batch("sentiment", [advice])
    forged = deepcopy(decision)
    forged["final_sync_observation"]["observed_at"] = (clock[0] - timedelta(minutes=1)).isoformat()
    context = dict(
        decision=forged,
        cycle=cycle,
        advice=advice,
        dependencies=policy_proof["event"]["identity"]["dependencies"],
    )
    _, history = live._cycle_history(manifest)
    with pytest.raises(ValueError, match="observation changed"):
        live._orders(
            "sentiment",
            [baseline],
            history,
            baseline.target_nav_date,
            baseline.deadline,
            only_selected=True,
            thresholds=cycle["context"]["thresholds"],
            proven_advice={key: {**value, "freeze": forged} for key, value in recorded.items()},
            missing_context=context,
        )
    state = live.paper.report("sentiment", [])
    assert state["advices"][0]["status"] == "pending"
    assert state["orders"] == []


@pytest.mark.parametrize("legacy_pending", [False, True])
def test_fallback_buy_sell_settlement_stays_out_of_sentiment_training(
    tmp_path, monkeypatch, legacy_pending
):
    from datetime import date

    from fund_research import collection_dispatch, provisional_trade_cases, terra_handoff_live
    from fund_research.provisional_workflow_win_rate import decide_provisional_win_rate
    from fund_research.workflow_proof_audit import audit_proven_workflow

    live, clock, _, ids = _make_rig(tmp_path, ticking=True)
    clock[0] += timedelta(minutes=5)
    buy = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(seconds=1)
    initial = apply.apply_missing_decision(live, buy["event"]["record_id"])
    assert initial["status"] == "submitted"
    if legacy_pending:
        _simulate_legacy_pending_advice(live)

    clock[0] = clock[0].replace(day=4, hour=22, minute=30, second=0, microsecond=0)
    if legacy_pending:
        recovered = apply.apply_missing_decision(live, buy["event"]["record_id"])
        assert recovered["status"] == "expired" and recovered["order"] is not None
    live._test_fetch_state["last"] = date(2025, 3, 4)
    live.refresh()
    original_fetch = live.fetcher

    def falling(code):
        frame = original_fetch(code)
        frame["unit_nav"] = [1.5 - i * 0.01 for i in range(len(frame))]
        return frame

    live.fetcher = falling
    clock[0] = clock[0].replace(day=5, hour=20, minute=31, second=0, microsecond=0)
    live._test_fetch_state["last"] = date(2025, 3, 5)
    live.cycle()
    before_retry = live.paper.report("sentiment", [])["orders"]
    retry = apply.apply_missing_decision(live, buy["event"]["record_id"])
    assert retry["status"] == "expired"
    assert retry["order"]["order_id"] == before_retry[0]["order_id"]
    assert live.paper.report("sentiment", [])["orders"] == before_retry
    manifest = __import__("json").loads((live.root / "cycle-latest.json").read_text())
    clock[0] += timedelta(seconds=1)
    handoff = terra_handoff_live.freeze(live, {"search": 1, "open": 0, "read": 0})
    plan = collection_dispatch.freeze_dispatch(
        live.ledger,
        handoff_plan_id=handoff["plan_id"],
        output_root=tmp_path / "second-collection",
        join_deadline=clock[0] + timedelta(minutes=1),
        information_cutoff=clock[0] + timedelta(minutes=2),
        workers=[
            {
                "worker_id": "web",
                "scope": "open sources",
                "output_dir": str(tmp_path / "second-collection" / "web"),
                "budget": {"search": 1, "open": 0, "read": 0},
            }
        ],
    )
    clock[0] += timedelta(minutes=2)
    sell = missing.freeze_missing_decision(
        live,
        policy_id=ids["policy_id"],
        cycle_id=manifest["registry"]["cycle_id"],
        fund_code=ids["fund_code"],
        dispatch_id=plan["dispatch_id"],
    )
    assert sell["event"]["identity"]["action"] == "sell"
    clock[0] += timedelta(seconds=1)
    assert apply.apply_missing_decision(live, sell["event"]["record_id"])["status"] == "submitted"

    clock[0] = clock[0].replace(day=6, hour=22, minute=30, second=0, microsecond=0)
    live._test_fetch_state["last"] = date(2025, 3, 6)
    live.refresh()
    clock[0] = clock[0].replace(day=10, hour=22, minute=30, second=0, microsecond=0)
    live._test_fetch_state["last"] = date(2025, 3, 10)
    live.refresh()
    audit = audit_proven_workflow(live)
    assert audit["application_authentication"] == "mixed_frozen_fallback_and_current_content"
    assert audit["summary"]["associated_completed"] == 1, audit
    decision = decide_provisional_win_rate(audit)
    assert decision["sample"]["completed_associated"] == 1
    cases = provisional_trade_cases.build_provisional_trade_cases(live)
    assert len(cases["cases"]) == 1
    assert cases["cases"][0]["label"] == "unknown"
    assert "missing-evidence fallback excluded" in cases["cases"][0]["reasons"][0]

    # v4 重验所列运行绑定；直接替换加载函数后，历史认证也保持未知。
    monkeypatch.setattr(missing, "_decision_source", lambda: {"source": "new version"})
    with pytest.raises(ValueError, match="policy changed"):
        missing.read_missing_decision(live, buy["event"]["record_id"])
    upgraded = audit_proven_workflow(live)
    assert upgraded["summary"]["associated_completed"] == 0
    assert decide_provisional_win_rate(upgraded)["sample"]["completed_associated"] == 0
