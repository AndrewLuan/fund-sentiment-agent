# 功能概述：验证到账影子开发候选选择、基线对照和冻结后账本交接。
# 代码库关系：复用真实临时 Ledger 与冻结研究 fixture；案例和部分候选概率使用合成数据。
# 输入输出与副作用：只在 pytest 临时目录登记研究选择，不运行真实交易。

from copy import deepcopy
from datetime import datetime, timezone

from test_paid_shadow_freeze import rig as rig

from fund_research import paid_shadow_freeze as freeze
from fund_research import paid_shadow_selection as selection


def _frozen(rig, monkeypatch):
    session, now, request = rig
    plan = freeze.register_plan(session, request)

    def fail(*_args, **_kwargs):
        raise ValueError("synthetic empty vocabulary")

    monkeypatch.setattr(freeze.training.attitude, "build_candidate", fail)
    frozen = freeze.freeze_evaluation(session, plan["plan_id"])
    assert frozen["status"] == "locally_recorded", frozen
    return session, now, plan, frozen


def test_frozen_selection_uses_complete_paired_candidate_and_keeps_failure(rig, monkeypatch):
    session, now, plan, frozen = _frozen(rig, monkeypatch)
    assert (
        selection.select_candidate(
            session, plan_id=plan["plan_id"], evaluation_id=frozen["evaluation_id"]
        )["reason"]
        == "training_cutoff_not_passed"
    )
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    result = selection.select_candidate(
        session, plan_id=plan["plan_id"], evaluation_id=frozen["evaluation_id"]
    )
    assert result["status"] == "locally_recorded", result
    choice = result["event"]["identity"]["choice"]
    assert choice["selected"] == "numeric_logistic"
    assert choice["candidates"]["char_tfidf_logistic"]["status"] == "failed"
    assert "synthetic empty vocabulary" in choice["candidates"]["char_tfidf_logistic"]["reason"]
    assert choice["candidates"]["numeric_logistic"]["improvement"] > 0
    again = selection.select_candidate(
        session, plan_id=plan["plan_id"], evaluation_id=frozen["evaluation_id"]
    )
    assert again["selection_id"] == result["selection_id"]
    checked = selection.read_selection(session, result["selection_id"])
    assert checked["cross_process_completion_authentication"] == "unknown"
    monkeypatch.setattr(selection, "_source", lambda: {"updated_orchestrator": True})
    assert selection.read_selection(session, result["selection_id"])["status"] == "locally_recorded"
    monkeypatch.setattr(selection.verifier_v1, "identity", lambda: {"version": "unknown"})
    assert selection.read_selection(session, result["selection_id"])["status"] == "unknown"


def test_selection_threshold_and_corrupt_candidate(rig, monkeypatch):
    session, _, plan, frozen = _frozen(rig, monkeypatch)
    spec = plan["event"]["identity"]["plan"]
    evaluation = deepcopy(frozen["event"]["identity"]["evaluation"])
    higher = deepcopy(spec)
    higher["selection_policy"]["min_cases"] = 999
    choice = selection._choose(higher, evaluation)
    assert choice["selected"] == "baseline"
    assert "validation_sample_thresholds_not_met" in choice["reasons"]
    evaluation["candidates"]["numeric_logistic"][0]["cases"][0]["label"] ^= 1
    choice = selection._choose(spec, evaluation)
    assert choice["selected"] == "baseline"
    assert choice["candidates"]["numeric_logistic"]["status"] == "failed"


def test_unknown_source_or_baseline_cannot_be_selected(rig, monkeypatch):
    session, now, plan, frozen = _frozen(rig, monkeypatch)
    spec = plan["event"]["identity"]["plan"]
    evaluation = deepcopy(frozen["event"]["identity"]["evaluation"])
    evaluation["source_overlap_status"] = "unknown"
    try:
        selection._choose(spec, evaluation)
    except ValueError as exc:
        assert str(exc) == "source_overlap_unknown"
    else:
        raise AssertionError("unknown source overlap was accepted")
    evaluation["source_overlap_status"] = "checked_known_urls"
    evaluation["candidates"]["frequency"][0]["status"] = "failed"
    try:
        selection._choose(spec, evaluation)
    except ValueError as exc:
        assert str(exc) == "baseline_fold_unavailable"
    else:
        raise AssertionError("failed baseline was accepted")


def test_selection_interrupted_write_remains_unknown(rig, monkeypatch):
    session, now, plan, frozen = _frozen(rig, monkeypatch)
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    original = selection.proofs._save

    def fail_after_save(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("synthetic interruption after sync")

    monkeypatch.setattr(selection.proofs, "_save", fail_after_save)
    assert (
        selection.select_candidate(
            session, plan_id=plan["plan_id"], evaluation_id=frozen["evaluation_id"]
        )["status"]
        == "unknown"
    )
    monkeypatch.setattr(selection.proofs, "_save", original)
    retry = selection.select_candidate(
        session, plan_id=plan["plan_id"], evaluation_id=frozen["evaluation_id"]
    )
    assert retry["status"] == "unknown" and retry["reason"] == "selection_write_uncertain"
