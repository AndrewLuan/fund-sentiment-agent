# 功能概述：验证到账影子研究计划与评价的事前冻结、幂等恢复和截止后读取。
# 代码库关系：复用真实 Ledger、写后证明与合成 sklearn 研究样本；案例投影及来源身份使用显式替身。
# 输入输出与副作用：只操作 pytest 临时目录，不调用真实金融接口。

import json
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from filelock import FileLock
from test_paid_shadow_training import _data

from fund_research import paid_shadow_freeze as freeze
from fund_research.ledger import Ledger


@pytest.fixture
def rig(tmp_path, monkeypatch):
    now = [datetime(2026, 12, 30, tzinfo=timezone.utc)]

    def clock():
        now[0] += timedelta(microseconds=1)
        return now[0]

    ledger = Ledger(tmp_path / "ledger", clock=clock)
    session = SimpleNamespace(
        root=tmp_path, lock=FileLock(str(tmp_path / "cycle.lock")), ledger=ledger, clock=clock
    )
    cases, predictions = _data()
    for prediction in predictions:
        ledger._append("predictions", prediction)
    # 研究来源使用合成替身；历史 verifier 字节和运行环境仍使用真实身份。
    monkeypatch.setattr(
        freeze,
        "_source",
        lambda: {
            "fixture": "synthetic",
            "files": {"evaluation_verifier_v1": freeze._V1_SOURCE_SHA256},
            "model_runtime": {"environment": freeze.evaluation_v1.environment()},
        },
    )
    monkeypatch.setattr(
        freeze.bindings,
        "_records",
        lambda *_: (
            {str(i): {"record_id": entry["case"]["binding_id"]} for i, entry in enumerate(cases)},
            {},
            {},
        ),
    )
    monkeypatch.setattr(
        freeze.research,
        "collect_research_cases",
        lambda *_a, **_k: {
            "status": "observed",
            "cases": deepcopy(cases),
            "projection_completed_at": clock().isoformat(),
        },
    )
    monkeypatch.setattr(
        freeze.training,
        "_local_label_times",
        lambda _session, entries: {
            entry["case"]["binding_id"]: {
                "status": "declared",
                "observed_at": entry["case"]["label_observed_at"],
                "source_event_sha256": entry["case"]["archive_event_sha256"],
            }
            for entry in entries
        },
    )
    request = {
        "action": "buy",
        "training_cutoff": "2026-12-31T00:00:00+00:00",
        "source_overlap_policy": "require_verified",
        "n_splits": 2,
        "min_train_samples": 4,
        "selection_policy": {
            "min_cases": 4,
            "min_dates": 4,
            "min_per_class": 1,
            "min_brier_improvement": 0.0,
            "candidate_order": ["numeric_logistic", "char_tfidf_logistic"],
            "evaluation_mode": "development_only",
            "status": "provisional",
        },
    }
    return session, now, request


def test_plan_and_complete_evaluation_are_idempotent_and_read_after_cutoff(rig):
    session, now, request = rig
    plan = freeze.register_plan(session, request)
    assert plan["status"] == "locally_recorded"
    assert freeze.register_plan(session, request)["plan_id"] == plan["plan_id"]
    first = freeze.freeze_evaluation(session, plan["plan_id"])
    assert first["status"] == "locally_recorded", first
    identity = first["event"]["identity"]
    assert len(identity["projection"]["cases"]) == len(identity["evaluation"]["samples"]) == 12
    assert identity["evaluation"]["target"] == "paid_buy_net_profit"
    assert identity["evaluation"]["formal_model_authorization"] is False
    assert (
        freeze.freeze_evaluation(session, plan["plan_id"])["evaluation_id"]
        == first["evaluation_id"]
    )
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    checked = freeze.read_evaluation(session, first["evaluation_id"])
    assert checked["status"] == "locally_recorded"
    assert checked["cross_process_completion_authentication"] == "unknown"
    assert (
        freeze.freeze_evaluation(session, plan["plan_id"])["evaluation_id"]
        == first["evaluation_id"]
    )


def test_plan_conflict_and_late_new_plan_preserve_existing_record(rig):
    session, now, request = rig
    plan = freeze.register_plan(session, request)
    changed = deepcopy(request)
    changed["selection_policy"]["min_cases"] += 1
    assert freeze.register_plan(session, changed)["reason"] == "plan_policy_conflict"
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    changed["action"] = "sell"
    assert freeze.register_plan(session, changed)["reason"] == "plan_cutoff_passed"
    assert freeze.read_plan(session, plan["plan_id"])["status"] == "locally_recorded"


def test_interrupted_first_write_is_unknown_and_retry_does_not_backfill(rig, monkeypatch):
    session, _, request = rig
    original = freeze.proofs._sync

    def fail(*_args):
        raise OSError("synthetic interruption")

    monkeypatch.setattr(freeze.proofs, "_sync", fail)
    assert freeze.register_plan(session, request)["status"] == "unknown"
    monkeypatch.setattr(freeze.proofs, "_sync", original)
    again = freeze.register_plan(session, request)
    assert again["status"] == "unknown" and again["reason"] == "write_completion_uncertain"
    assert len(session.ledger._read(freeze._PLAN[0])) == 1


def test_interruption_after_full_write_is_not_confirmed_in_same_process(rig, monkeypatch):
    session, _, request = rig
    original = freeze.proofs._save

    def fail_after_save(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("synthetic post-sync interruption")

    monkeypatch.setattr(freeze.proofs, "_save", fail_after_save)
    assert freeze.register_plan(session, request)["status"] == "unknown"
    monkeypatch.setattr(freeze.proofs, "_save", original)
    result = freeze.register_plan(session, request)
    assert result["status"] == "unknown" and result["reason"] == "write_completion_uncertain"


def test_waiting_evaluation_and_projection_conflict_do_not_freeze(rig, monkeypatch):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    original = freeze.training.evaluate_paid_shadow
    monkeypatch.setattr(
        freeze.training,
        "evaluate_paid_shadow",
        lambda *_a, **_k: {"status": "waiting", "reason": "insufficient_data"},
    )
    result = freeze.freeze_evaluation(session, plan["plan_id"])
    assert result["status"] == "waiting" and result["evaluation"]["reason"] == "insufficient_data"
    monkeypatch.setattr(freeze.training, "evaluate_paid_shadow", original)
    collect = freeze.research.collect_research_cases

    def conflicting_projection(*args, **kwargs):
        result = collect(*args, **kwargs)
        # 第二次收集的案例与已完成评价不一致。
        conflicting_projection.calls += 1
        if conflicting_projection.calls == 2:
            result["cases"][0]["case"]["label"] ^= 1
        return result

    conflicting_projection.calls = 0
    monkeypatch.setattr(freeze.research, "collect_research_cases", conflicting_projection)
    result = freeze.freeze_evaluation(session, plan["plan_id"])
    assert result["status"] == "unknown" and "evaluation_and_projection_differ" in result["detail"]
    assert session.ledger._read(freeze._EVAL[0]) == []


def test_changed_evaluation_event_is_unknown(rig):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    saved = freeze.freeze_evaluation(session, plan["plan_id"])
    assert saved["status"] == "locally_recorded"
    path = session.ledger.root / f"{freeze._EVAL[0]}.jsonl"
    event = json.loads(path.read_text())
    event["identity"]["evaluation"]["samples"][0]["label"] = 9
    path.write_text(json.dumps(event) + "\n")
    assert freeze.read_evaluation(session, saved["evaluation_id"])["status"] == "unknown"


def test_candidate_failure_preserved_when_baseline_is_complete(rig, monkeypatch):
    session, _, request = rig
    plan = freeze.register_plan(session, request)

    def fail(*_args, **_kwargs):
        raise ValueError("synthetic empty vocabulary")

    monkeypatch.setattr(freeze.training.attitude, "build_candidate", fail)
    frozen = freeze.freeze_evaluation(session, plan["plan_id"])
    assert frozen["status"] == "locally_recorded"
    evaluation = frozen["event"]["identity"]["evaluation"]
    assert evaluation["status"] == "partial"
    assert all(row["status"] == "ok" for row in evaluation["candidates"]["frequency"])
    assert all(
        row["status"] == "failed" and "synthetic empty vocabulary" in row["reason"]
        for row in evaluation["candidates"]["char_tfidf_logistic"]
    )
    assert freeze.read_evaluation(session, frozen["evaluation_id"])["status"] == "locally_recorded"


@pytest.mark.parametrize("mutation", ["probability", "summary", "baseline_summary", "case"])
def test_candidate_cases_and_metrics_must_match(rig, monkeypatch, mutation):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    evaluate = freeze.training.evaluate_paid_shadow

    def corrupt(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        fold = next(
            row for row in result["candidates"]["numeric_logistic"] if row["status"] == "ok"
        )
        if mutation == "probability":
            case = fold["cases"][0]
            case["probability"] = 1.0 - case["probability"]
        elif mutation == "summary":
            result["metrics"]["numeric_logistic"]["metrics"]["brier_score"] += 0.1
        elif mutation == "baseline_summary":
            result["metrics"]["numeric_logistic"]["paired_baseline_metrics"]["brier_score"] += 0.1
        else:
            fold["cases"][0]["case_id"] = "different"
        return result

    monkeypatch.setattr(freeze.training, "evaluate_paid_shadow", corrupt)
    result = freeze.freeze_evaluation(session, plan["plan_id"])
    assert result["status"] == "unknown", result
    assert "candidate_" in result["detail"]
    assert session.ledger._read(freeze._EVAL[0]) == []


def test_incomplete_baseline_and_changed_folds_block_freeze(rig, monkeypatch):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    actual = freeze.training.evaluate_paid_shadow

    def broken_baseline(*args, **kwargs):
        result = actual(*args, **kwargs)
        result["status"] = "partial"
        result["candidates"]["frequency"][0]["status"] = "failed"
        return result

    monkeypatch.setattr(freeze.training, "evaluate_paid_shadow", broken_baseline)
    assert freeze.freeze_evaluation(session, plan["plan_id"])["status"] == "unknown"
    assert session.ledger._read(freeze._EVAL[0]) == []

    def broken_fold(*args, **kwargs):
        result = actual(*args, **kwargs)
        result["folds"][0]["validation_indices"] = []
        return result

    monkeypatch.setattr(freeze.training, "evaluate_paid_shadow", broken_fold)
    assert freeze.freeze_evaluation(session, plan["plan_id"])["status"] == "unknown"
    assert session.ledger._read(freeze._EVAL[0]) == []


def test_new_process_reads_record_as_local_declaration(rig):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    saved = freeze.freeze_evaluation(session, plan["plan_id"])
    assert saved["status"] == "locally_recorded"
    program = """
import json, sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from filelock import FileLock
from fund_research.ledger import Ledger
from fund_research.paid_shadow_freeze import read_evaluation
root = Path(sys.argv[1])
clock = lambda: datetime(2027, 1, 1, tzinfo=timezone.utc)
session = SimpleNamespace(root=root, lock=FileLock(str(root / 'cycle.lock')), ledger=Ledger(root / 'ledger', clock=clock), clock=clock)
result = read_evaluation(session, sys.argv[2])
print(json.dumps({'status': result['status'], 'completion': result['cross_process_completion_authentication']}))
"""
    output = subprocess.check_output(
        [sys.executable, "-c", program, str(session.root), saved["evaluation_id"]], text=True
    )
    assert json.loads(output) == {"status": "locally_recorded", "completion": "unknown"}


def test_historical_v1_read_is_independent_of_current_feature_and_fold_code(rig, monkeypatch):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    saved = freeze.freeze_evaluation(session, plan["plan_id"])
    assert saved["status"] == "locally_recorded"
    assert saved["event"]["identity"]["verification_version"] == "paid_shadow_evaluation_v1"
    monkeypatch.setattr(
        freeze.training.shadow_trade_learning,
        "_temporal_folds",
        lambda *_: ([], ["new_implementation"]),
    )
    monkeypatch.setattr(freeze.training, "_sample", lambda *_: {"new": "projection"})
    result = freeze.read_evaluation(session, saved["evaluation_id"])
    assert result["status"] == "locally_recorded", result
    assert result["cross_process_completion_authentication"] == "unknown"


def test_unknown_historical_version_and_changed_loaded_verifier_are_unknown(rig, monkeypatch):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    saved = freeze.freeze_evaluation(session, plan["plan_id"])
    assert saved["status"] == "locally_recorded"
    with pytest.raises(ValueError, match="verification_version_unavailable"):
        freeze.validate_frozen_evaluation(
            saved["event"]["identity"]["evaluation"],
            plan["event"]["identity"]["plan"],
            version="unknown",
            source=plan["event"]["identity"]["source"],
        )
    monkeypatch.setattr(freeze.evaluation_v1, "_metrics", lambda *_: {})
    plan_result = freeze.read_plan(session, plan["plan_id"])
    assert plan_result["status"] == "unknown"
    assert "semantic function" in plan_result["detail"]
    result = freeze.read_evaluation(session, saved["evaluation_id"])
    assert result["status"] == "unknown"
    assert "frozen_plan_unavailable" in result["detail"]


def test_pre_version_plan_keeps_unknown_instead_of_using_current_rules(rig, monkeypatch):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    read = freeze._read

    def pre_version(*args):
        result = read(*args)
        if args[1] == freeze._PLAN and result["status"] == "locally_recorded":
            result = deepcopy(result)
            result["event"]["identity"].pop("verification_version")
        return result

    monkeypatch.setattr(freeze, "_read", pre_version)
    result = freeze.read_plan(session, plan["plan_id"])
    assert result["status"] == "unknown"
    assert "verification_version_unavailable" in result["detail"]


@pytest.mark.parametrize("binding", ["inspector", "target"])
def test_historical_verifier_rejects_changed_global_binding(rig, monkeypatch, binding):
    session, _, request = rig
    plan = freeze.register_plan(session, request)
    if binding == "inspector":
        monkeypatch.setattr(freeze.semantic_compile, "inspect_functions", lambda *_: {})
    else:
        monkeypatch.setattr(freeze.evaluation_v1, "_TARGETS", {"buy": "different"})
    result = freeze.read_plan(session, plan["plan_id"])
    assert result["status"] == "unknown"
    assert "historical_verifier_bindings_changed" in result["detail"]


def test_plan_registration_rejects_loaded_verifier_replacement(rig, monkeypatch):
    session, _, request = rig
    monkeypatch.setattr(freeze.evaluation_v1, "_metrics", lambda *_: {})
    result = freeze.register_plan(session, request)
    assert result["status"] == "unknown"
    assert "semantic function" in result["detail"]
    assert session.ledger._read(freeze._PLAN[0]) == []
