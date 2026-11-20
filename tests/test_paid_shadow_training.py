# 功能概述：用合成到账案例验证逐建议训练适配及时间隔离。
# 代码库关系：模拟研究投影与预测账本，实际复用时间折和 sklearn 候选管线。
# 输入输出与副作用：仅内存合成样本和 pytest 临时锁，不读取真实基金数据。

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from filelock import FileLock

from fund_research import paid_shadow_training as paid

_REAL_LOCAL_LABEL_TIMES = paid._local_label_times


@pytest.fixture(autouse=True)
def declared_test_times(monkeypatch):
    monkeypatch.setattr(
        paid,
        "_local_label_times",
        lambda _session, entries: {
            entry["case"]["binding_id"]: {
                "status": "declared",
                "observed_at": entry["case"]["label_observed_at"],
                "source_event_sha256": entry["case"]["archive_event_sha256"],
            }
            for entry in entries
            if entry.get("status") == "observed"
        },
    )


def _data(action="buy", count=12):
    cases, predictions = [], []
    for index in range(count):
        start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=index * 3)
        evidence = {"evidence_id": f"ev-{index}", "content": f"市场风险观点 {index} abc"}
        prediction = {
            "prediction_id": f"prediction-{index}",
            "fund_code": "003096",
            "target_nav_date": start.date().isoformat(),
            "information_cutoff": (start - timedelta(hours=1)).isoformat(),
            "evidence_ids": [evidence["evidence_id"]],
            "p_up": 0.4 if index % 2 else 0.6,
        }
        value = "-1" if index % 2 else "1"
        case = {
            "case_id": f"case-{index}",
            "binding_id": f"binding-{index}",
            "fund_code": "003096",
            "action": action,
            "target": paid._TARGETS[action],
            "prediction_id": prediction["prediction_id"],
            "holding_start_date": start.date().isoformat(),
            "holding_end_date": (start + timedelta(days=1)).date().isoformat(),
            "label_observed_at": (start + timedelta(days=1)).isoformat(),
            "feature_projection_observed_at": "2026-12-29T00:00:00+00:00",
            "net_value_exact": value,
            "label": int(value == "1"),
            "features": {"p_up": prediction["p_up"], "evidence": [evidence]},
            "evidence_ids": prediction["evidence_ids"],
            "source_urls": [f"https://example.com/{index}"],
            "source_coverage": "complete",
            "local_research_eligible": True,
            "main_account_win_rate": "excluded",
            "archive_event_sha256": f"hash-{index}",
        }
        cases.append({"status": "observed", "case": case})
        predictions.append(prediction)
    return cases, predictions


def _session(tmp_path, predictions):
    return SimpleNamespace(
        lock=FileLock(str(tmp_path / "cycle.lock")),
        ledger=SimpleNamespace(
            lock=FileLock(str(tmp_path / "ledger.lock")), records=lambda _: predictions
        ),
        clock=lambda: datetime(2026, 12, 30, tzinfo=timezone.utc),
    )


def test_both_accounting_targets_train_in_separate_development_folds(tmp_path, monkeypatch):
    for action in ("buy", "sell"):
        cases, predictions = _data(action)
        session = _session(tmp_path, predictions)
        monkeypatch.setattr(
            paid.research,
            "collect_research_cases",
            lambda *_a, **_k: {"status": "observed", "cases": cases},
        )
        result = paid.evaluate_paid_shadow(
            session,
            [entry["case"]["binding_id"] for entry in cases],
            action=action,
            training_cutoff="2026-12-31T00:00:00+00:00",
        )
        assert result["status"] == "completed"
        assert result["target"] == paid._TARGETS[action]
        assert len(result["input_sha256"]) == len(result["split_sha256"]) == 64
        assert (
            result["fold_interpretation"] == "retrospective_research_not_historical_model_execution"
        )
        assert len(result["candidates"]["numeric_logistic"]) == 2
        assert result["metrics"]["numeric_logistic"]["paired_cases"] > 0
        assert "positive_effect_accuracy" in result["metrics"]["numeric_logistic"]["metrics"]
        assert result["metrics"]["numeric_logistic"]["paired_baseline_metrics"] is not None
        for fold in result["folds"]:
            for index in fold["train_indices"]:
                assert result["samples"][index]["label_available_at"] < fold["validation_cutoff"]
                assert result["samples"][index]["holding_end"] < fold["validation_holding_start"]


def test_zero_missing_source_and_insufficient_data_are_reported(tmp_path, monkeypatch):
    cases, predictions = _data(count=3)
    cases[0]["case"].update(net_value_exact="0", label=None)
    cases[1]["case"].update(source_coverage="unknown", source_urls=[None])
    cases.append({"status": "unknown", "binding_id": "bad", "reason": "missing_paid_exit"})
    session = _session(tmp_path, predictions)
    monkeypatch.setattr(
        paid.research,
        "collect_research_cases",
        lambda *_a, **_k: {"status": "observed", "cases": cases},
    )
    result = paid.evaluate_paid_shadow(
        session, ["a", "b", "c", "bad"], action="buy", training_cutoff="2026-12-31T00:00:00+00:00"
    )
    assert result["status"] == "waiting" and result["reason"] == "insufficient_data"
    assert {item["reason"] for item in result["excluded"]} == {
        "zero_outcome",
        "source_identity_unavailable",
        "missing_paid_exit",
    }


def test_label_unavailable_by_validation_is_purged(tmp_path, monkeypatch):
    cases, predictions = _data(count=12)
    cases[0]["case"]["label_observed_at"] = "2026-12-28T00:00:00+00:00"
    session = _session(tmp_path, predictions)
    monkeypatch.setattr(
        paid.research,
        "collect_research_cases",
        lambda *_a, **_k: {"status": "observed", "cases": cases},
    )
    result = paid.evaluate_paid_shadow(
        session,
        [entry["case"]["binding_id"] for entry in cases],
        action="buy",
        training_cutoff="2026-12-31T00:00:00+00:00",
    )
    assert any(
        "label_not_available" in row["reasons"]
        for fold in result["folds"]
        for row in fold["purged"]
    )


def test_unknown_source_can_be_explored_with_repeated_evidence_preserved(tmp_path, monkeypatch):
    cases, predictions = _data(count=12)
    case = cases[0]["case"]
    duplicate = {"evidence_id": "another-id", "content": case["features"]["evidence"][0]["content"]}
    case["features"]["evidence"].append(duplicate)
    case["evidence_ids"].append(duplicate["evidence_id"])
    case["source_urls"].append(None)
    case["source_coverage"] = "unknown"
    session = _session(tmp_path, predictions)
    monkeypatch.setattr(
        paid.research,
        "collect_research_cases",
        lambda *_a, **_k: {"status": "observed", "cases": cases},
    )
    result = paid.evaluate_paid_shadow(
        session,
        [entry["case"]["binding_id"] for entry in cases],
        action="buy",
        training_cutoff="2026-12-31T00:00:00+00:00",
        source_overlap_policy="exploratory_unknown",
    )
    assert result["source_overlap_status"] == "unknown"
    assert result["formal_model_authorization"] is False
    assert len(result["samples"][0]["features"]["evidence"]) == 2
    assert result["samples"][0]["source_urls_observed"][-1] is None


def test_discovery_passes_all_bindings_and_preserves_incomplete(tmp_path, monkeypatch):
    cases, predictions = _data(count=2)
    cases.append({"status": "waiting", "binding_id": "pending", "reason": "payment_pending"})
    session = _session(tmp_path, predictions)
    monkeypatch.setattr(
        paid.bindings,
        "_records",
        lambda *_: (
            {
                str(i): {"record_id": value}
                for i, value in enumerate(["binding-0", "binding-1", "pending"])
            },
            {},
            {},
        ),
    )
    seen = []

    def collect(_session, identities, **_kwargs):
        seen.extend(identities)
        return {"status": "observed", "cases": cases}

    monkeypatch.setattr(paid.research, "collect_research_cases", collect)
    result = paid.discover_and_evaluate_paid_shadow(
        session, action="buy", training_cutoff="2026-12-31T00:00:00+00:00"
    )
    assert seen == ["binding-0", "binding-1", "pending"]
    assert {"binding_id": "pending", "reason": "payment_pending"} in result["excluded"]


def test_discovery_fails_closed_for_corrupt_ledger(tmp_path, monkeypatch):
    session = _session(tmp_path, [])

    def fail(*_):
        raise ValueError("synthetic corruption")

    monkeypatch.setattr(paid.bindings, "_records", fail)
    result = paid.discover_and_evaluate_paid_shadow(
        session, action="buy", training_cutoff="2026-12-31T00:00:00+00:00"
    )
    assert result["status"] == "unknown"
    assert result["reason"] == "binding_discovery_unavailable"


@pytest.mark.parametrize("status", ["waiting", "unknown"])
def test_collection_status_and_reason_are_preserved(tmp_path, monkeypatch, status):
    session = _session(tmp_path, [])
    collected = {"status": status, "reason": "synthetic_collection_reason", "cases": []}
    monkeypatch.setattr(paid.research, "collect_research_cases", lambda *_a, **_k: collected)
    result = paid.evaluate_paid_shadow(
        session, [], action="buy", training_cutoff="2026-12-31T00:00:00+00:00"
    )
    assert result["status"] == status
    assert result["collection"]["reason"] == "synthetic_collection_reason"


def test_local_history_after_restart_and_record_conflicts():
    from fund_research import paired_portfolio_protocol as digests

    records = {
        name: []
        for name in (
            paid.archive._EVENTS,
            paid.archive._OBSERVATIONS,
            paid.archive._FINALS,
            paid.archive._FINALS + "_sync_observations",
            paid.archive._FINALS + "_uncertainties",
        )
    }
    previous = None
    for revision, day in ((1, "2026-01-10"), (2, "2026-12-29")):
        stamp = f"{day}T00:00:00+00:00"
        content = {
            "binding_event_sha256": "binding-hash",
            "inputs": {"sale_batch": "same"},
            "result": {
                "status": "observed",
                "training_eligible": False,
                "included_in_main_account_win_rate": False,
                "profit": "1",
            },
            "implementation": {"version": "same"},
        }
        case = {
            "binding_id": "binding",
            "kind": "buy",
            "revision": revision,
            "previous_event_sha256": previous,
            "content": content,
            "content_sha256": digests._digest(content),
        }
        identity = {
            "policy_id": f"binding:buy:{revision}",
            "fund_code": "003096",
            "target_date": "2026-01-01",
            "decision": {
                "observed_at": stamp,
                "deadline": f"{day}T00:01:00+00:00",
                "write_budget_seconds": 60,
            },
            "case": case,
        }
        event = {
            "event_id": str(uuid4()),
            "record_id": digests._digest(identity),
            "identity": identity,
            "recorded_at": stamp,
        }
        event["event_sha256"] = digests._digest(event)
        observation = {
            "event_id": event["event_id"],
            "event_sha256": event["event_sha256"],
            "observed_at": stamp,
        }
        observation["observation_sha256"] = digests._digest(observation)
        final = {
            "event_id": event["event_id"],
            "observation_sha256": observation["observation_sha256"],
            "observed_at": stamp,
        }
        final["final_sha256"] = digests._digest(final)
        sync = {
            "event_id": event["event_id"],
            "final_sha256": final["final_sha256"],
            "observed_at": stamp,
        }
        sync["sync_observation_sha256"] = digests._digest(sync)
        for name, value in (
            (paid.archive._EVENTS, event),
            (paid.archive._OBSERVATIONS, observation),
            (paid.archive._FINALS, final),
            (paid.archive._FINALS + "_sync_observations", sync),
        ):
            records[name].append(value)
        previous = event["event_sha256"]
    session = SimpleNamespace(
        ledger=SimpleNamespace(_read=lambda name: records.get(name, [])),
        clock=lambda: datetime(2026, 12, 30, tzinfo=timezone.utc),
    )
    entries = [
        {
            "status": "observed",
            "case": {
                "binding_id": "binding",
                "action": "buy",
                "archive_event_sha256": previous,
                "label_observed_at": "2026-12-29T00:00:01+00:00",
            },
        }
    ]
    actual = _REAL_LOCAL_LABEL_TIMES(session, entries)["binding"]
    assert actual["status"] == "declared" and actual["observed_at"] == "2026-01-10T00:00:00+00:00"
    # 模拟跨进程未保留内存完成标记：仅依据本机账本声明，不声明独立时间真实性。
    pristine = deepcopy(records)
    records[paid.archive._FINALS + "_sync_observations"].pop(0)
    assert (
        _REAL_LOCAL_LABEL_TIMES(session, entries)["binding"]["reason"]
        == "archive_original_completion_unavailable"
    )
    records.clear()
    records.update(deepcopy(pristine))
    first_sync = records[paid.archive._FINALS + "_sync_observations"][0]
    first_sync["observed_at"] = "2026-01-09T00:00:00+00:00"
    first_sync["sync_observation_sha256"] = digests._digest(
        {k: v for k, v in first_sync.items() if k != "sync_observation_sha256"}
    )
    with pytest.raises(ValueError, match="sync observation invalid"):
        _REAL_LOCAL_LABEL_TIMES(session, entries)
    records.clear()
    records.update(deepcopy(pristine))
    last = records[paid.archive._EVENTS][-1]
    last_case = last["identity"]["case"]
    last_case["content"]["result"]["profit"] = "2"
    last_case["content_sha256"] = digests._digest(last_case["content"])
    last["record_id"] = digests._digest(last["identity"])
    last["event_sha256"] = digests._digest({k: v for k, v in last.items() if k != "event_sha256"})
    obs = records[paid.archive._OBSERVATIONS][-1]
    obs["event_sha256"] = last["event_sha256"]
    obs["observation_sha256"] = digests._digest(
        {k: v for k, v in obs.items() if k != "observation_sha256"}
    )
    final = records[paid.archive._FINALS][-1]
    final["observation_sha256"] = obs["observation_sha256"]
    final["final_sha256"] = digests._digest({k: v for k, v in final.items() if k != "final_sha256"})
    sync = records[paid.archive._FINALS + "_sync_observations"][-1]
    sync["final_sha256"] = final["final_sha256"]
    sync["sync_observation_sha256"] = digests._digest(
        {k: v for k, v in sync.items() if k != "sync_observation_sha256"}
    )
    entries[0]["case"]["archive_event_sha256"] = last["event_sha256"]
    assert (
        _REAL_LOCAL_LABEL_TIMES(session, entries)["binding"]["reason"]
        == "archive_revision_content_conflict"
    )
    records.clear()
    records.update(deepcopy(pristine))
    entries[0]["case"]["archive_event_sha256"] = previous
    records[paid.archive._FINALS + "_sync_observations"][0]["sync_observation_sha256"] = "tampered"
    with pytest.raises(ValueError, match="sync observation invalid"):
        _REAL_LOCAL_LABEL_TIMES(session, entries)
