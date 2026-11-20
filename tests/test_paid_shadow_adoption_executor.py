"""用临时配对库验证冻结动作的提交、回滚和重试。"""

import json
import sqlite3
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace

from test_paid_shadow_adoption_carrier import prepared
from test_provisional_comparison_policy import forecast

from fund_research import paid_shadow_adoption_action as actions
from fund_research import paid_shadow_adoption_carrier as carrier
from fund_research import paid_shadow_adoption_executor as executor
from fund_research import paid_shadow_adoption_transaction as transaction


def setup_execution(tmp_path, monkeypatch, assessment="archive"):
    session, clock, plan_id = prepared(tmp_path, monkeypatch)
    bound = carrier.initialize(session, plan_id)
    assert bound["status"] == "locally_recorded", bound
    session.settings = SimpleNamespace(enabled=True)
    clock[0] = datetime(2026, 1, 4, tzinfo=timezone.utc)
    deps = {
        "assessment": {"identity": {"policy_id": "policy"}, "event_sha256": "a"},
        "signal": {"event_sha256": "b"},
        "policy": {"event_sha256": "c"},
        "proposal": {
            "assessment_id": assessment,
            "signal_id": "signal",
            "fund_code": "003096",
            "target_date": "2026-01-05",
            "nav_p_up": "0.7",
            "prediction_id": "prediction",
            "original_action": "buy",
            "candidate_action": "hold",
            "deadline": "2026-01-04T12:45:00Z",
        },
    }
    monkeypatch.setattr(actions, "_dependencies", lambda *_, **_kwargs: deepcopy(deps))
    frozen = actions.freeze_action(session, assessment, "signal")
    assert frozen["status"] == "locally_recorded", frozen
    prediction = forecast(0.7)
    prediction.update(
        prediction_id="prediction",
        information_cutoff="2026-01-03T23:00:00+00:00",
        issued_at="2026-01-03T23:01:00+00:00",
        deadline="2026-01-04T12:45:00+00:00",
    )
    records = session.ledger.records
    monkeypatch.setattr(
        session.ledger,
        "records",
        lambda key: [prediction] if key == "predictions" else records(key),
    )
    return session, clock, bound, frozen, prediction


def order_counts(bound):
    with sqlite3.connect(bound["account_path"]) as db:
        return sorted(
            len(json.loads(row[0])["orders"]) for row in db.execute("SELECT state FROM accounts")
        )


def test_commit_retry_and_historical_read(tmp_path, monkeypatch):
    session, clock, bound, frozen, _ = setup_execution(tmp_path, monkeypatch)
    first = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert first["status"] == "observed", first
    assert first["created"] is True
    assert order_counts(bound) == [0, 1]
    clock[0] = datetime(2026, 1, 5, tzinfo=timezone.utc)
    retry = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert retry["status"] == "observed", retry
    assert retry["created"] is False
    assert retry["receipt"] == first["receipt"]
    assert order_counts(bound) == [0, 1]


def test_wrong_archive_is_rejected(tmp_path, monkeypatch):
    session, _, bound, frozen, _ = setup_execution(tmp_path, monkeypatch, assessment="wrong")
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "unknown"
    assert "action_assessment_not_bound" in result["detail"]
    assert order_counts(bound) == [0, 0]


def test_changed_prediction_is_rejected(tmp_path, monkeypatch):
    session, _, bound, frozen, prediction = setup_execution(tmp_path, monkeypatch)
    prediction["p_up"] = 0.8
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "unknown"
    assert "prediction_carrier_scope_mismatch" in result["detail"]
    assert order_counts(bound) == [0, 0]


def test_prediction_in_wrong_direction_is_rejected(tmp_path, monkeypatch):
    session, _, bound, frozen, prediction = setup_execution(tmp_path, monkeypatch)
    prediction["p_up"] = 0.4
    # 保留相同冻结动作并构造一致概率，单独检验阈值检查。
    original = executor.actions.read_action

    def wrong_direction(*args, **kwargs):
        result = deepcopy(original(*args, **kwargs))
        result["event"]["identity"]["nav_p_up"] = "0.4"
        return result

    monkeypatch.setattr(executor.actions, "read_action", wrong_direction)
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "unknown"
    assert "prediction_carrier_scope_mismatch" in result["detail"]
    assert order_counts(bound) == [0, 0]


def test_prediction_issued_after_action_is_rejected(tmp_path, monkeypatch):
    session, _, bound, frozen, prediction = setup_execution(tmp_path, monkeypatch)
    prediction["issued_at"] = "2026-01-04T00:01:00+00:00"
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "unknown"
    assert "prediction_carrier_scope_mismatch" in result["detail"]
    assert order_counts(bound) == [0, 0]


def test_nontrading_base_date_is_rejected(tmp_path, monkeypatch):
    session, _, bound, frozen, prediction = setup_execution(tmp_path, monkeypatch)
    prediction["base_nav_date"] = "2026-01-03"
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "unknown"
    assert "prediction_carrier_scope_mismatch" in result["detail"]
    assert order_counts(bound) == [0, 0]


def test_second_arm_failure_rolls_back(tmp_path, monkeypatch):
    session, _, bound, frozen, _ = setup_execution(tmp_path, monkeypatch)
    original = transaction.daily._execute_arm
    calls = []

    def fail_second(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("synthetic failure")
        return original(*args)

    monkeypatch.setattr(transaction.daily, "_execute_arm", fail_second)
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "unknown", result
    assert result["transaction_may_have_committed"] is False
    assert order_counts(bound) == [0, 0]


def test_post_commit_failure_retries_without_duplicate(tmp_path, monkeypatch):
    session, _, bound, frozen, _ = setup_execution(tmp_path, monkeypatch)
    original = transaction.read_pair_tx
    calls = []

    def fail_post_commit(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("synthetic post-commit failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(transaction, "read_pair_tx", fail_post_commit)
    result = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert result["status"] == "unknown", result
    assert result["transaction_may_have_committed"] is True
    monkeypatch.setattr(transaction, "read_pair_tx", original)
    retry = executor.apply_action(session, bound["binding_id"], frozen["action_id"])
    assert retry["status"] == "observed", retry
    assert retry["created"] is False
    assert order_counts(bound) == [0, 1]
