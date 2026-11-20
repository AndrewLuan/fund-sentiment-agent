# 功能概述：验证已选择到账影子候选的拟合、登记和异常恢复。
# 代码库关系：复用真实临时 Ledger、冻结研究和 selection fixture，以及本机 sklearn 与模型字节存储。
# 输入输出与副作用：仅使用 pytest 临时目录及合成数据，不读取真实账户或执行未来预测。

import json
from copy import deepcopy
from datetime import datetime, timezone

from test_paid_shadow_freeze import rig as rig
from test_paid_shadow_selection import _frozen
from test_paid_shadow_training import _data

from fund_research import paid_shadow_freeze as freeze
from fund_research import paid_shadow_model as model
from fund_research import paid_shadow_selection as selection
from fund_research import paired_portfolio_protocol as directories


def _selected(rig, monkeypatch):
    session, now, plan, frozen = _frozen(rig, monkeypatch)
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    chosen = selection.select_candidate(
        session, plan_id=plan["plan_id"], evaluation_id=frozen["evaluation_id"]
    )
    assert chosen["status"] == "locally_recorded", chosen
    assert chosen["event"]["identity"]["choice"]["selected"] == "numeric_logistic"
    return session, now, chosen["selection_id"]


def test_publish_selected_model_and_repeat_without_refit(rig, monkeypatch):
    session, _, selection_id = _selected(rig, monkeypatch)
    result = model.publish_model(
        session,
        selection_id=selection_id,
        candidate="numeric_logistic",
        target="paid_buy_net_profit",
    )
    assert result["status"] == "locally_recorded", result
    identity = result["event"]["identity"]
    assert identity["target"] == "paid_buy_net_profit" and identity["fund_code"] == "buy"
    assert result["future_validation"] == "not_established"
    assert result["main_strategy_promotion"] == "not_established"

    def fail(*_args, **_kwargs):
        raise AssertionError("repeat should not fit")

    monkeypatch.setattr(model, "_fit", fail)
    again = model.publish_model(
        session,
        selection_id=selection_id,
        candidate="numeric_logistic",
        target="paid_buy_net_profit",
    )
    assert again["model_id"] == result["model_id"]
    checked = model.read_model(session, result["model_id"])
    assert checked["status"] == "locally_recorded"
    assert checked["formal_model_authorization"] is False


def test_reject_wrong_candidate_target_and_early_start(rig, monkeypatch):
    session, now, selection_id = _selected(rig, monkeypatch)
    for candidate in ("baseline", "char_tfidf_logistic"):
        result = model.publish_model(
            session, selection_id=selection_id, candidate=candidate, target="paid_buy_net_profit"
        )
        assert result["reason"] == "selected_candidate_unavailable"
    assert (
        model.publish_model(
            session,
            selection_id=selection_id,
            candidate="numeric_logistic",
            target="paid_sell_minus_holding_control_net_profit",
        )["reason"]
        == "model_target_mismatch"
    )
    now[0] = datetime(2026, 12, 30, tzinfo=timezone.utc)
    assert (
        model.publish_model(
            session,
            selection_id=selection_id,
            candidate="numeric_logistic",
            target="paid_buy_net_profit",
        )["status"]
        == "unknown"
    )
    assert session.ledger._read(model._EVENTS[0]) == []


def test_unknown_source_and_changed_model_bytes_are_rejected(rig, monkeypatch):
    session, _, selection_id = _selected(rig, monkeypatch)
    original = selection.read_selection

    def unknown_source(*args, **kwargs):
        result = deepcopy(original(*args, **kwargs))
        result["event"]["identity"]["choice"]["source_overlap_status"] = "unknown"
        return result

    monkeypatch.setattr(selection, "read_selection", unknown_source)
    assert (
        model.publish_model(
            session,
            selection_id=selection_id,
            candidate="numeric_logistic",
            target="paid_buy_net_profit",
        )["reason"]
        == "source_overlap_unknown"
    )
    monkeypatch.setattr(selection, "read_selection", original)
    result = model.publish_model(
        session,
        selection_id=selection_id,
        candidate="numeric_logistic",
        target="paid_buy_net_profit",
    )
    assert result["status"] == "locally_recorded"
    path = (
        session.root / "paid-shadow-models" / (result["event"]["identity"]["model_sha256"] + ".bin")
    )
    path.write_bytes(b"tampered")
    assert model.read_model(session, result["model_id"])["status"] == "unknown"


def test_changed_fit_binding_is_not_used(rig, monkeypatch):
    session, _, selection_id = _selected(rig, monkeypatch)
    monkeypatch.setattr(model, "_fit", lambda *_args: ({}, b"fake"))
    result = model.publish_model(
        session,
        selection_id=selection_id,
        candidate="numeric_logistic",
        target="paid_buy_net_profit",
    )
    assert result["status"] == "unknown"
    assert "model_fit_bindings_changed" in result["detail"]
    assert session.ledger._read(model._EVENTS[0]) == []


def test_self_consistent_forged_features_do_not_match_frozen_samples(rig, monkeypatch):
    session, _, selection_id = _selected(rig, monkeypatch)
    result = model.publish_model(
        session,
        selection_id=selection_id,
        candidate="numeric_logistic",
        target="paid_buy_net_profit",
    )
    assert result["status"] == "locally_recorded"
    event_path = session.ledger.root / f"{model._EVENTS[0]}.jsonl"
    observation_path = session.ledger.root / f"{model._EVENTS[1]}.jsonl"
    final_path = session.ledger.root / f"{model._EVENTS[2]}.jsonl"
    sync_path = session.ledger.root / f"{model._EVENTS[2]}_sync_observations.jsonl"
    event, observation, final, sync = (
        json.loads(path.read_text())
        for path in (event_path, observation_path, final_path, sync_path)
    )
    identity = event["identity"]
    identity["features"]["p_up"][0] = 0.12345
    identity["features_sha256"] = directories._digest(identity["features"])
    event["record_id"] = directories._digest(identity)
    event["event_sha256"] = directories._digest(
        {key: value for key, value in event.items() if key != "event_sha256"}
    )
    observation["event_sha256"] = event["event_sha256"]
    observation["observation_sha256"] = directories._digest(
        {key: value for key, value in observation.items() if key != "observation_sha256"}
    )
    final["observation_sha256"] = observation["observation_sha256"]
    final["final_sha256"] = directories._digest(
        {key: value for key, value in final.items() if key != "final_sha256"}
    )
    sync["final_sha256"] = final["final_sha256"]
    sync["sync_observation_sha256"] = directories._digest(
        {key: value for key, value in sync.items() if key != "sync_observation_sha256"}
    )
    for path, item in zip(
        (event_path, observation_path, final_path, sync_path),
        (event, observation, final, sync),
        strict=True,
    ):
        path.write_text(json.dumps(item) + "\n")
    checked = model.read_model(session, event["record_id"])
    assert checked["status"] == "unknown"
    assert "model_binding_or_time_invalid" in checked["detail"]


def test_text_feature_verifier_keeps_repeated_evidence():
    sample = {"features": {"evidence": [{"content": "相同观点"}, {"content": "相同观点"}]}}
    assert model.feature_v1.project("char_tfidf_logistic", [sample]) == ["相同观点\n相同观点"]


def test_interruption_after_model_record_retains_unknown(rig, monkeypatch):
    session, _, selection_id = _selected(rig, monkeypatch)
    original = model.proofs._save

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("synthetic interrupted confirmation")

    monkeypatch.setattr(model.proofs, "_save", fail)
    assert (
        model.publish_model(
            session,
            selection_id=selection_id,
            candidate="numeric_logistic",
            target="paid_buy_net_profit",
        )["status"]
        == "unknown"
    )
    monkeypatch.setattr(model.proofs, "_save", original)
    again = model.publish_model(
        session,
        selection_id=selection_id,
        candidate="numeric_logistic",
        target="paid_buy_net_profit",
    )
    assert again["status"] == "unknown" and again["reason"] == "model_write_uncertain"


def test_sell_comparison_target_stays_separate_from_buy(rig, monkeypatch):
    session, now, request = rig
    cases, _ = _data(action="sell")
    monkeypatch.setattr(
        freeze.research,
        "collect_research_cases",
        lambda *_args, **_kwargs: {
            "status": "observed",
            "cases": deepcopy(cases),
            "projection_completed_at": session.clock().isoformat(),
        },
    )

    def unavailable(*_args, **_kwargs):
        raise ValueError("synthetic empty vocabulary")

    monkeypatch.setattr(freeze.training.attitude, "build_candidate", unavailable)
    request["action"] = "sell"
    plan = freeze.register_plan(session, request)
    frozen = freeze.freeze_evaluation(session, plan["plan_id"])
    assert frozen["status"] == "locally_recorded", frozen
    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)
    chosen = selection.select_candidate(
        session, plan_id=plan["plan_id"], evaluation_id=frozen["evaluation_id"]
    )
    assert chosen["status"] == "locally_recorded", chosen
    target = "paid_sell_minus_holding_control_net_profit"
    result = model.publish_model(
        session, selection_id=chosen["selection_id"], candidate="numeric_logistic", target=target
    )
    assert result["status"] == "locally_recorded", result
    assert result["event"]["identity"]["fund_code"] == "sell"
    assert result["event"]["identity"]["target"] == target
