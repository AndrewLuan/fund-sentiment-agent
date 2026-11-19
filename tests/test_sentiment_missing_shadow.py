"""离线验证缺证回退建议的影子场景及研究样本边界。"""

import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
import test_live
from test_sentiment_missing_decision import _make_rig

from fund_research import sentiment_missing_apply as apply
from fund_research import sentiment_missing_decision as missing
from fund_research import shadow_trade_learning as learning
from fund_research.shadow import ShadowStore, scenario_identity
from fund_research.shadow_advice import prepare


@pytest.fixture(params=[False, True], ids=["buy", "sell"])
def case(tmp_path, monkeypatch, request):
    original = test_live.rig.__wrapped__

    def with_shadow(path):
        live, clock, state = original(path)
        codes = list(live.funds)
        live.settings = live.settings.model_copy(
            update={
                "shadow_enabled": True,
                "daily_supervision_enabled": True,
                "shadow_buy_amounts": {code: "100" for code in codes},
                "shadow_buy_sources": {code: "synthetic" for code in codes},
                "shadow_sell_policies": {
                    code: {
                        "units": "10",
                        "holding_days": 30,
                        "cost_basis": "units_times_latest_nav",
                        "assumption_source": "synthetic holding",
                        "nav_source": "fixture",
                    }
                    for code in codes
                },
            }
        )
        return live, clock, state

    monkeypatch.setattr(test_live, "rig", SimpleNamespace(__wrapped__=with_shadow))
    live, clock, _, ids = _make_rig(tmp_path, ticking=True, falling=request.param)
    clock[0] += timedelta(minutes=5)
    decision = missing.freeze_missing_decision(live, **ids)
    clock[0] += timedelta(microseconds=1)
    return live, clock, ids, decision, request.param


def test_fallback_shadow_is_linked_idempotently_and_is_not_sentiment_training(case):
    live, _, ids, decision, falling = case
    if not falling:
        with sqlite3.connect(live.paper.path) as db:
            state = json.loads(
                db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
            )
            state["cash"] = "0"
            db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
            db.commit()
    result = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert result["status"] == "blocked"
    assert result["sentiment_success_eligible"] is False
    intent = result["advice"]["intent"]
    assert intent["action"] == ("sell" if falling else "buy")
    scenario = scenario_identity("sentiment", intent["request_id"], "1")
    path = live.root / "shadow.sqlite3"
    with sqlite3.connect(path) as db:
        row = db.execute(
            "SELECT payload,status FROM shadow_advice WHERE id=?", (scenario,)
        ).fetchone()
        assert row is not None and row[1] == "submitted"
        payload = json.loads(row[0])
        assert payload["missing_decision_id"] == decision["event"]["record_id"]
        proof = json.loads(
            db.execute(
                "SELECT proof FROM shadow_advice_verified WHERE id=?", (scenario,)
            ).fetchone()[0]
        )
        assert proof["missing_decision"]["event"] == decision["event"]
        assert proof["missing_decision"]["sentiment_success_eligible"] is False
        saved = db.execute(
            "SELECT order_id FROM requests WHERE account=? AND request=?", (scenario, scenario)
        ).fetchone()
        assert saved is not None
        prediction = decision["event"]["identity"]["baseline_prediction"]
        sample = {"scenario_id": scenario, "assumptions": payload, "prediction": prediction}
        with pytest.raises(ValueError, match="missing_evidence_fallback"):
            learning._prediction_inputs(
                live, db, sample, {}, Counter(), {}, Counter(), {}, Counter()
            )
    repeated = apply.apply_missing_decision(live, decision["event"]["record_id"])
    assert repeated["status"] == "blocked" and repeated["sentiment_success_eligible"] is False
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT order_id FROM requests WHERE account=? AND request=?", (scenario, scenario)
            ).fetchone()
            == saved
        )
        assert (
            db.execute("SELECT count(*) FROM shadow_advice WHERE id=?", (scenario,)).fetchone()[0]
            == 1
        )


def test_existing_shadow_order_recovers_after_cutoff(case):
    live, clock, _, decision, _ = case
    first = apply.apply_missing_decision(live, decision["event"]["record_id"])
    intent = first["advice"]["intent"]
    scenario = scenario_identity("sentiment", intent["request_id"], "1")
    path = live.root / "shadow.sqlite3"
    with sqlite3.connect(path) as db:
        before = db.execute(
            "SELECT order_id FROM requests WHERE account=? AND request=?", (scenario, scenario)
        ).fetchone()
    assert before is not None
    clock[0] = datetime.fromisoformat(intent["deadline"]) + timedelta(seconds=1)
    live._recover_existing_shadow_associations()
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT order_id FROM requests WHERE account=? AND request=?", (scenario, scenario)
            ).fetchone()
            == before
        )
        assert (
            db.execute("SELECT count(*) FROM shadow_advice WHERE id=?", (scenario,)).fetchone()[0]
            == 1
        )


def test_wrong_missing_decision_cannot_create_shadow_order(case):
    live, _, _, decision, _ = case
    first = apply.apply_missing_decision(live, decision["event"]["record_id"])
    intent = first["advice"]["intent"]
    path = live.root / "shadow.sqlite3"
    scenario = scenario_identity("sentiment", intent["request_id"], "1")
    with sqlite3.connect(path) as db:
        payload = json.loads(
            db.execute("SELECT payload FROM shadow_advice WHERE id=?", (scenario,)).fetchone()[0]
        )
    payload["missing_decision_id"] = "0" * 64
    store = ShadowStore(path, clock=live.clock)
    with pytest.raises(ValueError, match="decision unavailable"):
        prepare(store, live_session=live, **payload)
    with sqlite3.connect(path) as db:
        assert (
            db.execute("SELECT count(*) FROM requests WHERE account=?", (scenario,)).fetchone()[0]
            == 1
        )


def test_sentiment_baseline_without_origin_cannot_enter_shadow_training(case):
    live, _, _, decision, _ = case
    result = apply.apply_missing_decision(live, decision["event"]["record_id"])
    intent = result["advice"]["intent"]
    scenario = scenario_identity("sentiment", intent["request_id"], "1")
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        payload = json.loads(
            db.execute("SELECT payload FROM shadow_advice WHERE id=?", (scenario,)).fetchone()[0]
        )
        payload.pop("missing_decision_id")
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        db.execute("UPDATE shadow_advice SET payload=? WHERE id=?", (raw, scenario))
        db.execute(
            "UPDATE shadow_advice_verified SET payload_sha256=? WHERE id=?",
            (hashlib.sha256(raw.encode()).hexdigest(), scenario),
        )
        db.commit()
        sample = {
            "scenario_id": scenario,
            "assumptions": payload,
            "prediction": decision["event"]["identity"]["baseline_prediction"],
        }
        with pytest.raises(ValueError, match="missing_evidence_fallback"):
            learning._prediction_inputs(
                live, db, sample, {}, Counter(), {}, Counter(), {}, Counter()
            )


def test_forged_shadow_cycle_and_payload_are_excluded_by_registered_origin(case):
    from fund_research.shadow_learning_archive import archive_shadow_daily_cases

    live, clock, _, decision, _ = case
    result = apply.apply_missing_decision(live, decision["event"]["record_id"])
    intent = result["advice"]["intent"]
    scenario = scenario_identity("sentiment", intent["request_id"], "1")
    clock[0] = (clock[0] + timedelta(days=2)).replace(hour=22, minute=30)
    live._test_fetch_state["last"] = clock[0].date()
    live.refresh()
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        payload = json.loads(
            db.execute("SELECT payload FROM shadow_advice WHERE id=?", (scenario,)).fetchone()[0]
        )
        proof = json.loads(
            db.execute(
                "SELECT proof FROM shadow_advice_verified WHERE id=?", (scenario,)
            ).fetchone()[0]
        )
        payload.pop("missing_decision_id")
        proof.pop("missing_decision")
        proof["cycle"]["frequency_method_id"] = "f" * 64
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        db.execute("UPDATE shadow_advice SET payload=? WHERE id=?", (raw, scenario))
        db.execute(
            "UPDATE shadow_advice_verified SET payload_sha256=?, proof=? WHERE id=?",
            (hashlib.sha256(raw.encode()).hexdigest(), json.dumps(proof), scenario),
        )
        db.commit()
    archive_shadow_daily_cases(live)
    research = learning.prepare_shadow_trade_learning(live, action=intent["action"], horizon=1)
    assert all(sample["scenario_id"] != scenario for sample in research["samples"])
    assert any(
        item["scenario_id"] == scenario and item["reason"] == "missing_evidence_fallback_excluded"
        for item in research["excluded"]
    )
