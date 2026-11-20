# 功能概述：验证到账影子模型未来计划、可信加载缓存与按建议截止登记信号。
# 代码库关系：复用真实临时模型与 Ledger；horizon 绑定及预测来源使用显式合成替身。
# 输入输出与副作用：只访问 pytest 临时目录和合成样本；新进程测试使用本地 Python。

import json
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from test_paid_shadow_freeze import rig as rig
from test_paid_shadow_model import _selected

from fund_research import paid_shadow_future as future
from fund_research import paid_shadow_model as model


@pytest.fixture
def setup_future(rig, monkeypatch):
    session, now, selection_id = _selected(rig, monkeypatch)
    published = model.publish_model(
        session,
        selection_id=selection_id,
        candidate="numeric_logistic",
        target="paid_buy_net_profit",
    )
    assert published["status"] == "locally_recorded", published
    future._VERIFIED_MODELS.clear()
    horizon_id = "a" * 64
    horizon_event = {
        "event_sha256": "horizon-sha",
        "identity": {"policy": {"fixture": "fee-and-holding-policy"}},
    }
    horizon = {"status": "ready", "event": horizon_event}
    monkeypatch.setattr(future.horizons, "read_protocol", lambda *_: horizon)
    monkeypatch.setattr(future.horizons, "read_historical_protocol", lambda *_: horizon)
    monkeypatch.setattr(
        future.horizons,
        "_policy",
        lambda _: SimpleNamespace(
            start_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
            end_date=date(2027, 1, 31),
            funds={"003096": {}},
        ),
    )
    session.funds = {"003096": SimpleNamespace()}
    start = datetime(2027, 1, 2, 12, tzinfo=timezone.utc)
    info = start + timedelta(minutes=5)
    deadline = start + timedelta(hours=1)
    item = {
        "protocol_id": horizon_id,
        "action": "buy",
        "fund_code": "003096",
        "target_date": "2027-01-03",
        "prediction_id": "synthetic-prediction",
        "information_cutoff": info.isoformat(),
        "deadline": deadline.isoformat(),
    }
    binding = {
        "status": "ready",
        "binding_id": "binding",
        "event": {"event_sha256": "binding-sha", "identity": {"binding": item}},
    }
    monkeypatch.setattr(future.bindings, "read_binding", lambda *_: binding)
    prediction = SimpleNamespace(
        prediction_id="synthetic-prediction", information_cutoff=info, evidence_ids=[]
    )
    monkeypatch.setattr(
        future, "_prediction", lambda *_: (prediction, {"p_up": 0.6, "evidence": []})
    )
    request = {
        "model_id": published["model_id"],
        "horizon_protocol_id": horizon_id,
        "action": "buy",
        "target": "paid_buy_net_profit",
        "fund_codes": ["003096"],
        "forecast_start_time": "20:00",
        "start_at": start.isoformat(),
        "end_at": (start + timedelta(days=1)).isoformat(),
    }
    return session, now, request, item


def test_plan_signal_and_idempotent_read(setup_future):
    session, now, request, item = setup_future
    plan = future.register_plan(session, request)
    assert plan["status"] == "locally_recorded", plan
    assert future.register_plan(session, request)["record_id"] == plan["plan_id"]
    now[0] = datetime(2027, 1, 2, 12, 10, tzinfo=timezone.utc)
    signal = future.record_signal(session, plan_id=plan["plan_id"], binding_id="binding")
    assert signal["status"] == "locally_recorded", signal
    saved = signal["event"]["identity"]["signal"]
    assert saved["target"] == "paid_buy_net_profit"
    assert 0 <= saved["model_probability"] <= 1 and 0 <= saved["baseline_probability"] <= 1
    assert (
        future.record_signal(session, plan_id=plan["plan_id"], binding_id="binding")["record_id"]
        == signal["signal_id"]
    )
    now[0] = datetime(2027, 1, 3, tzinfo=timezone.utc)
    assert future.read_signal(session, signal["signal_id"])["status"] == "locally_recorded"


def test_expired_and_outside_scope_never_create_signal(setup_future):
    session, now, request, item = setup_future
    plan = future.register_plan(session, request)
    now[0] = datetime(2027, 1, 2, 13, 1, tzinfo=timezone.utc)
    assert (
        future.record_signal(session, plan_id=plan["plan_id"], binding_id="binding")["status"]
        == "expired"
    )
    assert session.ledger._read(future._SIGNAL[0]) == []
    item["action"] = "sell"
    assert (
        future.record_signal(session, plan_id=plan["plan_id"], binding_id="binding")["reason"]
        == "binding_outside_frozen_scope"
    )


def test_cache_loads_new_instance_and_rechecks_bytes(setup_future):
    session, now, request, _ = setup_future
    cutoff = datetime(2027, 1, 2, 12, 5, tzinfo=timezone.utc)
    now[0] = datetime(2027, 1, 2, 12, 10, tzinfo=timezone.utc)
    _, first, samples, _ = future._load_verified_model(session, request["model_id"], cutoff)
    assert len(future._VERIFIED_MODELS) == 1
    before = first.predict_proba(__import__("pandas").DataFrame({"p_up": [0.6]})).tolist()
    first[-1].coef_[:] = 0
    samples[0]["features"]["p_up"] = -99
    _, second, later_samples, _ = future._load_verified_model(session, request["model_id"], cutoff)
    assert first is not second
    assert second.predict_proba(__import__("pandas").DataFrame({"p_up": [0.6]})).tolist() == before
    assert later_samples[0]["features"]["p_up"] != -99
    recorded = model.read_model(session, request["model_id"])
    path = (
        session.root
        / "paid-shadow-models"
        / (recorded["event"]["identity"]["model_sha256"] + ".bin")
    )
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="model_unavailable"):
        future._load_verified_model(session, request["model_id"], cutoff)


def test_cache_rejects_environment_change_and_future_cutoff(setup_future, monkeypatch):
    session, now, request, _ = setup_future
    cutoff = datetime(2027, 1, 2, 12, 5, tzinfo=timezone.utc)
    now[0] = datetime(2027, 1, 2, 12, 10, tzinfo=timezone.utc)
    future._load_verified_model(session, request["model_id"], cutoff)
    assert len(future._VERIFIED_MODELS) == 1
    with pytest.raises(ValueError, match="prediction_cutoff_in_future"):
        future._load_verified_model(session, request["model_id"], cutoff + timedelta(days=1))
    source = model._source

    def changed_environment():
        value = source()
        value["environment"]["python"] += " changed"
        return value

    monkeypatch.setattr(model, "_source", changed_environment)
    with pytest.raises(ValueError, match="model_source_or_cutoff_invalid"):
        future._load_verified_model(session, request["model_id"], cutoff)


def test_new_process_rechecks_model_and_has_separate_cache(setup_future):
    session, _, request, _ = setup_future
    script = """
import json, sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from filelock import FileLock
from fund_research.ledger import Ledger
from fund_research.paid_shadow_future import _load_verified_model, _VERIFIED_MODELS
root = Path(sys.argv[1]); clock = lambda: datetime(2027, 1, 2, 12, 10, tzinfo=timezone.utc)
session = SimpleNamespace(root=root, lock=FileLock(str(root / 'cycle.lock')), ledger=Ledger(root / 'ledger', clock=clock), clock=clock)
_load_verified_model(session, sys.argv[2], datetime(2027, 1, 2, 12, 5, tzinfo=timezone.utc))
print(json.dumps({'cache_size': len(_VERIFIED_MODELS)}))
"""
    result = subprocess.check_output(
        [sys.executable, "-c", script, str(session.root), request["model_id"]], text=True
    )
    assert json.loads(result) == {"cache_size": 1}
