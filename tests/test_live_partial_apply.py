"""合成周期逐基金申请测试：验证冻结身份、跨存储中断恢复和截止边界。

复用 test_live 的隔离目录、受控时钟与本地行情 fixture；通过故障注入检查清单、
建议及订单之间的重试，线程事件用于观察运行锁，所有数据均为合成数据。
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Event

import pytest
import test_live
from filelock import Timeout
from live_proof_fixtures import add_proven_forecast

from fund_research.live import LiveSession
from fund_research.models import EvidenceInput, ForecastInput

rig = test_live.rig


def prepare(rig):
    live, clock, _ = rig
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    snapshot = Path(cycle["snapshot"])
    method = live.ledger.add_method(
        name="partial fixture", hypothesis="fixture", files={"method.txt": "partial"}
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/fixture",
            content="fixture",
            query="fixture",
            observed_at=clock[0],
            related_funds=list(live.funds),
        )
    )

    def add(code):
        return add_proven_forecast(
            live,
            clock,
            cycle,
            ForecastInput(
                fund_code=code,
                base_nav_date=date.fromisoformat(cycle["base_nav_date"]),
                target_nav_date=date.fromisoformat(cycle["target_nav_date"]),
                information_cutoff=clock[0],
                deadline=datetime.fromisoformat(cycle["deadline"]),
                p_up=0.8,
                method_id=method.method_id,
                evidence_ids=[evidence.evidence_id],
                data_snapshot_sha256=sha256(snapshot.read_bytes()).hexdigest(),
                rationale="fixture",
            ),
        )

    return live, clock, cycle, method, add


def sentiment_orders(live):
    return live.paper.report("sentiment", [])["orders"]


def test_partial_then_remaining_and_idempotent(rig):
    live, _, _, method, add = prepare(rig)
    codes = list(live.funds)
    add(codes[0])
    with pytest.raises(ValueError, match="缺失"):
        live.apply_sentiment(method.method_id, codes[1])
    report = live.apply_sentiment(method.method_id, codes[0])
    assert len(sentiment_orders(live)) == 1
    assert report["cycle_status"]["sentiment_status"] == "partial"
    assert report["cycle_status"]["application"]["funds"][codes[1]]["status"] == "missing"
    live.apply_sentiment(method.method_id, codes[0])
    assert len(sentiment_orders(live)) == 1
    add(codes[1])
    report = live.apply_sentiment(method.method_id, codes[1])
    assert report["cycle_status"]["sentiment_status"] == "applied"
    assert len(sentiment_orders(live)) == 2


@pytest.mark.parametrize("stage", ["intent", "order", "applied"])
def test_partial_retries_interrupted_stages(rig, monkeypatch, stage):
    live, _, cycle, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    from fund_research import live as live_module

    if stage == "intent":
        original = live.paper._record_advice_batch_tx

        def fail(*args, **kwargs):
            raise RuntimeError("synthetic intent failure")

        monkeypatch.setattr(live.paper, "_record_advice_batch_tx", fail)
    elif stage == "order":
        original = live.paper.resolve_advice

        def fail(*args, **kwargs):
            raise RuntimeError("synthetic order failure")

        monkeypatch.setattr(live.paper, "resolve_advice", fail)
    else:
        original = live_module.atomic_json

        def fail(path, value):
            if (
                path.name == f"{cycle['target_nav_date']}.json"
                and value.get("funds", {}).get(code, {}).get("status") == "applied"
            ):
                raise RuntimeError("synthetic applied failure")
            return original(path, value)

        monkeypatch.setattr(live_module, "atomic_json", fail)
    with pytest.raises(RuntimeError, match="synthetic"):
        live.apply_sentiment(method.method_id, code)
    if stage == "intent":
        monkeypatch.setattr(live.paper, "_record_advice_batch_tx", original)
    elif stage == "order":
        monkeypatch.setattr(live.paper, "resolve_advice", original)
    else:
        monkeypatch.setattr(live_module, "atomic_json", original)
    live.apply_sentiment(method.method_id, code)
    live.apply_sentiment(method.method_id, code)
    assert len(sentiment_orders(live)) == 1
    app = json.loads((live.root / "applications" / f"{cycle['target_nav_date']}.json").read_text())
    assert app["funds"][code]["status"] == "applied"


def test_expired_planned_never_creates_order_and_other_fund_is_missing(rig, monkeypatch):
    live, clock, cycle, method, add = prepare(rig)
    codes = list(live.funds)
    add(codes[0])
    add(codes[1])

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic intent failure")

    monkeypatch.setattr(live.paper, "_record_advice_batch_tx", fail)
    with pytest.raises(RuntimeError):
        live.apply_sentiment(method.method_id, codes[0])
    clock[0] = datetime.fromisoformat(cycle["deadline"]) + timedelta(seconds=1)
    report = live.apply_sentiment(method.method_id, codes[0])
    assert report["cycle_status"]["application"]["funds"][codes[0]]["status"] == "expired"
    assert not sentiment_orders(live)
    with pytest.raises(ValueError, match="截止时间"):
        live.apply_sentiment(method.method_id, codes[1])


def test_expired_recovery_links_already_submitted_order(rig, monkeypatch):
    live, clock, cycle, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    original = live.paper.resolve_advice

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic post-order failure")

    monkeypatch.setattr(live.paper, "resolve_advice", fail)
    with pytest.raises(RuntimeError, match="post-order"):
        live.apply_sentiment(method.method_id, code)
    assert len(sentiment_orders(live)) == 1
    monkeypatch.setattr(live.paper, "resolve_advice", original)
    clock[0] = datetime.fromisoformat(cycle["deadline"]) + timedelta(seconds=1)
    report = live.apply_sentiment(method.method_id, code)
    assert report["cycle_status"]["application"]["funds"][code]["status"] == "applied"
    assert len(sentiment_orders(live)) == 1
    state = next(a for a in report["accounts"] if a["account_id"] == "sentiment")
    assert state["advices"][0]["status"] == "submitted"


def test_deadline_rechecked_after_database_write_lock(rig, monkeypatch):
    live, clock, cycle, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    original = live.paper._record_advice_batch_tx

    def crosses_cutoff(*args, **kwargs):
        clock[0] = datetime.fromisoformat(cycle["deadline"]) + timedelta(seconds=1)
        return original(*args, **kwargs)

    monkeypatch.setattr(live.paper, "_record_advice_batch_tx", crosses_cutoff)
    with pytest.raises(ValueError, match="截止"):
        live.apply_sentiment(method.method_id, code)
    assert not sentiment_orders(live)
    state = live.paper.report("sentiment", [])
    assert not state.get("advices", [])
    report = live.apply_sentiment(method.method_id, code)
    assert report["cycle_status"]["application"]["funds"][code]["status"] == "expired"


def test_order_crosses_deadline_marks_expired_without_unrelated_fund_error(rig, monkeypatch):
    live, clock, cycle, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    original = live.paper._submit_order_tx

    def crosses_cutoff(*args, **kwargs):
        clock[0] = datetime.fromisoformat(cycle["deadline"]) + timedelta(seconds=1)
        return original(*args, **kwargs)

    monkeypatch.setattr(live.paper, "_submit_order_tx", crosses_cutoff)
    report = live.apply_sentiment(method.method_id, code)
    assert report["cycle_status"]["application"]["funds"][code]["status"] == "expired"
    assert not sentiment_orders(live)
    account = next(a for a in report["accounts"] if a["account_id"] == "sentiment")
    assert account["advices"][0]["status"] == "blocked"
    assert account["advices"][0]["result"]["reason"] == "deadline_expired"


def test_non_deadline_block_keeps_reason_and_creates_no_order(rig, monkeypatch):
    live, _, _, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)

    def insufficient(*args, **kwargs):
        raise ValueError("insufficient cash")

    monkeypatch.setattr(live.paper, "_submit_order_tx", insufficient)
    report = live.apply_sentiment(method.method_id, code)
    assert report["cycle_status"]["application"]["funds"][code]["status"] == "applied"
    assert not sentiment_orders(live)
    account = next(a for a in report["accounts"] if a["account_id"] == "sentiment")
    assert account["advices"][0]["status"] == "blocked"
    assert account["advices"][0]["result"]["reason"] == "insufficient_cash"


@pytest.mark.parametrize("resolved", [False, True])
def test_conflicting_advice_cannot_be_recovered_after_cutoff(rig, monkeypatch, resolved):
    live, clock, cycle, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    original = live.paper._record_advice_batch_tx

    def interrupted(*args, **kwargs):
        raise RuntimeError("synthetic planned interruption")

    monkeypatch.setattr(live.paper, "_record_advice_batch_tx", interrupted)
    with pytest.raises(RuntimeError):
        live.apply_sentiment(method.method_id, code)
    monkeypatch.setattr(live.paper, "_record_advice_batch_tx", original)
    path = live.root / "applications" / f"{cycle['target_nav_date']}.json"
    intent = json.loads(path.read_bytes())["funds"][code]["intent"]
    conflict = {**intent, "probability": 0.1, "action": "hold"}
    live.paper.record_advice_batch("sentiment", [conflict])
    if resolved:
        live.paper.resolve_advice(
            "sentiment", conflict["request_id"], status="hold", reason="within_threshold"
        )
    before = live.paper.report("sentiment", [])["advices"]
    clock[0] = datetime.fromisoformat(cycle["deadline"]) + timedelta(seconds=1)
    with pytest.raises(ValueError, match="冻结身份"):
        live.apply_sentiment(method.method_id, code)
    assert live.paper.report("sentiment", [])["advices"] == before
    assert not sentiment_orders(live)


def test_applied_report_requires_matching_persisted_advice(rig):
    live, _, _, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    live.apply_sentiment(method.method_id, code)
    with live.paper._connect() as db:
        state = live.paper._load(db, "sentiment")
        state["advices"][0]["intent"]["probability"] = 0.1
        live.paper._save(db, state)
    status = live.write_report(None)["cycle_status"]
    assert status["sentiment_status"] == "unknown"
    assert "冻结身份" in status["error"]


def test_old_partial_manifest_fails_closed(rig):
    live, _, cycle, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    live.apply_sentiment(method.method_id, code)
    path = live.root / "applications" / f"{cycle['target_nav_date']}.json"
    app = json.loads(path.read_bytes())
    del app["funds"][code]["intent"]
    path.write_text(json.dumps(app))
    assert live.write_report(None)["cycle_status"]["sentiment_status"] == "unknown"
    with pytest.raises(ValueError, match="完整冻结建议"):
        live.apply_sentiment(method.method_id, code)


def test_manifest_snapshot_and_prediction_corruption_fail_closed(rig):
    live, _, cycle, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    live.apply_sentiment(method.method_id, code)
    path = live.root / "applications" / f"{cycle['target_nav_date']}.json"
    original = json.loads(path.read_bytes())
    for key in ("snapshot_sha256", "deadline"):
        altered = {**original, key: "invalid"}
        path.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match="冻结身份"):
            live.apply_sentiment(method.method_id, code)
        assert live.write_report(None)["cycle_status"]["sentiment_status"] == "unknown"
    altered = json.loads(json.dumps(original))
    altered["funds"][code]["prediction_id"] = "invalid"
    path.write_text(json.dumps(altered))
    assert live.write_report(None)["cycle_status"]["sentiment_status"] == "unknown"
    assert len(sentiment_orders(live)) == 1


def test_method_and_legacy_conflicts(rig):
    live, _, _, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    live.apply_sentiment(method.method_id, code)
    other = live.ledger.add_method(
        name="another", hypothesis="fixture", files={"method.txt": "other"}
    )
    with pytest.raises(ValueError, match="其它舆情方法"):
        live.apply_sentiment(other.method_id, code)
    with pytest.raises(ValueError):
        live.apply_sentiment(method.method_id)
    assert len(sentiment_orders(live)) == 1


def test_full_application_allows_idempotent_partial_retry(rig):
    live, _, _, method, add = prepare(rig)
    for code in live.funds:
        add(code)
    live.apply_sentiment(method.method_id)
    live.apply_sentiment(method.method_id, next(iter(live.funds)))
    assert len(sentiment_orders(live)) == len(live.funds)


def test_concurrent_request_observes_run_lock(rig, monkeypatch):
    live, _, _, method, add = prepare(rig)
    code = next(iter(live.funds))
    add(code)
    entered, release = Event(), Event()
    original = live._orders

    def controlled(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return original(*args, **kwargs)

    monkeypatch.setattr(live, "_orders", controlled)
    second = LiveSession(
        live.settings, live.root.parents[1], clock=live.clock, fetcher=live.fetcher
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(live.apply_sentiment, method.method_id, code)
        try:
            assert entered.wait(timeout=10)
            with pytest.raises(Timeout):
                second.apply_sentiment(method.method_id, code)
        finally:
            release.set()
        pending.result(timeout=10)
    second.apply_sentiment(method.method_id, code)
    assert len(sentiment_orders(live)) == 1
