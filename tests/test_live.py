"""用固定时钟和合成净值验证实时编排及模拟账户的离线行为。

覆盖预测、订单与错误恢复，核对报告保留账本评分及共同日期、待结算边界；
周期测试检查冻结快照、基线准备与舆情应用状态、失败恢复及固定截止。
报告测试将每条预测的理由和信息截止与账本原记录逐项比较。
行情日期及获取时间取同一最新净值行，即使较旧日期记录的获取时间更晚。
有界候选核验真实周期基线引用、固定步长和支持声明；损坏预测在应用记录及订单前拒绝，
合法候选经过两次应用保持相同订单，另一个已登记基线不能替代本周期基线。
所有调用写入临时目录，不运行真实行情、账户或日程。
"""

import json
from datetime import date, datetime, timedelta
from hashlib import sha256
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from fund_research.live import LiveFund, LiveSession, LiveSettings
from fund_research.models import EvidenceInput, ForecastInput
from fund_research.paper import FundRules


@pytest.fixture
def rig(tmp_path):
    clock = [datetime(2025, 3, 3, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))]
    rules = FundRules(
        calendar="XSHG",
        purchase_fee_rate=0,
        redemption_fee_bands=[{"max_days": None, "fee_rate": 0}],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=2,
    )
    funds = [
        LiveFund(
            code=code,
            name=code,
            user_code=code,
            rules=rules,
            rule_sources=["fixture"],
            assumptions=[],
        )
        for code in ["000001", "000002"]
    ]
    settings = LiveSettings(enabled=True, fund_codes=funds, lookback_dates=3)
    state = {"last": date(2025, 3, 3), "fail": False}

    def fetch(code):
        if state["fail"]:
            raise ValueError("fixture fetch failure")
        days = pd.bdate_range(end=state["last"], periods=25)
        return pd.DataFrame(
            {
                "fund_code": code,
                "nav_date": days,
                "unit_nav": [1 + i * 0.01 for i in range(len(days))],
                "observed_at": clock[0].isoformat(),
                "source": "fixture",
            }
        )

    return LiveSession(settings, tmp_path, clock=lambda: clock[0], fetcher=fetch), clock, state


def test_cycle_refresh_and_error_recovery(rig):
    live, clock, state = rig
    report = live.cycle()
    assert len(report["forecasts"]) == 2
    originals = live.ledger.records("predictions")
    assert [(x["rationale"], x["information_cutoff"]) for x in report["forecasts"]] == [
        (x["rationale"], x["information_cutoff"]) for x in originals
    ]
    assert all(f["method"] == "pooled_recent_up_frequency" for f in report["forecasts"])
    first_score = next(iter(report["prediction_scores"]["groups"].values()))
    assert first_score["pending"] == 2 and first_score["settled"] == 0
    assert first_score["brier_score"] is None
    accounts = {a["account_id"]: a for a in report["accounts"]}
    assert len(accounts["frequency"]["orders"]) == len(accounts["buy_hold"]["orders"]) == 2
    assert not accounts["sentiment"]["orders"]
    repeated = live.cycle()
    assert (
        len(next(a for a in repeated["accounts"] if a["account_id"] == "frequency")["orders"]) == 2
    )
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    updated = live.refresh()
    assert all(f["status"] == "settled" for f in updated["forecasts"])
    assert updated["generated_at"] == clock[0].isoformat()
    score = next(iter(updated["prediction_scores"]["groups"].values()))
    assert (score["settled"], score["target_dates"], score["pending"]) == (2, 1, 0)
    assert updated["prediction_scores"]["weighting"] == "equal_target_date"
    assert set(updated["prediction_scores"]["method_names"].values()) == {
        "pooled_recent_up_frequency"
    }
    assert all(
        o["status"] in ("executed", "confirmed")
        for a in updated["accounts"]
        if a["account_id"] == "buy_hold"
        for o in a["orders"]
    )
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 5)
    confirmed = live.refresh()
    buy_hold = next(a for a in confirmed["accounts"] if a["account_id"] == "buy_hold")
    assert all(o["status"] == "confirmed" for o in buy_hold["orders"])
    position = buy_hold["positions"][0]
    live.paper.submit_order(
        account_id="buy_hold",
        request_id="sell-fixture",
        fund_code=position["fund_code"],
        side="sell",
        execution_date=date(2025, 3, 6),
        rules=live.funds[position["fund_code"]].rules,
        units=position["available_units_exact"],
    )
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 6)
    executed = live.refresh()
    assert (
        next(
            o
            for a in executed["accounts"]
            if a["account_id"] == "buy_hold"
            for o in a["orders"]
            if o["side"] == "sell"
        )["status"]
        == "executed"
    )
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 7)
    awaiting = live.refresh()
    assert (
        next(
            o
            for a in awaiting["accounts"]
            if a["account_id"] == "buy_hold"
            for o in a["orders"]
            if o["side"] == "sell"
        )["status"]
        == "awaiting_payment"
    )
    clock[0] += timedelta(days=3)
    state["last"] = date(2025, 3, 10)
    updated = live.refresh()
    assert (
        next(
            o
            for a in updated["accounts"]
            if a["account_id"] == "buy_hold"
            for o in a["orders"]
            if o["side"] == "sell"
        )["status"]
        == "paid"
    )
    latest_before_failure = (live.root / "market-latest.json").read_bytes()
    state["fail"] = True
    with pytest.raises(ValueError, match="不完整"):
        live.refresh()
    saved = json.loads((live.root / "report.json").read_text())
    assert saved["status"] == "data_error"
    assert (live.root / "market-latest.json").read_bytes() == latest_before_failure
    assert {row["fund_code"] for row in saved["market_data"]} == set(live.funds)
    assert all(
        row["status"] == "failed" and row["latest_nav_date"] is None for row in saved["market_data"]
    )
    assert any("fixture fetch failure" in x for x in saved["warnings"])
    assert saved["prediction_scores"] == updated["prediction_scores"]


def test_market_observed_time_belongs_to_latest_nav(rig):
    from fund_research.ledger import validate_history

    live, clock, _ = rig
    live.initialize()
    raw = pd.DataFrame(
        [
            {
                "fund_code": "000001",
                "nav_date": "2025-02-28",
                "unit_nav": 1,
                "observed_at": "2025-03-03T12:00:00+08:00",
                "source": "fixture",
            },
            {
                "fund_code": "000001",
                "nav_date": "2025-03-03",
                "unit_nav": 1.1,
                "observed_at": "2025-03-03T10:00:00+08:00",
                "source": "fixture",
            },
        ]
    )
    report = live.write_report(validate_history(raw, clock[0]))
    row = report["market_data"][0]
    assert row["latest_nav_date"] == "2025-03-03"
    assert pd.Timestamp(row["observed_at"]) == pd.Timestamp("2025-03-03T10:00:00+08:00")


def test_stale_and_windows(rig):
    live, clock, state = rig
    state["last"] = date(2025, 2, 28)
    with pytest.raises(ValueError, match="最新净值"):
        live.cycle()
    report = json.loads((live.root / "report.json").read_text())
    assert report["status"] == "data_error"
    assert not report["forecasts"]
    assert all(not a["orders"] for a in report["accounts"])
    clock[0] = clock[0].replace(hour=20, minute=29)
    with pytest.raises(ValueError, match="尚未"):
        live.cycle()
    clock[0] = clock[0].replace(hour=20, minute=46)
    with pytest.raises(ValueError, match="超过"):
        live.cycle()
    state["last"] = date(2025, 3, 3)
    live.cycle(bootstrap=True)
    clock[0] += timedelta(days=1)
    with pytest.raises(ValueError, match="超过"):
        live.cycle(bootstrap=True)


@pytest.mark.parametrize(
    "fault",
    [None, "probability", "step", "support", "missing", "other_fund", "other_cycle_baseline"],
)
def test_explicit_context_policy_checked_before_application(rig, fault):
    from pathlib import Path

    from fund_research.context_adjustment import adjusted_probability, read_policy
    from fund_research.models import Forecast

    live, clock, _ = rig
    live.cycle()
    path, _ = live._history()
    baselines = [Forecast.model_validate(row) for row in live.ledger.records("predictions")]
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/context-policy",
            content="合成条件观点",
            observed_at=clock[0],
            query="synthetic",
            related_funds=list(live.funds),
        )
    )
    method = live.ledger.add_method(
        name="explicit bounded candidate",
        hypothesis="synthetic",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )
    policy = read_policy(method)
    references = baselines.copy()
    if fault == "other_cycle_baseline":
        other = live.ledger.add_method(
            name="pooled_recent_up_frequency",
            hypothesis="another registered baseline",
            files=next(
                method["files"]
                for method in live.ledger.records("methods")
                if method["method_id"] == baselines[0].method_id
            ),
        )
        base_request = baselines[0].model_dump(include=set(ForecastInput.model_fields))
        base_request["method_id"] = other.method_id
        references[0] = live.ledger.add_forecast(
            ForecastInput.model_validate(base_request), snapshot=path
        )
    for baseline, reference in zip(baselines, references, strict=True):
        request = baseline.model_dump(include=set(ForecastInput.model_fields))
        request.update(
            method_id=method.method_id,
            evidence_ids=[evidence.evidence_id],
            p_up=adjusted_probability(baseline.p_up, -0.1, policy),
            information_cutoff=clock[0],
            rationale="合成方向支持；按固定策略调整",
            context_adjustment={
                "baseline_prediction_id": reference.prediction_id,
                "delta": -0.1,
                "support": "directional",
            },
        )
        live.ledger.add_forecast(ForecastInput.model_validate(request), snapshot=path)

    records = live.ledger.records("predictions")
    if fault in {"probability", "step", "support", "missing", "other_fund"}:
        row = next(item for item in records if item["method_id"] == method.method_id)
        if fault == "probability":
            row["p_up"] = 0.8
        elif fault == "step":
            row["context_adjustment"]["delta"] = -0.2
        elif fault == "support":
            row["context_adjustment"]["support"] = "insufficient"
        elif fault == "missing":
            row.pop("context_adjustment")
        elif fault == "other_fund":
            row["context_adjustment"]["baseline_prediction_id"] = baselines[1].prediction_id
        (live.ledger.root / "predictions.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in records)
        )
    if fault is not None:
        before = (live.ledger.root / "predictions.jsonl").read_bytes()
        with pytest.raises(ValueError):
            live.apply_sentiment(method.method_id)
        assert not (live.root / "applications" / "2025-03-04.json").exists()
        assert not live.paper.report("sentiment", [])["orders"]
        assert (live.ledger.root / "predictions.jsonl").read_bytes() == before
    else:
        report = live.apply_sentiment(method.method_id)
        orders = next(a for a in report["accounts"] if a["account_id"] == "sentiment")["orders"]
        assert len(orders) == 2
        assert report["cycle_status"]["sentiment_status"] == "applied"
        again = live.apply_sentiment(method.method_id)
        assert (
            next(a for a in again["accounts"] if a["account_id"] == "sentiment")["orders"] == orders
        )


def test_sentiment_application_identity(rig, monkeypatch):
    live, clock, _ = rig
    live.cycle()
    cycle_path = live.root / "cycle-latest.json"
    frozen = cycle_path.read_bytes()
    assert (
        json.loads((live.root / "report.json").read_text())["cycle_status"]["sentiment_status"]
        == "awaiting_codex_forecasts"
    )
    path, _ = live._history()
    deadline = datetime.fromisoformat(
        json.loads((live.root / "cycle-latest.json").read_text())["deadline"]
    )
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/fixture",
            content="合成测试观点",
            observed_at=clock[0],
            query="fixture",
            related_funds=list(live.funds),
        )
    )

    def create_method(name, snapshot=path):
        method = live.ledger.add_method(name=name, hypothesis="fixture", files={"method.txt": name})
        for code in live.funds:
            live.ledger.add_forecast(
                ForecastInput(
                    fund_code=code,
                    base_nav_date=date(2025, 3, 3),
                    target_nav_date=date(2025, 3, 4),
                    information_cutoff=clock[0],
                    deadline=deadline,
                    p_up=0.8,
                    method_id=method.method_id,
                    evidence_ids=[evidence.evidence_id],
                    data_snapshot_sha256=sha256(snapshot.read_bytes()).hexdigest(),
                    rationale="合成测试观点",
                ),
                snapshot=snapshot,
            )
        return method.method_id

    alternate = live.root / "alternate.csv"
    frame = pd.read_csv(path, dtype={"fund_code": str})
    frame["unit_nav"] *= 2
    frame.to_csv(alternate, index=False)
    mismatched = create_method("different market snapshot", alternate)
    with pytest.raises(ValueError, match="本轮基线冻结的行情快照"):
        live.apply_sentiment(mismatched)
    assert not (live.root / "applications" / "2025-03-04.json").exists()
    assert not live.paper.report("sentiment", [])["orders"]

    first = create_method("sentiment fixture")
    original_orders = live._orders

    def fail_after_one(account, predictions, history, target, deadline):
        if account == "sentiment":
            original = live.paper.submit_order
            calls = 0

            def submit(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("synthetic order failure")
                return original(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(live.paper, "submit_order", submit)
                return original_orders(account, predictions, history, target, deadline)
        return original_orders(account, predictions, history, target, deadline)

    monkeypatch.setattr(live, "_orders", fail_after_one)
    with pytest.raises(RuntimeError, match="synthetic order failure"):
        live.apply_sentiment(first)
    failure_report = json.loads((live.root / "report.json").read_text())
    assert failure_report["status"] == "data_error"
    assert failure_report["cycle_status"]["sentiment_status"] == "planned"
    assert len(live.paper.report("sentiment", [])["orders"]) == 1
    monkeypatch.setattr(live, "_orders", original_orders)
    from fund_research import live as live_module

    original_atomic = live_module.atomic_json

    def fail_summary(path, value):
        if path == live.root / "sentiment-latest.json":
            raise RuntimeError("synthetic summary failure")
        return original_atomic(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(live_module, "atomic_json", fail_summary)
        with pytest.raises(RuntimeError, match="synthetic summary failure"):
            live.apply_sentiment(first)
    failure_report = json.loads((live.root / "report.json").read_text())
    assert failure_report["status"] == "data_error"
    assert failure_report["cycle_status"]["sentiment_status"] == "applied"
    with monkeypatch.context() as patch:
        patch.setattr(live_module, "atomic_json", fail_summary)
        patch.setattr(
            live,
            "write_report",
            lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("report")),
        )
        with pytest.raises(RuntimeError, match="synthetic summary failure"):
            live.apply_sentiment(first)
    with monkeypatch.context() as patch:
        patch.setattr(
            live, "_history", lambda: (_ for _ in ()).throw(ValueError("latest unavailable"))
        )
        report = live.apply_sentiment(first)
    assert report["cycle_status"]["sentiment_status"] == "applied"
    assert report["cycle_status"]["application"]["method_id"] == first
    assert len(next(a for a in report["accounts"] if a["account_id"] == "sentiment")["orders"]) == 2
    assert (
        len(
            next(
                a for a in live.apply_sentiment(first)["accounts"] if a["account_id"] == "sentiment"
            )["orders"]
        )
        == 2
    )
    second = create_method("another fixture")
    with pytest.raises(ValueError, match="其它舆情方法"):
        live.apply_sentiment(second)
    monkeypatch.setattr(live, "fetcher", lambda code: pytest.fail("重复周期不能重新取数"))
    assert live.cycle()["cycle_status"]["sentiment_status"] == "applied"
    assert cycle_path.read_bytes() == frozen
    app = live.root / "applications" / "2025-03-04.json"
    saved = app.read_bytes()
    app.write_text("{broken")
    status = live.write_report(None)["cycle_status"]
    assert status["sentiment_status"] == "unknown" and status["error"]
    app.write_bytes(saved)
    changed = json.loads(saved)
    changed["prediction_ids"][0] = "unknown"
    app.write_text(json.dumps(changed))
    assert live.write_report(None)["cycle_status"]["sentiment_status"] == "unknown"
    changed["prediction_ids"] = [changed["prediction_ids"][1]] * 2
    app.write_text(json.dumps(changed))
    assert live.write_report(None)["cycle_status"]["error"]
    app.write_bytes(saved)
    app.write_text(json.dumps({**json.loads(saved), "status": "planned"}))
    clock[0] = clock[0].replace(hour=20, minute=46)
    with pytest.raises(ValueError, match="超过"):
        live.apply_sentiment(first)
    assert live.write_report(None)["cycle_status"]["sentiment_status"] == "planned"


def test_cycle_preparation_failure_reuses_frozen_context(rig, monkeypatch):
    live, clock, _ = rig
    original = live._orders
    calls = []

    def fail_buy_hold(account, predictions, history, target, deadline):
        calls.append(account)
        if account == "buy_hold":
            raise RuntimeError("synthetic baseline failure")
        return original(account, predictions, history, target, deadline)

    monkeypatch.setattr(live, "_orders", fail_buy_hold)
    with pytest.raises(RuntimeError, match="synthetic baseline failure"):
        live.cycle()
    cycle_path = live.root / "cycle-latest.json"
    before = json.loads(cycle_path.read_text())
    assert before["baseline_status"] == "preparing"
    assert live.write_report(None)["cycle_status"]["sentiment_status"] == "baseline_preparing"
    with pytest.raises(ValueError, match="尚未准备"):
        live.apply_sentiment("missing")
    assert len(live.paper.report("frequency", [])["orders"]) == 2
    monkeypatch.setattr(live, "_orders", original)
    monkeypatch.setattr(live, "fetcher", lambda code: pytest.fail("恢复不能重新取数"))
    result = live.cycle()
    after = json.loads(cycle_path.read_text())
    assert after == {**before, "baseline_status": "ready"}
    assert result["cycle_status"]["baseline_status"] == "ready"
    assert len(live.paper.report("frequency", [])["orders"]) == 2
    assert len(live.paper.report("buy_hold", [])["orders"]) == 2
    assert calls == ["frequency", "buy_hold"]


def test_existing_cycle_conflict_and_legacy_status(rig, monkeypatch):
    live, _, _ = rig
    live.cycle()
    cycle_path = live.root / "cycle-latest.json"
    original = json.loads(cycle_path.read_text())
    legacy = {
        k: v
        for k, v in original.items()
        if k not in ("baseline_status", "snapshot_sha256", "information_cutoff", "registry")
    }
    cycle_path.write_text(json.dumps(legacy))
    # 已登记的目标日被删除标记时不能冒充旧周期。
    status = live.write_report(None)["cycle_status"]
    assert status["sentiment_status"] == "unknown" and status["error"]
    # 临时账本中构造真实的旧版形态：没有周期登记事件。
    for name in (
        "forward_cycle_contexts.jsonl",
        "forward_cycle_context_receipts.jsonl",
        "forward_cycle_context_proofs.jsonl",
    ):
        (live.ledger.root / name).unlink()
    assert live.write_report(None)["cycle_status"]["sentiment_status"] == "awaiting_codex_forecasts"
    assert live.cycle()["cycle_status"]["baseline_status"] == "ready"
    bad = {**original, "base_nav_date": "2025-02-28"}
    cycle_path.write_text(json.dumps(bad))
    status = live.write_report(None)["cycle_status"]
    assert status["sentiment_status"] == "unknown" and status["error"]
    monkeypatch.setattr(live, "fetcher", lambda code: pytest.fail("冲突不能取数"))
    with pytest.raises(ValueError, match="上下文冲突"):
        live.cycle()
    assert json.loads(cycle_path.read_text()) == bad


def test_preparing_cycle_cannot_resume_after_deadline(rig, monkeypatch):
    live, clock, _ = rig
    monkeypatch.setattr(live, "_orders", lambda *args: (_ for _ in ()).throw(RuntimeError("fail")))
    with pytest.raises(RuntimeError):
        live.cycle()
    clock[0] = clock[0].replace(hour=20, minute=46)
    with pytest.raises(ValueError, match="超过"):
        live.cycle()
    assert (
        json.loads((live.root / "cycle-latest.json").read_text())["baseline_status"] == "preparing"
    )


def test_insufficient_history_does_not_freeze_cycle(rig, monkeypatch):
    live, _, _ = rig
    fetch = live.fetcher
    monkeypatch.setattr(live, "fetcher", lambda code: fetch(code).tail(4))
    with pytest.raises(ValueError, match="不足"):
        live.cycle()
    assert not (live.root / "cycle-latest.json").exists()
    monkeypatch.setattr(live, "fetcher", fetch)
    assert live.cycle()["cycle_status"]["baseline_status"] == "ready"


def test_partial_baseline_conflict_is_rejected_before_append(rig, monkeypatch):
    live, _, _ = rig
    original = live.ledger.add_forecast
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("partial baseline")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(live.ledger, "add_forecast", fail_second)
        with pytest.raises(RuntimeError, match="partial baseline"):
            live.cycle()
    cycle_path = live.root / "cycle-latest.json"
    cycle = json.loads(cycle_path.read_text())
    cycle["information_cutoff"] = (
        datetime.fromisoformat(cycle["information_cutoff"]) - timedelta(seconds=1)
    ).isoformat()
    cycle_path.write_text(json.dumps(cycle))
    before = live.ledger.records("predictions")
    with pytest.raises(ValueError, match="周期登记身份与清单不一致"):
        live.cycle()
    assert live.ledger.records("predictions") == before
    assert not live.paper.report("frequency", [])["orders"]


def test_deadline_checked_between_orders(rig, monkeypatch):
    live, clock, _ = rig
    original = live.paper.submit_order

    def advance_after_order(*args, **kwargs):
        result = original(*args, **kwargs)
        clock[0] = clock[0].replace(hour=20, minute=46)
        return result

    monkeypatch.setattr(live.paper, "submit_order", advance_after_order)
    with pytest.raises(ValueError, match="超过"):
        live.cycle()
    assert len(live.paper.report("frequency", [])["orders"]) == 1
    assert (
        json.loads((live.root / "cycle-latest.json").read_text())["baseline_status"] == "preparing"
    )


def test_deadline_checked_after_paper_report(rig, monkeypatch):
    live, clock, _ = rig
    original = live.paper.report
    calls = 0

    def slow_report(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        if calls == 2:
            clock[0] = clock[0].replace(hour=20, minute=46)
        return result

    monkeypatch.setattr(live.paper, "report", slow_report)
    with pytest.raises(ValueError, match="超过"):
        live.cycle()
    assert not original("frequency", [])["orders"]


def test_expired_preparing_cycle_archived_and_next_cycle_runs(rig, monkeypatch):
    live, clock, state = rig
    with monkeypatch.context() as patch:
        patch.setattr(live, "_orders", lambda *args: (_ for _ in ()).throw(RuntimeError("fail")))
        with pytest.raises(RuntimeError):
            live.cycle()
    cycle_path = live.root / "cycle-latest.json"
    old = cycle_path.read_bytes()
    predictions = live.ledger.records("predictions")
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    report = live.cycle()
    archive = live.root / "cycles" / "2025-03-04.json"
    assert archive.read_bytes() == old
    cycle = json.loads(cycle_path.read_text())
    assert cycle["previous_incomplete"]["sha256"] == sha256(old).hexdigest()
    assert cycle["previous_incomplete"]["reason"] == "baseline_preparation_expired"
    assert report["cycle_status"]["target_nav_date"] == "2025-03-05"
    assert live.ledger.records("predictions")[: len(predictions)] == predictions
    assert all(
        o["execution_date"] != "2025-03-04" for o in live.paper.report("frequency", [])["orders"]
    )


def test_deadline_checked_inside_forecast_append(rig, monkeypatch):
    live, clock, _ = rig
    original = live.ledger.add_forecast
    calls = 0

    def advance_before_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            clock[0] = clock[0].replace(hour=20, minute=46)
        return original(*args, **kwargs)

    monkeypatch.setattr(live.ledger, "add_forecast", advance_before_second)
    with pytest.raises(ValueError, match="超过"):
        live.cycle()
    assert len(live.ledger.records("predictions")) == 1
    assert not live.paper.report("frequency", [])["orders"]
    assert (
        json.loads((live.root / "cycle-latest.json").read_text())["baseline_status"] == "preparing"
    )


def test_expired_cycle_archive_conflict_blocks_fetch(rig, monkeypatch):
    live, clock, state = rig
    with monkeypatch.context() as patch:
        patch.setattr(live, "_orders", lambda *args: (_ for _ in ()).throw(RuntimeError("fail")))
        with pytest.raises(RuntimeError):
            live.cycle()
    old = (live.root / "cycle-latest.json").read_bytes()
    archive = live.root / "cycles" / "2025-03-04.json"
    archive.parent.mkdir()
    archive.write_text("conflict")
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    monkeypatch.setattr(live, "fetcher", lambda code: pytest.fail("归档冲突不能取数"))
    with pytest.raises(ValueError, match="归档"):
        live.cycle()
    assert (live.root / "cycle-latest.json").read_bytes() == old


def test_cycle_report_failure_preserves_original_error(rig, monkeypatch):
    live, _, state = rig
    state["fail"] = True
    monkeypatch.setattr(
        live, "write_report", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("report"))
    )
    with pytest.raises(ValueError, match="fixture fetch failure"):
        live.cycle()


def test_closed_day_and_fetch_over_deadline_do_not_trade(rig):
    live, clock, state = rig
    clock[0] = clock[0].replace(day=8)
    state["last"] = date(2025, 3, 7)
    with pytest.raises(ValueError, match="非共同基金开放日"):
        live.cycle()
    assert not live.ledger.records("predictions")
    clock[0] = clock[0].replace(day=3)
    state["last"] = date(2025, 3, 3)
    original = live.fetcher

    def slow_fetch(code):
        clock[0] += timedelta(minutes=10)
        return original(code)

    live.fetcher = slow_fetch
    with pytest.raises(ValueError, match="取数完成时已超过"):
        live.cycle()
    report = json.loads((live.root / "report.json").read_text())
    assert report["status"] == "data_error"
    assert not live.ledger.records("predictions")
    assert all(not a["orders"] for a in report["accounts"])
