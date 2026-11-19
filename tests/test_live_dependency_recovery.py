"""用临时账本检验订单应用的证据依赖和部分提交恢复。

复用实时编排合成 fixture，以固定时钟登记双基金快照与候选预测；
仅在临时目录注入依赖损坏和第二笔提交故障，检查订单身份及应用恢复。
"""

import json
from pathlib import Path

import pytest
from live_proof_fixtures import add_proven_forecast
from test_live import rig as rig

import fund_research.sentiment as sentiment
from fund_research.context_adjustment import adjusted_probability, read_policy
from fund_research.models import EvidenceInput, Forecast, ForecastInput
from fund_research.sentiment import AnnotationInput, SnapshotInput


@pytest.fixture
def candidate(rig):
    live, clock, _ = rig
    live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    path, _ = live._history()
    baselines = [Forecast.model_validate(x) for x in live.ledger.records("predictions")]
    evidence = live.ledger.add_evidence(
        EvidenceInput(
            url="https://example.org",
            content="合成条件观点",
            query="合成",
            observed_at=clock[0],
            related_funds=list(live.funds),
        )
    )
    annotation_method = live.ledger.add_method(
        name="annotation", hypothesis="合成", files={"rubric": "合成"}
    )
    feature_method = live.ledger.add_method(
        name="feature",
        hypothesis="合成",
        files={"sentiment.py": Path(sentiment.__file__).read_text()},
    )
    method = live.ledger.add_method(
        name="candidate",
        hypothesis="合成",
        files={
            "context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )
    policy = read_policy(method)
    for baseline in baselines:
        annotation = live.ledger.add_annotation(
            AnnotationInput(
                evidence_id=evidence.evidence_id,
                fund_code=baseline.fund_code,
                method_id=annotation_method.method_id,
                polarity=1,
                panic_level=0,
                relevance=1,
                rationale="合成",
                contexts=[{"quote": "合成条件观点"}],
            )
        )
        snap = live.ledger.build_sentiment(
            SnapshotInput(
                annotation_ids=[annotation.annotation_id],
                fund_code=baseline.fund_code,
                base_nav_date=baseline.base_nav_date,
                cutoff_at=clock[0],
                annotation_method_id=annotation_method.method_id,
                feature_method_id=feature_method.method_id,
            )
        )
        request = baseline.model_dump(include=set(ForecastInput.model_fields))
        request.update(
            method_id=method.method_id,
            evidence_ids=[evidence.evidence_id],
            sentiment_snapshot_ids=[snap["snapshot_id"]],
            p_up=adjusted_probability(baseline.p_up, 0, policy),
            information_cutoff=clock[0],
            rationale="合成",
            context_adjustment={
                "baseline_prediction_id": baseline.prediction_id,
                "delta": 0,
                "support": "directional",
            },
        )
        add_proven_forecast(live, clock, cycle, request)
    return live, method, feature_method


def orders(live):
    return live.paper.report("sentiment", [])["orders"]


def corrupt(live, feature_method, kind):
    filename = {
        "csv": "sentiment_snapshots",
        "evidence": "evidence",
        "quote": "annotations",
        "method": "methods",
    }[kind]
    path = live.ledger.root / (filename + ".jsonl")
    original = path.read_bytes()
    rows = [json.loads(line) for line in original.splitlines()]
    if kind == "csv":
        rows[0]["result"]["csv"] += "损坏"
    elif kind == "evidence":
        rows = []
    elif kind == "quote":
        rows[0]["contexts"][0]["quote"] = "不存在的引用"
    else:
        row = next(x for x in rows if x["method_id"] == feature_method.method_id)
        row["files"]["sentiment.py"] += "损坏"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    return path, original


@pytest.mark.parametrize("state", ["new", "planned"])
@pytest.mark.parametrize("damage", ["csv", "evidence", "quote", "method"])
def test_dependency_damage_blocks_new_and_partial_application(
    candidate, monkeypatch, state, damage
):
    live, method, feature_method = candidate
    application = live.root / "applications" / "2025-03-04.json"
    if state == "planned":
        submit = live.paper._submit_order_tx
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("合成第二笔失败")
            return submit(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(live.paper, "_submit_order_tx", fail_second)
            with pytest.raises(RuntimeError, match="第二笔失败"):
                live.apply_sentiment(method.method_id)
        assert len(orders(live)) == 1
        assert json.loads(application.read_text())["funds"]["000002"]["status"] == "planned"
    previous_orders = orders(live)
    previous_application = application.read_bytes() if application.exists() else None
    path, original = corrupt(live, feature_method, damage)
    with pytest.raises(ValueError):
        live.apply_sentiment(method.method_id)
    current_orders = orders(live)
    assert all(order in current_orders for order in previous_orders)
    assert [order for order in current_orders if order["fund_code"] == "000001"] == [
        order for order in previous_orders if order["fund_code"] == "000001"
    ]
    current_application = json.loads(application.read_bytes()) if application.exists() else None
    previous_fund = (
        json.loads(previous_application)["funds"].get("000001") if previous_application else None
    )
    current_fund = current_application["funds"].get("000001") if current_application else None
    assert current_fund == previous_fund
    path.write_bytes(original)
    live.apply_sentiment(method.method_id)
    recovered = orders(live)
    assert len(recovered) == 2
    assert all(order in recovered for order in previous_orders)
    assert all(
        item["status"] == "applied"
        for item in json.loads(application.read_text())["funds"].values()
    )
    live.apply_sentiment(method.method_id)
    assert orders(live) == recovered


def test_applied_retry_preserves_results_with_damaged_dependency(candidate):
    live, method, feature_method = candidate
    live.apply_sentiment(method.method_id)
    before = orders(live)
    assert len(before) == 2
    corrupt(live, feature_method, "csv")
    with pytest.raises(ValueError):
        live.apply_sentiment(method.method_id)
    assert orders(live) == before
