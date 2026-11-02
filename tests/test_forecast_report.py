"""离线验证登记预测到成功／失败案例报告的交接。

合成 fixture 使用真实 Ledger 登记、结算及更正，覆盖日期等权、多方法、迟到、
回放、零收益和两种待结算状态。CLI 测试复用 Typer CliRunner，禁止模型拟合。
报告保留原始依据与重复来源引用，读取前后核对账本和快照字节；不访问网络或真实数据。
额外验证真实登记／结算生成的报告能直接交给 forecast_comparison 比较共同案例。
"""

import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, ForecastInput

CONFIG = Path(__file__).resolve().parents[1] / "config/project.toml"


def _bytes(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def sample(tmp_path):
    clock = [datetime(2020, 1, 6, 12, tzinfo=timezone.utc)]
    store = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    methods = [
        store.add_method(name=name, hypothesis="合成验证", files={"method.md": name})
        for name in ("first", "second")
    ]
    evidence = [
        store.add_evidence(
            EvidenceInput(
                url="https://example.com/repeated",
                query="合成来源",
                content="合成重复表达",
                observed_at=clock[0],
            )
        )
        for _ in range(2)
    ]
    history = pd.DataFrame(
        [
            dict(
                fund_code=f"{fund:06d}",
                nav_date="2020-01-06",
                unit_nav=1.0,
                observed_at=clock[0].isoformat(),
                source="synthetic",
            )
            for fund in range(1, 7)
        ]
    )
    nav = tmp_path / "nav.csv"
    history.to_csv(nav, index=False)
    cutoff = clock[0]
    forecasts = {}
    # 同一方法：首日两个已结算案例，次日一个，故简单逐行均值不等于日期等权评分。
    for name, fund, base, target, probability, method, mode, late in (
        ("correct", 1, "2020-01-06", "2020-01-07", 0.8, 0, "forward", False),
        ("incorrect", 2, "2020-01-06", "2020-01-07", 0.8, 0, "forward", False),
        ("zero", 1, "2020-01-07", "2020-01-08", 0.5, 0, "forward", False),
        ("no_outcome", 3, "2020-01-06", "2020-01-07", 0.2, 1, "forward", False),
        ("pending", 4, "2020-01-06", "2020-01-07", 0.2, 0, "forward", False),
        ("replay", 5, "2020-01-06", "2020-01-07", 0.8, 0, "replay", False),
        ("late", 6, "2020-01-06", "2020-01-07", 0.8, 0, "forward", True),
    ):
        clock[0] = cutoff + timedelta(minutes=2 if late else 0)
        forecasts[name] = store.add_forecast(
            ForecastInput(
                fund_code=f"{fund:06d}",
                base_nav_date=base,
                target_nav_date=target,
                information_cutoff=cutoff,
                deadline=cutoff + timedelta(minutes=1),
                p_up=probability,
                predicted_return=0.02 if name == "correct" else None,
                method_id=methods[method].method_id,
                evidence_ids=[item.evidence_id for item in evidence],
                data_snapshot_sha256=sha256(nav.read_bytes()).hexdigest(),
                rationale=f"预测时的合成依据：{name}",
                mode=mode,
            ),
            snapshot=nav,
        )
    clock[0] = datetime(2020, 1, 9, 12, tzinfo=timezone.utc)
    later = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    dict(
                        fund_code=f"{fund:06d}",
                        nav_date=day,
                        unit_nav=value,
                        observed_at=clock[0].isoformat(),
                        source="synthetic-later",
                    )
                    for fund, day, value in (
                        (1, "2020-01-07", 1.1),
                        (1, "2020-01-08", 1.1),
                        (2, "2020-01-07", 0.9),
                        (5, "2020-01-07", 1.1),
                        (6, "2020-01-07", 0.9),
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    for name, prediction in forecasts.items():
        if name != "no_outcome":
            store.settle(prediction.prediction_id, later)
    return store, clock, forecasts, later


def test_report_preserves_cases_and_date_weighted_scores_without_writes(sample):
    store, _, forecasts, _ = sample
    before = _bytes(store.root)
    report = store.forecast_report(expected_count=5)
    cases = {item["forecast"]["prediction_id"]: item for item in report["cases"]}
    assert len(cases) == 7
    for name, prediction in forecasts.items():
        item = cases[prediction.prediction_id]
        assert item["forecast"] == prediction.model_dump(mode="json")
        assert len(item["forecast"]["evidence_ids"]) == 2
        assert item["feedback_status"] == (
            "pending"
            if name in {"no_outcome", "pending"}
            else "correct"
            if name in {"correct", "replay"}
            else "incorrect"
        )
        if item["feedback_status"] == "pending":
            assert all(item[key] is None for key in ("y_up", "correct", "per_case_brier"))
    assert cases[forecasts["no_outcome"].prediction_id]["latest_outcome"] is None
    assert cases[forecasts["pending"].prediction_id]["latest_outcome"]["status"] == "pending"
    positive = cases[forecasts["correct"].prediction_id]
    assert positive["per_case_brier"] == pytest.approx(0.04)
    assert positive["absolute_return_error"] == pytest.approx(0.08)
    zero = cases[forecasts["zero"].prediction_id]
    assert zero["y_up"] == 0 and zero["predicted_direction"] == "up"
    assert zero["per_case_brier"] == 0.25
    assert report["score"] == store.score(expected_count=5)
    group = report["score"]["groups"][positive["group"]]
    assert group["brier_score"] == pytest.approx((0.34 + 0.25) / 2)
    assert group["direction_accuracy"] == 0.25
    assert group["issued"] == 4 and group["pending"] == 1
    assert cases[forecasts["late"].prediction_id]["group"].startswith("forward_late/")
    assert cases[forecasts["replay"].prediction_id]["group"].startswith("replay/")
    assert _bytes(store.root) == before
    json.dumps(report, allow_nan=False)


def test_correction_changes_new_feedback_and_preserves_original_prediction(sample):
    store, clock, forecasts, later = sample
    prediction = forecasts["correct"]
    first = store.forecast_report()
    old = next(
        x for x in first["cases"] if x["forecast"]["prediction_id"] == prediction.prediction_id
    )
    prediction_bytes = (store.root / "predictions.jsonl").read_bytes()
    outcome_bytes = (store.root / "outcomes.jsonl").read_bytes()
    changed = later.copy()
    changed.loc[
        (changed.fund_code == "000001") & (changed.nav_date == "2020-01-07"), "unit_nav"
    ] = 0.9
    clock[0] += timedelta(days=1)
    correction = store.settle(prediction.prediction_id, changed, events_checked=True)
    before_report = _bytes(store.root)
    new_report = store.forecast_report()
    new = next(
        x for x in new_report["cases"] if x["forecast"]["prediction_id"] == prediction.prediction_id
    )
    assert old["feedback_status"] == "correct" and new["feedback_status"] == "incorrect"
    assert new["per_case_brier"] == pytest.approx(0.64)
    assert new["latest_outcome"]["outcome_id"] == correction.outcome_id
    assert new["latest_outcome"]["previous_outcome_id"] == old["latest_outcome"]["outcome_id"]
    assert new["latest_outcome"]["event_status"] == "checked"
    assert new["forecast"] == old["forecast"]
    assert (store.root / "predictions.jsonl").read_bytes() == prediction_bytes
    assert (store.root / "outcomes.jsonl").read_bytes().startswith(outcome_bytes)
    assert _bytes(store.root) == before_report


def test_cli_report_reuses_ledger_without_training(sample, monkeypatch):
    store, *_ = sample
    before = _bytes(store.root)

    def forbidden(*args, **kwargs):
        raise AssertionError("forecast-report must not train or predict")

    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", forbidden)
    monkeypatch.setattr("sklearn.pipeline.Pipeline.predict_proba", forbidden)
    result = CliRunner().invoke(
        app, ["--config", str(CONFIG), "--data-dir", str(store.root), "forecast-report"]
    )
    assert result.exit_code == 0, result.output
    actual, expected = json.loads(result.stdout), store.forecast_report()
    actual.pop("generated_at")
    expected.pop("generated_at")
    assert actual == expected
    assert _bytes(store.root) == before


def test_empty_report_and_invalid_expected_count(tmp_path):
    store = Ledger(tmp_path / "empty")
    report = store.forecast_report()
    assert report["cases"] == [] and report["score"]["groups"] == {}
    assert report["score"]["forecast_coverage"] is None
    with pytest.raises(ValueError, match="计划预测数量"):
        store.forecast_report(expected_count=0)


def test_registered_report_to_method_comparison(sample):
    from fund_research.forecast_comparison import compare_forecast_cases

    store, clock, forecasts, later = sample
    candidate = forecasts["correct"]
    reference_method = forecasts["no_outcome"].method_id
    values = candidate.model_dump(include=set(ForecastInput.model_fields))
    values.update(method_id=reference_method, p_up=0.5)
    settlement_time = clock[0]
    clock[0] = candidate.issued_at
    reference = store.add_forecast(
        ForecastInput.model_validate(values),
        snapshot=store.root / "snapshots" / f"{candidate.data_snapshot_sha256}.csv",
    )
    clock[0] = settlement_time
    store.settle(reference.prediction_id, later)
    before = _bytes(store.root)
    result = compare_forecast_cases(
        store.forecast_report(),
        candidate_method_id=candidate.method_id,
        reference_method_id=reference_method,
    )
    assert result["n_cases"] == 1
    assert result["point_estimates"]["brier_improvement"] == pytest.approx(0.21)
    assert result["pairs"][0]["candidate_prediction_id"] == candidate.prediction_id
    assert result["pairs"][0]["reference_prediction_id"] == reference.prediction_id
    assert len(result["excluded"]) == 4
    assert _bytes(store.root) == before
