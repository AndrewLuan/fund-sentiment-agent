"""用合成预测报告验证方法比较的共同样本、时间和结算约束。

构造 Forecast/Outcome 原始记录，测试日期等权、选择性出预测、分组隔离和缺失反馈。
故障输入验证重复身份及结算绑定；CLI 测试核对报告哈希且禁止模型拟合或推理。
只使用内存和 tmp_path，不访问真实净值、网络、实验账本或预测模型。
"""

import copy
import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.forecast_comparison import compare_forecast_cases
from fund_research.models import Forecast, Outcome

CONFIG = Path(__file__).resolve().parents[1] / "config/project.toml"
START = datetime(2020, 1, 6, 12, tzinfo=timezone.utc)


def _case(
    method, *, fund="000001", target="2020-01-07", p=0.8, up=True, mode="forward", late=False
):
    identity = f"{method}-{fund}-{target}-{mode}"
    prediction = Forecast(
        prediction_id=identity,
        issued_at=START + timedelta(minutes=2 if late else 0),
        late=late,
        fund_code=fund,
        base_nav_date="2020-01-06",
        target_nav_date=target,
        information_cutoff=START,
        deadline=START + timedelta(minutes=1),
        p_up=p,
        method_id=method,
        evidence_ids=["first", "second"],
        data_snapshot_sha256="0" * 64,
        rationale="合成依据",
        mode=mode,
    )
    nav = 1.1 if up else 0.9
    outcome = Outcome(
        outcome_id=f"outcome-{identity}",
        prediction_id=identity,
        recorded_at=START + timedelta(days=10),
        observed_at=START + timedelta(days=10),
        status="settled",
        base_nav=1,
        target_nav=nav,
        actual_return=nav - 1,
        source="synthetic",
    )
    return {
        "forecast": prediction.model_dump(mode="json"),
        "latest_outcome": outcome.model_dump(mode="json"),
    }


def _report():
    return {"cases": [_case("candidate", p=0.9), _case("reference", p=0.5)]}


def _compare(report, **kwargs):
    return compare_forecast_cases(
        report, candidate_method_id="candidate", reference_method_id="reference", **kwargs
    )


def test_small_common_sample_preserves_unmatched_cases_and_ignores_derived_scores():
    source = _report()
    source["cases"].append(_case("candidate", target="2020-01-08", p=0.99))
    source["score"] = "not consumed"
    for case in source["cases"]:
        case.update(correct=False, group="wrong-derived-group", per_case_brier=100)
    before = copy.deepcopy(source)
    report = _compare(source)
    assert source == before
    assert report["n_dates"] == report["n_cases"] == 1
    assert report["point_estimates"] == pytest.approx(
        {"direction_accuracy_gain": 0, "brier_improvement": 0.24}
    )
    assert report["selected_candidate_count"] == 2 and report["selected_reference_count"] == 1
    assert report["excluded"][0]["reason"] == "reference_missing"
    assert (
        report["pairs"][0]["candidate_prediction_id"]
        == source["cases"][0]["forecast"]["prediction_id"]
    )
    assert (
        report["pairs"][0]["reference_outcome_id"]
        == source["cases"][1]["latest_outcome"]["outcome_id"]
    )
    assert "intervals" not in report
    json.dumps(report, allow_nan=False)


def test_date_weighting_and_order_independence():
    cases = []
    for day, funds, up in [("2020-01-07", [1], False), ("2020-01-08", [1, 2, 3], True)]:
        for fund in funds:
            for method, p in [("candidate", 0.2), ("reference", 0.8)]:
                cases.append(_case(method, fund=f"{fund:06d}", target=day, p=p, up=up))
    result = _compare({"cases": cases})
    assert result["n_cases"] == 4 and result["n_dates"] == 2
    assert result["point_estimates"] == pytest.approx(
        {"direction_accuracy_gain": 0, "brier_improvement": 0}
    )
    assert result == _compare({"cases": cases[::-1]})


@pytest.mark.parametrize(
    "change,reason",
    [
        ("base", "base_date_mismatch"),
        ("cutoff", "timing_mismatch"),
        ("deadline", "timing_mismatch"),
        ("nav", "outcome_mismatch"),
        ("no_outcome", "unsettled"),
        ("pending", "unsettled"),
    ],
)
def test_noncomparable_case_remains_visible_without_fabricated_score(change, reason):
    source = _report()
    item = source["cases"][1]
    if change == "base":
        item["forecast"]["base_nav_date"] = "2020-01-05"
    elif change in {"cutoff", "deadline"}:
        field = "information_cutoff" if change == "cutoff" else "deadline"
        item["forecast"][field] = (
            START + timedelta(minutes=-1 if change == "cutoff" else 2)
        ).isoformat()
    elif change == "nav":
        item["latest_outcome"].update(target_nav=1.2, actual_return=1.2 - 1)
    elif change == "no_outcome":
        item["latest_outcome"] = None
    else:
        item["latest_outcome"].update(
            status="pending", base_nav=None, target_nav=None, actual_return=None
        )
    report = _compare(source)
    assert report["status"] == "no_comparable_cases"
    assert report["n_cases"] == 0 and report["point_estimates"] is None
    assert report["excluded"][0]["reason"] == reason


def test_run_groups_and_equivalent_timezone_cutoffs():
    source = _report()
    source["cases"][1]["forecast"]["information_cutoff"] = "2020-01-06T20:00:00+08:00"
    for method in ("candidate", "reference"):
        source["cases"].append(_case(method, mode="replay", up=False))
        source["cases"].append(_case(method, fund="000002", late=True, up=False))
    for group, label in [("forward_on_time", 1), ("replay", 0), ("forward_late", 0)]:
        result = _compare(source, group=group)
        assert result["n_cases"] == 1
        assert result["pairs"][0]["y_up"] == label
    assert _compare({"cases": []})["status"] == "no_comparable_cases"


@pytest.mark.parametrize(
    "kind", ["prediction_id", "fund_target", "outcome_binding", "return", "missing_nav", "late"]
)
def test_corrupted_report_fails_instead_of_skipping_rows(kind):
    source = _report()
    item = source["cases"][0]
    if kind in {"prediction_id", "fund_target"}:
        extra = copy.deepcopy(item)
        if kind == "fund_target":
            extra["forecast"]["prediction_id"] = "another-id"
            extra["latest_outcome"]["prediction_id"] = "another-id"
        source["cases"].append(extra)
    elif kind == "outcome_binding":
        item["latest_outcome"]["prediction_id"] = "unrelated"
    elif kind == "return":
        item["latest_outcome"]["actual_return"] = -0.1
    elif kind == "missing_nav":
        item["latest_outcome"]["base_nav"] = None
    else:
        item["forecast"]["late"] = True
    with pytest.raises(ValueError):
        _compare(source)


def test_invalid_selection_rejected():
    with pytest.raises(ValueError, match="不同"):
        compare_forecast_cases(
            _report(), candidate_method_id="candidate", reference_method_id="candidate"
        )
    with pytest.raises(ValueError, match="group"):
        _compare(_report(), group="all")


def test_cli_hash_and_no_training(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("must not fit or predict")

    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", forbidden)
    monkeypatch.setattr("sklearn.pipeline.Pipeline.predict_proba", forbidden)
    source = tmp_path / "report.json"
    payload = json.dumps(_report()).encode()
    source.write_bytes(payload)
    result = CliRunner().invoke(
        app,
        [
            "--config",
            str(CONFIG),
            "--data-dir",
            str(tmp_path / "unused"),
            "compare-forecasts",
            str(source),
            "--candidate-method",
            "candidate",
            "--reference-method",
            "reference",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report == {**_compare(_report()), "source_sha256": sha256(payload).hexdigest()}
    assert source.read_bytes() == payload
    assert not (tmp_path / "unused").exists()
