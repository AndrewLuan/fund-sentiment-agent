"""用合成预测报告验证方法比较的共同样本、时间和结算约束。

构造 Forecast/Outcome 原始记录，测试日期等权、选择性出预测、分组隔离和缺失反馈。
故障输入验证重复身份及结算绑定；CLI 测试核对报告哈希且禁止模型拟合或推理。
同截止运行模式检查双方时点留存、声明行情快照绑定、准时分组与旧严格模式的差别；
损坏的未来信息时刻在评分前拒绝，日期权重沿用已有比较函数。
显式面板覆盖双侧缺失、部分日期、名单之外记录、共同错误截止和清单结构；
完整日期评分与全部配对评分分别验证，CLI保存两个输入哈希并保持只读。
共同案例并列原始理由和依赖，验证正负预测及逐例 Brier 差，汇总口径保持日期等权。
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


def _expected(fund="000001", target="2020-01-07"):
    return {
        "fund_code": fund,
        "base_nav_date": "2020-01-06",
        "target_nav_date": target,
        "deadline": (START + timedelta(minutes=1)).isoformat(),
    }


def test_expected_panel_counts_double_missing_dates_and_separates_complete_date_score():
    cases = []
    for target, up in [("2020-01-07", False), ("2020-01-08", True), ("2020-01-10", True)]:
        cases.extend(
            [
                _case("candidate", target=target, p=0.2, up=up),
                _case("reference", target=target, p=0.8, up=up),
            ]
        )
    cases.append(_case("candidate", fund="000002", target="2020-01-08"))
    panel = [
        _expected(),
        _expected(target="2020-01-08"),
        _expected("000002", "2020-01-08"),
        _expected(target="2020-01-09"),
    ]
    source = {"cases": cases}
    before = copy.deepcopy((source, panel))
    result = _compare(source, expected_panel=panel)
    assert (source, panel) == before
    assert result["n_cases"] == result["n_dates"] == 2
    assert result["point_estimates"]["brier_improvement"] == pytest.approx(0)
    assert result["complete_date_comparison"] == {
        "n_cases": 1,
        "n_dates": 1,
        "point_estimates": pytest.approx({"direction_accuracy_gain": 1, "brier_improvement": 0.6}),
    }
    assert result["selected_candidate_count"] == 3
    assert result["selected_reference_count"] == 2
    assert [row["reason"] for row in result["excluded"]] == ["reference_missing", "both_missing"]
    assert result["excluded"][1]["candidate_prediction_id"] is None
    assert result["excluded"][1]["reference_prediction_id"] is None
    coverage = result["panel_coverage"]
    assert coverage["expected_cases"] == 4 and coverage["expected_target_dates"] == 3
    assert coverage["paired_case_fraction"] == 0.5
    assert coverage["complete_target_date_fraction"] == pytest.approx(1 / 3)
    assert [row["complete"] for row in coverage["dates"]] == [True, False, False]
    assert result["outside_expected_panel"][0]["target_nav_date"] == "2020-01-10"
    assert result["outside_expected_panel"][0]["candidate_prediction_id"]
    assert result == _compare({"cases": cases[::-1]}, expected_panel=panel[::-1])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("mode,late", [("forward", False), ("forward", True), ("replay", False)])
def test_empty_or_other_group_keeps_every_expected_case(mode, late):
    cases = (
        []
        if (mode, late) == ("forward", False)
        else [_case(method, mode=mode, late=late) for method in ("candidate", "reference")]
    )
    result = _compare({"cases": cases}, expected_panel=[_expected(), _expected("000002")])
    assert result["status"] == "no_comparable_cases"
    assert [row["reason"] for row in result["excluded"]] == ["both_missing", "both_missing"]
    assert result["panel_coverage"]["expected_target_dates"] == 1
    assert result["panel_coverage"]["paired_case_fraction"] == 0
    assert result["complete_date_comparison"] == {
        "n_cases": 0,
        "n_dates": 0,
        "point_estimates": None,
    }


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("base_nav_date", "2020-01-05", "expected_base_date_mismatch"),
        ("deadline", (START + timedelta(minutes=5)).isoformat(), "expected_deadline_mismatch"),
    ],
)
def test_agreed_but_unexpected_base_or_deadline_does_not_pair(field, value, reason):
    source = _report()
    for case in source["cases"]:
        case["forecast"][field] = value
    assert _compare(source)["n_cases"] == 1
    result = _compare(source, expected_panel=[_expected()])
    assert result["n_cases"] == 0 and result["excluded"][0]["reason"] == reason


def test_panel_requires_complete_fund_set_and_equivalent_timezone_deadline():
    source = _report()
    source["cases"].extend([_case("candidate", fund="000002"), _case("reference", fund="000002")])
    source["cases"][-1]["latest_outcome"] = None
    first = _expected()
    first["deadline"] = "2020-01-06T20:01:00+08:00"
    result = _compare(source, expected_panel=[first, _expected("000002")])
    assert result["n_cases"] == 1 and result["excluded"][0]["reason"] == "unsettled"
    assert result["complete_date_comparison"]["point_estimates"] is None
    assert result["panel_coverage"]["complete_target_date_fraction"] == 0


@pytest.mark.parametrize(
    "panel",
    [
        [],
        {},
        [_expected(), _expected()],
        [{**_expected(), "fund_code": "bad"}],
        [{**_expected(), "target_nav_date": "2020-01-06"}],
        [{**_expected(), "deadline": "2020-01-06T12:01:00"}],
        [{**_expected(), "unknown": True}],
    ],
)
def test_invalid_expected_panels_fail(panel):
    with pytest.raises(ValueError):
        _compare(_report(), expected_panel=panel)


@pytest.mark.parametrize("content", ["null", "[]", "{}", "false"])
def test_explicit_invalid_panel_file_fails_without_scoring(tmp_path, content):
    source = tmp_path / "report.json"
    source.write_text(json.dumps(_report()))
    panel_file = tmp_path / "panel.json"
    panel_file.write_text(content)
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
            "--expected-panel",
            str(panel_file),
        ],
    )
    assert result.exit_code != 0
    assert '"point_estimates"' not in result.output
    assert panel_file.read_text() == content
    assert not (tmp_path / "unused").exists()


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


@pytest.mark.parametrize(
    "up,candidate,reference,candidate_correct,reference_correct",
    [
        (True, 0.9, 0.4, True, False),
        (False, 0.7, 0.2, False, True),
        (False, 0.5, 0.49, False, True),
    ],
)
def test_paired_case_preserves_reason_and_recomputes_loss(
    up, candidate, reference, candidate_correct, reference_correct
):
    source = {
        "cases": [_case("candidate", p=candidate, up=up), _case("reference", p=reference, up=up)]
    }
    source["cases"][0]["forecast"].update(
        rationale="候选实际理由", sentiment_snapshot_ids=["snapshot-a"]
    )
    source["cases"][1]["forecast"].update(rationale="参照实际理由", evidence_ids=["ref-evidence"])
    for case in source["cases"]:
        case.update(correct="错误的派生字段", per_case_brier=-1)
    original = copy.deepcopy(source)
    result = _compare(source)
    row = result["pairs"][0]
    assert source == original
    assert (row["candidate_rationale"], row["reference_rationale"]) == (
        "候选实际理由",
        "参照实际理由",
    )
    assert row["candidate_evidence_ids"] == ["first", "second"]
    assert row["reference_evidence_ids"] == ["ref-evidence"]
    assert row["candidate_sentiment_snapshot_ids"] == ["snapshot-a"]
    assert row["reference_sentiment_snapshot_ids"] == []
    assert row["candidate_correct"] is candidate_correct
    assert row["reference_correct"] is reference_correct
    target = int(up)
    assert row["candidate_brier"] == pytest.approx((candidate - target) ** 2)
    assert row["reference_brier"] == pytest.approx((reference - target) ** 2)
    assert row["brier_improvement"] == pytest.approx(
        (reference - target) ** 2 - (candidate - target) ** 2
    )


@pytest.mark.parametrize("alignment", ["strict", "same_deadline"])
def test_date_weighting_and_order_independence(alignment):
    cases = []
    for day, funds, up in [("2020-01-07", [1], False), ("2020-01-08", [1, 2, 3], True)]:
        for fund in funds:
            for method, p in [("candidate", 0.2), ("reference", 0.8)]:
                cases.append(_case(method, fund=f"{fund:06d}", target=day, p=p, up=up))
    result = _compare({"cases": cases}, alignment=alignment)
    assert result["n_cases"] == 4 and result["n_dates"] == 2
    assert result["point_estimates"] == pytest.approx(
        {"direction_accuracy_gain": 0, "brier_improvement": 0}
    )
    assert result == _compare({"cases": cases[::-1]}, alignment=alignment)


@pytest.mark.parametrize("earlier", [0, 1])
def test_operational_comparison_preserves_different_information_times(earlier):
    source = _report()
    source["cases"][earlier]["forecast"]["information_cutoff"] = (
        START - timedelta(minutes=4)
    ).isoformat()
    source["cases"][earlier]["forecast"]["issued_at"] = (START - timedelta(minutes=1)).isoformat()
    before = copy.deepcopy(source)
    strict = _compare(source)
    assert strict["n_cases"] == 0
    assert strict["excluded"][0]["reason"] == "timing_mismatch"
    result = _compare(source, alignment="same_deadline")
    assert source == before
    assert result["comparison_scope"] == "operational_same_deadline_and_declared_market_snapshot"
    assert result["n_cases"] == result["n_dates"] == 1
    assert result["point_estimates"] == pytest.approx(
        {"direction_accuracy_gain": 0, "brier_improvement": 0.24}
    )
    pair = result["pairs"][0]
    assert pair["information_cutoff"] is None
    assert pair["information_cutoff_difference_seconds"] == (-240 if earlier == 0 else 240)
    assert pair["issued_at_difference_seconds"] == (-60 if earlier == 0 else 60)
    for side, index in (("candidate", 0), ("reference", 1)):
        original = source["cases"][index]["forecast"]
        assert datetime.fromisoformat(pair[f"{side}_information_cutoff"]) == datetime.fromisoformat(
            original["information_cutoff"]
        )
        assert datetime.fromisoformat(pair[f"{side}_issued_at"]) == datetime.fromisoformat(
            original["issued_at"]
        )
        assert pair[f"{side}_snapshot_sha256"] == original["data_snapshot_sha256"]


@pytest.mark.parametrize(
    "change,reason",
    [
        ("snapshot", "snapshot_mismatch"),
        ("deadline", "timing_mismatch"),
        ("nav", "outcome_mismatch"),
        ("pending", "unsettled"),
    ],
)
def test_operational_mode_retains_other_pairing_conditions(change, reason):
    source = _report()
    reference = source["cases"][1]
    if change == "snapshot":
        reference["forecast"]["data_snapshot_sha256"] = "1" * 64
        assert _compare(source)["n_cases"] == 1
    elif change == "deadline":
        reference["forecast"]["deadline"] = (START + timedelta(minutes=2)).isoformat()
    elif change == "nav":
        reference["latest_outcome"].update(target_nav=1.2, actual_return=1.2 - 1)
    else:
        reference["latest_outcome"] = None
    result = _compare(source, alignment="same_deadline")
    assert result["n_cases"] == 0 and result["point_estimates"] is None
    assert result["excluded"][0]["reason"] == reason


@pytest.mark.parametrize("alignment", ["strict", "same_deadline"])
def test_information_cutoff_after_issuance_is_rejected(alignment):
    source = _report()
    source["cases"][0]["forecast"]["information_cutoff"] = (
        START + timedelta(seconds=30)
    ).isoformat()
    with pytest.raises(ValueError, match="登记时间"):
        _compare(source, alignment=alignment)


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
    with pytest.raises(ValueError, match="alignment"):
        _compare(_report(), alignment="all")
    for group in ("forward_late", "replay"):
        with pytest.raises(ValueError, match="forward_on_time"):
            _compare(_report(), alignment="same_deadline", group=group)


@pytest.mark.parametrize("alignment", ["strict", "same_deadline"])
@pytest.mark.parametrize("with_panel", [False, True])
def test_cli_hash_and_no_training(tmp_path, monkeypatch, alignment, with_panel):
    def forbidden(*args, **kwargs):
        raise AssertionError("must not fit or predict")

    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", forbidden)
    monkeypatch.setattr("sklearn.pipeline.Pipeline.predict_proba", forbidden)
    source = tmp_path / "report.json"
    payload = json.dumps(_report()).encode()
    source.write_bytes(payload)
    panel_file = tmp_path / "panel.json"
    panel_bytes = json.dumps([_expected()], ensure_ascii=False, indent=2).encode()
    panel_file.write_bytes(panel_bytes)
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
            "--alignment",
            alignment,
        ]
        + (["--expected-panel", str(panel_file)] if with_panel else []),
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report == {
        **_compare(
            _report(), alignment=alignment, expected_panel=[_expected()] if with_panel else None
        ),
        "source_sha256": sha256(payload).hexdigest(),
        **({"expected_panel_source_sha256": sha256(panel_bytes).hexdigest()} if with_panel else {}),
    }
    assert source.read_bytes() == payload
    assert panel_file.read_bytes() == panel_bytes
    assert not (tmp_path / "unused").exists()
