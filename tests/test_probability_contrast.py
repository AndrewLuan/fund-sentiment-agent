"""用合成开发输出验证概率列对照，不训练模型或读取真实行情。

cases 提供同日多基金和不同日期案例；测试严格相同、微小差异跨方向阈值、
缺失交集、相同评分但不同逐例概率，以及唯一案例身份与数值拒绝边界。
CLI 测试裸结果和账本包装的来源哈希与只读性；禁止模型及网络调用，确保
入口不读取收益标签、测试预测或伪造验证折。全部输出仅描述已给出的概率。
"""

import json
import socket
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.probability_contrast import summarize_probability_contrasts


@pytest.fixture
def cases():
    return {
        "status": "completed",
        "evaluation_status": "development_reuse",
        "method_id": "synthetic-only",
        "point_in_time_status": "historical_archive_assumption",
        "development_predictions": [
            {
                "fund_code": "000001",
                "base_nav_date": "2025-01-02",
                "target_nav_date": "2025-01-03",
                "signal": 0.6,
                "control": 0.6,
            },
            {
                "fund_code": "000002",
                "base_nav_date": "2025-01-02",
                "target_nav_date": "2025-01-03",
                "signal": 0.4,
                "control": 0.4,
            },
            {
                "fund_code": "000001",
                "base_nav_date": "2025-01-03",
                "target_nav_date": "2025-01-06",
                "signal": 0.5,
                "control": 0.5,
            },
        ],
    }


def compare(cases):
    return summarize_probability_contrasts(cases, ["signal", "control"])


def test_equal_observed_outputs_preserve_scope_and_input(cases):
    before = deepcopy(cases)
    result = compare(cases)
    pair = result["pairs"][0]
    assert pair["common_rows"] == 3 and pair["common_target_dates"] == 2
    assert pair["covers_all_input_rows"] is True
    assert pair["exactly_equal_on_common_rows"] is True
    assert pair["exact_equal_rows"] == pair["close_rows"] == 3
    assert pair["max_absolute_difference"] == 0
    assert pair["different_direction_rows"] == 0
    assert result["context"]["point_in_time_status"] == "historical_archive_assumption"
    assert "scores" not in result and "candidates" not in result
    assert cases == before


def test_close_probabilities_can_change_direction(cases):
    cases["development_predictions"][2]["control"] = np.nextafter(0.5, 0).item()
    pair = compare(cases)["pairs"][0]
    assert pair["exactly_equal_on_common_rows"] is False
    assert pair["close_on_common_rows"] is True
    assert pair["exact_equal_rows"] == 2 and pair["close_rows"] == 3
    assert pair["different_direction_rows"] == 1
    assert 0 < pair["max_absolute_difference"] < 1e-12


def test_same_brier_and_directions_do_not_mean_equal_probabilities(cases):
    rows = cases["development_predictions"]
    rows[0].update(signal=0.1, control=0.3)
    rows[1].update(signal=0.3, control=0.1)
    # 对相同标签0，两列平方误差总和相同，但逐例输出不同。
    assert sum(r["signal"] ** 2 for r in rows) == sum(r["control"] ** 2 for r in rows)
    pair = compare(cases)["pairs"][0]
    assert pair["exactly_equal_on_common_rows"] is False
    assert pair["close_on_common_rows"] is False
    assert pair["different_direction_rows"] == 0
    assert pair["mean_absolute_difference"] == pytest.approx(0.4 / 3)


def test_missing_values_are_not_neutral_or_full_coverage(cases):
    rows = cases["development_predictions"]
    rows[1].pop("control")
    rows[2]["signal"] = None
    result = compare(cases)
    pair = result["pairs"][0]
    assert pair["common_rows"] == pair["left_only_rows"] == pair["right_only_rows"] == 1
    assert pair["exactly_equal_on_common_rows"] is True
    assert pair["covers_all_input_rows"] is False
    assert result["column_coverage"] == {
        "signal": {"known_rows": 2, "missing_rows": 1},
        "control": {"known_rows": 2, "missing_rows": 1},
    }


def test_empty_intersection_does_not_assert_equivalence(cases):
    rows = cases["development_predictions"]
    rows[0]["control"] = None
    rows[1]["signal"] = None
    rows[2].update(signal=None, control=None)
    pair = compare(cases)["pairs"][0]
    assert pair["common_rows"] == pair["common_target_dates"] == 0
    assert pair["both_missing_rows"] == 1
    assert pair["comparison_status"] == "no_common_probabilities"
    assert pair["exactly_equal_on_common_rows"] is None
    assert pair["close_on_common_rows"] is None
    assert pair["max_absolute_difference"] is None


def test_all_null_column_is_distinct_from_typo(cases):
    for row in cases["development_predictions"]:
        row["control"] = None
    assert compare(cases)["pairs"][0]["comparison_status"] == "no_common_probabilities"
    with pytest.raises(ValueError, match="均不存在"):
        summarize_probability_contrasts(cases, ["signal", "typo"])


@pytest.mark.parametrize("bad", [True, "0.5", float("nan"), float("inf"), -0.01, 1.01, [], {}])
def test_invalid_probability_is_rejected(cases, bad):
    cases["development_predictions"][0]["signal"] = bad
    with pytest.raises(ValueError):
        compare(cases)


@pytest.mark.parametrize(
    "columns",
    [
        [],
        ["signal"],
        ["signal", "signal"],
        ["signal", ""],
        ["signal", "fund_code"],
        "signal",
        ["signal", []],
    ],
)
def test_invalid_column_selection_is_rejected(cases, columns):
    with pytest.raises(ValueError):
        summarize_probability_contrasts(cases, columns)


@pytest.mark.parametrize("label", ["y_up", "target_return"])
def test_outcomes_cannot_be_selected_as_probabilities(cases, label):
    for row in cases["development_predictions"]:
        row[label] = 0
    with pytest.raises(ValueError, match="结果标签"):
        summarize_probability_contrasts(cases, ["signal", label])


@pytest.mark.parametrize(
    "field,value",
    [
        ("fund_code", " "),
        ("base_nav_date", "2025-01-03"),
        ("target_nav_date", "2025-01-01"),
        ("target_nav_date", "2025-02-30"),
        ("base_nav_date", "2025-01-02T00:00:00Z"),
    ],
)
def test_invalid_case_identity_is_rejected(cases, field, value):
    cases["development_predictions"][0][field] = value
    with pytest.raises(ValueError):
        compare(cases)


def test_duplicate_identity_is_rejected(cases):
    cases["development_predictions"].append(deepcopy(cases["development_predictions"][0]))
    with pytest.raises(ValueError, match="不能重复"):
        compare(cases)


@pytest.mark.parametrize("rows", [None, [], {}, [None]])
def test_missing_or_malformed_cases_are_rejected(cases, rows):
    cases["development_predictions"] = rows
    with pytest.raises(ValueError):
        compare(cases)


@pytest.mark.parametrize("state", [None, "first_recorded_historical_holdout", "live", []])
def test_requires_development_declaration(cases, state):
    cases["evaluation_status"] = state
    with pytest.raises(ValueError):
        compare(cases)


def test_partial_input_never_promoted_and_unrelated_fields_never_consumed(cases, monkeypatch):
    fail = Mock(side_effect=AssertionError("must not call model/network"))
    for name in ("fit", "predict", "predict_proba"):
        monkeypatch.setattr(Pipeline, name, fail)
    monkeypatch.setattr(joblib, "load", fail)
    monkeypatch.setattr(socket, "create_connection", fail)
    cases["status"] = "failed"
    cases["test_predictions"] = object()
    for row in cases["development_predictions"]:
        row.update(y_up=object(), target_return=object(), features=object())
    result = compare(cases)
    assert result["input_status"] == "failed"
    assert result["pairs"][0]["exactly_equal_on_common_rows"] is True
    fail.assert_not_called()


def test_pair_order_and_fingerprints(cases):
    for row in cases["development_predictions"]:
        row["other"] = 0
    result = summarize_probability_contrasts(cases, ["other", "signal", "control"])
    assert [(p["left"], p["right"]) for p in result["pairs"]] == [
        ("other", "signal"),
        ("other", "control"),
        ("signal", "control"),
    ]
    before = result["selected_rows_sha256"]
    cases["development_predictions"][0]["other"] = 0.1
    assert (
        summarize_probability_contrasts(cases, ["other", "signal", "control"])[
            "selected_rows_sha256"
        ]
        != before
    )
    root = Path(__file__).resolve().parents[1] / "src/fund_research"
    assert (
        result["diagnostic_method"]["contrast_code_sha256"]
        == sha256((root / "probability_contrast.py").read_bytes()).hexdigest()
    )


def test_invalid_context_is_rejected(cases):
    cases["source_scope"] = object()
    with pytest.raises(ValueError, match="JSON"):
        compare(cases)


@pytest.mark.parametrize("wrapped", [False, True])
def test_cli_contrasts_preserve_original_and_do_not_write_ledger(cases, tmp_path, wrapped):
    record = {"experiment_id": "synthetic-ledger", "result": cases} if wrapped else cases
    path = tmp_path / "result.json"
    payload = json.dumps(record).encode()
    path.write_bytes(payload)
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    args = [
        "--config",
        str(config),
        "--data-dir",
        str(tmp_path / "ledger"),
        "probability-report",
        str(path),
    ]
    response = CliRunner().invoke(
        app, args + ["--compare-column", "signal", "--compare-column", "control"]
    )
    assert response.exit_code == 0, response.output
    report = json.loads(response.stdout)
    assert report["source_sha256"] == sha256(payload).hexdigest()
    assert report["source_ledger_record_id"] == ("synthetic-ledger" if wrapped else None)
    assert report["pairs"][0]["exactly_equal_on_common_rows"] is True
    assert path.read_bytes() == payload and not (tmp_path / "ledger").exists()
    one = CliRunner().invoke(app, args + ["--compare-column", "signal"])
    assert one.exit_code != 0 and "至少两个" in one.output
