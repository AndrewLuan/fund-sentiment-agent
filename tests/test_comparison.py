# 功能概述：用合成冻结预测验证 comparison.py 的配对区间和目标日期等权契约，
# 不读取 data、真实基金成绩或模型产物，不访问网络，也不运行训练实验。
# 主要职责：_result 构造多日期二分类预测；测试覆盖不规则基金日历的日均口径、
# Bootstrap 可复现性、已知改善/退化区间、逐行基线优先且完整，以及错误输入拒绝。
# 代码库关系：直接调用 fund_research.comparison.compare_result；实际运行 arch
# 日期块采样和 sklearn 指标，不用自写采样器或评分器替代包实现。
# 输入输出与副作用：只在内存构造和复制字典；通过 JSON 严格序列化检查输出无 NaN，
# 并确认调用不改写冻结输入。所有概率和日期均由本文件定义，无文件和网络副作用。

import copy
import json

import numpy as np
import pandas as pd
import pytest

from fund_research.comparison import compare_result


def _result(n_dates=60):
    rows = []
    for index, day in enumerate(pd.bdate_range("2024-01-02", periods=n_dates)):
        rows.append(
            {
                "fund_code": "000001",
                "target_nav_date": day.date().isoformat(),
                "y_up": index % 2,
                "p_up": 0.8 if index % 2 else 0.2,
            }
        )
    return {"status": "completed", "test_predictions": rows, "test_metrics": {"baseline_p_up": 0.5}}


def test_date_weighting_differs_from_row_weighting_and_preserves_input():
    result = _result(40)
    # 一半日期只有一个成功案例，另一半日期有三个失败案例：日期等权准确率差为 0，
    # 若错误地按基金行数加权则为 -0.5；基线固定预测上涨。
    rows = []
    for index, row in enumerate(result["test_predictions"]):
        if index % 2 == 0:
            rows.append({**row, "y_up": 0, "p_up": 0.2})
        else:
            rows.extend(
                {**row, "fund_code": f"{fund:06d}", "y_up": 1, "p_up": 0.2} for fund in (1, 2, 3)
            )
    result["test_predictions"] = rows
    frozen = copy.deepcopy(result)
    report = compare_result(result, block_size=5, reps=200)
    assert result == frozen
    assert report["weighting"] == "equal_target_dates"
    assert report["point_estimates"]["direction_accuracy_gain"] == pytest.approx(0)
    assert report["point_estimates"]["brier_improvement"] == pytest.approx(-0.09)
    assert report["n_dates"] == 40
    assert report["n_cases"] == 80
    json.dumps(report, allow_nan=False)


def test_default_parameters_and_strong_improvement_have_positive_intervals():
    report = compare_result(_result())
    assert report["point_estimates"]["direction_accuracy_gain"] == pytest.approx(0.5)
    assert report["point_estimates"]["brier_improvement"] == pytest.approx(0.21)
    for interval in report["intervals"].values():
        assert 0 < interval["lower"] <= interval["upper"]
    assert report["block_size"] == 20
    assert report["reps"] == 2000
    assert report["seed"] == 0
    assert report["confidence_level"] == 0.95
    assert report["method"] == "percentile"
    assert report["min_dates_required"] == 40
    assert report["purpose"] == "descriptive_comparison_no_model_selection"


def test_same_seed_and_reordered_input_produce_identical_intervals():
    result = _result()
    # 连续一段错误使日分数有时间结构，区间不只是在常数上重采样。
    for row in result["test_predictions"][15:35]:
        row["p_up"] = 1 - row["p_up"]
    report = compare_result(result, block_size=7, reps=300, seed=23, confidence_level=0.9)
    result["test_predictions"].reverse()
    assert report == compare_result(result, block_size=7, reps=300, seed=23, confidence_level=0.9)
    assert (
        report["intervals"]["direction_accuracy_gain"]["lower"]
        < report["intervals"]["direction_accuracy_gain"]["upper"]
    )
    assert report["seed"] == 23
    assert report["confidence_level"] == 0.9


def test_complete_per_row_baseline_takes_precedence_and_zero_intervals_are_valid():
    result = _result()
    for row in result["test_predictions"]:
        row["baseline_p_up"] = row["p_up"]
    # 不读取被逐行基线替代的常数；只使用完整的逐行概率进行配对。
    result["test_metrics"]["baseline_p_up"] = 2
    report = compare_result(result, reps=200)
    assert report["baseline_source"] == "test_predictions.baseline_p_up"
    assert report["point_estimates"] == {"direction_accuracy_gain": 0.0, "brier_improvement": 0.0}
    assert all(
        interval == {"lower": 0.0, "upper": 0.0} for interval in report["intervals"].values()
    )
    del result["test_metrics"]
    assert compare_result(result, reps=200) == report


@pytest.mark.parametrize("value", [None, np.nan])
def test_partial_per_row_baseline_cannot_fall_back_to_constant(value):
    result = _result()
    result["test_predictions"][0]["baseline_p_up"] = value
    with pytest.raises(ValueError, match="逐行 baseline_p_up 必须完整"):
        compare_result(result)


def test_rejects_duplicate_cases_and_short_dates_even_with_many_funds():
    result = _result()
    result["test_predictions"].append(result["test_predictions"][0].copy())
    with pytest.raises(ValueError, match="重复配对案例"):
        compare_result(result)
    short = _result(19)
    short["test_predictions"] = [
        {**row, "fund_code": f"{fund:06d}"}
        for row in short["test_predictions"]
        for fund in range(10)
    ]
    with pytest.raises(ValueError, match="至少需要 20 日"):
        compare_result(short, block_size=1)
    with pytest.raises(ValueError, match="至少需要 40 日"):
        compare_result(_result(39))


@pytest.mark.parametrize("column", ["p_up", "baseline_p_up"])
@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_or_out_of_range_probabilities(column, value):
    result = _result()
    if column == "p_up":
        result["test_predictions"][0][column] = value
    else:
        result["test_metrics"][column] = value
    with pytest.raises(ValueError):
        compare_result(result)


@pytest.mark.parametrize("value", [-1, 2, 0.5, np.nan, None])
def test_rejects_invalid_binary_labels(value):
    result = _result()
    result["test_predictions"][0]["y_up"] = value
    with pytest.raises(ValueError):
        compare_result(result)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "failed"},
        {"test_predictions": []},
        {"test_predictions": [None]},
        {"test_predictions": [{"fund_code": "000001"}]},
        {"test_metrics": {}},
    ],
)
def test_rejects_incomplete_results(change):
    result = _result()
    result.update(change)
    with pytest.raises(ValueError):
        compare_result(result)


@pytest.mark.parametrize(
    "value", [None, "not-a-date", "2024-01-02T12:00:00", "2024-01-02T00:00:00Z"]
)
def test_rejects_invalid_target_dates(value):
    result = _result()
    result["test_predictions"][0]["target_nav_date"] = value
    with pytest.raises(ValueError):
        compare_result(result)


@pytest.mark.parametrize(
    "parameters",
    [
        {"block_size": 0},
        {"block_size": 2.5},
        {"block_size": True},
        {"reps": 1},
        {"reps": False},
        {"seed": -1},
        {"seed": 1.5},
        {"confidence_level": 0},
        {"confidence_level": 1},
        {"confidence_level": np.nan},
        {"method": "bca"},
    ],
)
def test_rejects_invalid_bootstrap_parameters(parameters):
    with pytest.raises(ValueError):
        compare_result(_result(), **parameters)
