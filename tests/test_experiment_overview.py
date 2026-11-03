"""用混合合成实验检验只读研究索引，避免将分类、金融和失败结果合成排名。

fixture 通过真实 Ledger 生成方法与实验，测试原字段、缺失决定、重复候选、
失败记录、输入指纹、显式筛选及坏结构拒绝；CLI 测试检查输出和文件字节不变。
所有数据位于 tmp_path，无金融数据、网络、拟合、异步等待或LLM调用。
"""

import copy
import json

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.experiment_overview import summarize_experiments
from fund_research.ledger import Ledger


@pytest.fixture
def case(tmp_path):
    ledger = Ledger(tmp_path)
    method = ledger.add_method(name="synthetic", hypothesis="只测试交接", files={"x": "text"})
    finance = ledger.add_experiment(
        {
            "method_id": method.method_id,
            "task": "fund_direction",
            "status": "completed",
            "evaluation_status": "development_reuse",
            "auto_adoption": False,
            "metrics": {"baseline": {"brier_score": 0.24, "direction_accuracy": 0.6, "n": 4}},
            "development_predictions": [{"private_case_detail": 123}],
        }
    )
    text = ledger.add_experiment(
        {
            "task": "text_classification",
            "status": "failed",
            "error": "budget exhausted",
            "fund_return_prediction": False,
            "decision": "保留失败，不采用",
            "candidates": [
                {
                    "name": "same",
                    "status": "completed",
                    "metrics": {"accuracy": 1.0, "n": 2},
                    "predictions": [1, 0],
                },
                {"name": "same", "status": "failed", "error": "timeout"},
            ],
        }
    )
    return ledger, finance, text


def test_preserve_original_fields_without_ranking_or_inferred_decision(case):
    ledger, finance, text = case
    report = ledger.experiment_report()
    assert report["selected_experiment_ids"] == [finance["experiment_id"], text["experiment_id"]]
    a, b = report["experiments"]
    assert a["method"]["hypothesis"] == "只测试交接"
    assert a["method"]["status"] == "record_found"
    assert a["recorded_decisions"] == {}
    assert a["controls"]["auto_adoption"] is False
    assert a["metrics"]["metrics"] == finance["result"]["metrics"]
    assert "development_predictions" in a["detail_fields"]
    assert "private_case_detail" not in json.dumps(report)
    assert b["method"]["status"] == "not_declared"
    assert b["declared_scope"]["fund_return_prediction"] is False
    assert b["declared_scope"]["error"] == "budget exhausted"
    assert b["recorded_decisions"]["decision"] == "保留失败，不采用"
    assert [c["name"] for c in b["candidates"]] == ["same", "same"]
    assert b["candidates"][1]["metrics"] == {}
    assert b["candidates"][1]["declared_scope"]["status"] == "failed"
    assert "ranking" not in report and "winner" not in report


def test_selection_retains_ledger_order_and_whole_input_fingerprint(case):
    ledger, a, b = case
    records, methods = ledger.records("experiments"), ledger.records("methods")
    before = copy.deepcopy((records, methods))
    all_rows = summarize_experiments(records, methods)
    subset = summarize_experiments(records, methods, experiment_ids=[b["experiment_id"]])
    assert subset["input_sha256"] == all_rows["input_sha256"]
    assert subset["selected_experiment_ids"] == [b["experiment_id"]]
    reordered = summarize_experiments(
        records, methods, experiment_ids=[b["experiment_id"], a["experiment_id"]]
    )
    assert reordered["selected_experiment_ids"] == all_rows["selected_experiment_ids"]
    assert (records, methods) == before
    records[0]["result"]["new_field"] = "changed unselected record"
    changed = summarize_experiments(records, methods, experiment_ids=[b["experiment_id"]])
    assert changed["input_sha256"]["experiments"] != subset["input_sha256"]["experiments"]


@pytest.mark.parametrize("selection", [[], ["00000000-0000-0000-0000-000000000000"], ["bad-id"]])
def test_invalid_selection_rejected(case, selection):
    with pytest.raises(ValueError):
        case[0].experiment_report(experiment_ids=selection)


def test_duplicate_ids_and_bad_candidate_shapes_rejected(case):
    ledger, a, _ = case
    records, methods = ledger.records("experiments"), ledger.records("methods")
    with pytest.raises(ValueError, match="不重复"):
        ledger.experiment_report(experiment_ids=[a["experiment_id"]] * 2)
    with pytest.raises(ValueError, match="记录ID不能重复"):
        summarize_experiments(records * 2, methods)
    with pytest.raises(ValueError, match="记录ID不能重复"):
        summarize_experiments(records, methods * 2)
    records[0]["result"]["candidates"] = {"bad": "mapping"}
    with pytest.raises(ValueError, match="对象列表"):
        summarize_experiments(records, methods)


def test_unresolved_method_is_not_guessed(case):
    ledger, _, _ = case
    records = ledger.records("experiments")
    records[0]["result"]["method_id"] = "missing"
    result = summarize_experiments(records, ledger.records("methods"))
    assert result["experiments"][0]["method"] == {"method_id": "missing", "status": "not_found"}


def test_cli_readonly_and_empty_ledger(case, tmp_path):
    ledger, a, _ = case
    before = {p.name: p.read_bytes() for p in ledger.root.glob("*.jsonl")}
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--data-dir",
            str(ledger.root),
            "experiment-report",
            "--experiment-id",
            a["experiment_id"],
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["selected_experiment_ids"] == [a["experiment_id"]]
    assert {p.name: p.read_bytes() for p in ledger.root.glob("*.jsonl")} == before
    empty = Ledger(tmp_path / "empty").experiment_report()
    assert empty["experiments"] == [] and empty["selected_experiments"] == 0
