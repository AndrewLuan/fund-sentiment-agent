"""分类研究入口的同步边界测试：用临时目录验证防重跑、坏冻结和失败候选留存。

不读取真实标题或价格，不改变分类器参数；计算入口仅在失败留存测试中替换。
新任务复用入口时，计算前异常的失败文件也须保留调用方声明的任务名。
投资表达变更协议覆盖独立balanced和ComplementNB选项，混用或清单不符须拒绝。
收益薄适配用合成净值检查来源日期、晚到拒绝和无记录日不补齐，失败保留已完成候选。
"""

import json
from hashlib import sha256

import pandas as pd
import pytest
import run_attitude_research as driver
import run_expression_financial as financial_driver
import run_expression_research as expression_driver


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "DATA", tmp_path)
    return tmp_path


@pytest.mark.parametrize("name", ["fit-started.json", "fit-result.json", "fit-failure.json"])
def test_existing_attempt_never_refits(sandbox, monkeypatch, name):
    (sandbox / name).write_text("original")
    monkeypatch.setattr(driver, "load_samples", lambda: pytest.fail("must not load"))
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main()
    assert (sandbox / name).read_text() == "original"


def test_changed_source_rejected_before_read(sandbox):
    (sandbox / "raw").write_text("changed")
    (sandbox / "run-freeze.json").write_text(json.dumps({"files": {"raw": "0" * 64}}))
    with pytest.raises(ValueError, match="SHA256"):
        driver.load_samples()


def test_candidate_failure_retains_prior_oof(sandbox, monkeypatch):
    monkeypatch.setattr(driver, "load_samples", lambda: (object(), {"method_id": "synthetic"}))
    output = {"status": "failed", "candidates": [{"oof_predictions": [{"row_id": 0}]}]}
    monkeypatch.setattr(driver.attitude, "evaluate_development", lambda samples: output)
    with pytest.raises(ValueError, match="未全部完成"):
        driver.main()
    saved = json.loads((sandbox / "fit-failure.json").read_text())
    assert saved["candidates"] == output["candidates"]
    assert saved["method_id"] == "synthetic"
    assert not (sandbox / "fit-result.json").exists()


def test_injected_task_identity_survives_evaluator_exception(sandbox):
    def fail(_):
        raise RuntimeError("synthetic pre-result failure")

    with pytest.raises(RuntimeError, match="pre-result"):
        driver.main(
            data_dir=sandbox,
            loader=lambda: (object(), {"method_id": "synthetic"}),
            evaluator=fail,
            task_name="provisional_investor_expression_classification",
        )
    saved = json.loads((sandbox / "fit-failure.json").read_text())
    assert saved["task"] == "provisional_investor_expression_classification"
    assert saved["status"] == "failed"


@pytest.mark.parametrize("mismatch", [False, True])
@pytest.mark.parametrize(
    "variant", [None, "balanced", "unbound", "complement", "mixed", "option_mismatch"]
)
def test_expression_array_files_and_annotation_identity(tmp_path, monkeypatch, mismatch, variant):
    """实际读取冻结的数组文件；身份不符仍在拟合前拒绝。"""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(expression_driver, "ROOT", tmp_path)
    monkeypatch.setattr(expression_driver, "DATA", data)
    snapshots = {
        expression_driver.PROTOCOL: '[annotation]\nlabels = ["finance_other", "investor_expression", "nonfinancial"]',
        **{
            name: "synthetic frozen source"
            for name in [
                "src/fund_research/expression.py",
                "src/fund_research/attitude.py",
                "autoresearch/classic-261028-2237/run_expression_research.py",
                "autoresearch/classic-261028-2237/run_attitude_research.py",
                "autoresearch/classic-261028-2237/run_recent_prior_research.py",
                "autoresearch/classic-261028-2237/run_text_baseline_research.py",
                "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
            ]
        },
    }
    samples = [
        dict(
            topic_id=i + 1,
            sample_index=i,
            text=text,
            text_sha256=sha256(text.encode()).hexdigest(),
            split=split,
        )
        for i, (text, split) in enumerate(
            [("synthetic training", "train"), ("synthetic test", "test")]
        )
    ]
    labels = [
        {**row, "annotator": "current_codex_session", "provisional": True, "label": "finance_other"}
        for row in samples
    ]
    if mismatch:
        labels[1]["topic_id"] = 99
    snapshots["data/samples.json"] = json.dumps(samples)
    snapshots["data/annotations.json"] = json.dumps(labels)
    snapshots["data/sample-freeze.json"] = json.dumps(
        {
            "protocol_sha256": sha256(snapshots[expression_driver.PROTOCOL].encode()).hexdigest(),
            "samples_sha256": sha256(snapshots["data/samples.json"].encode()).hexdigest(),
            "rows": 2,
            "train_rows": 1,
            "test_rows": 1,
        }
    )
    snapshots["data/preflight.json"] = json.dumps(
        {
            "text_parameters": driver.attitude.TEXT_PARAMETERS,
            "classifier_parameters": driver.attitude.CLASSIFIER_PARAMETERS,
            "train_ids": [1],
            "test_ids": [2],
        }
    )
    extra = {}
    if variant is not None:
        extra["expression_options"] = {"class_weight": "balanced"}
    if variant in ("complement", "mixed", "option_mismatch"):
        extra["expression_options"] = {"candidate_set": "include_complement"}
    if variant == "mixed":
        extra["expression_options"]["class_weight"] = "balanced"
    if variant not in (None, "unbound"):
        extra["variant_protocol"] = "config/variant.toml"
        snapshots["data/old-result.json"] = "{}"
        snapshots[extra["variant_protocol"]] = "\n".join(
            [
                f'base_protocol_sha256 = "{sha256(snapshots[expression_driver.PROTOCOL].encode()).hexdigest()}"',
                "[classifier]",
                *[f'{key} = "{value}"' for key, value in extra["expression_options"].items()],
                "[source]",
                f'samples_sha256 = "{sha256(snapshots["data/samples.json"].encode()).hexdigest()}"',
                f'annotations_sha256 = "{sha256(snapshots["data/annotations.json"].encode()).hexdigest()}"',
                'previous_result = "data/old-result.json"',
                f'previous_result_sha256 = "{sha256(b"{}").hexdigest()}"',
            ]
        )
    if variant == "option_mismatch":
        extra["expression_options"] = {"class_weight": "balanced"}
    for name, value in snapshots.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    (data / "run-freeze.json").write_text(
        json.dumps(
            {
                "method_id": "synthetic",
                **extra,
                "files": {
                    name: sha256(value.encode()).hexdigest() for name, value in snapshots.items()
                },
            }
        )
    )
    if variant == "unbound":
        with pytest.raises(ValueError, match="未声明变更协议"):
            expression_driver.load_samples()
    elif variant in ("mixed", "option_mismatch"):
        with pytest.raises(ValueError, match="分类选项不符"):
            expression_driver.load_samples()
    elif mismatch:
        with pytest.raises(ValueError, match="身份不符"):
            expression_driver.load_samples()
    else:
        (train, test), freeze = expression_driver.load_samples()
        assert train.topic_id.tolist() == [1]
        assert test.topic_id.tolist() == [2]
        assert freeze["method_id"] == "synthetic"
        assert freeze.get("expression_options", {}) == extra.get("expression_options", {})
        # 明确的新来源不能意外读取默认旧集合；协议也必须在冻结清单中。
        monkeypatch.setattr(expression_driver, "DATA", tmp_path / "unrelated-default")
        (alternate_train, alternate_test), _ = expression_driver.load_samples(
            data / "run-freeze.json", source_dir=data, protocol_path=expression_driver.PROTOCOL
        )
        assert alternate_train.equals(train)
        assert alternate_test.equals(test)
        with pytest.raises(ValueError, match="缺少试标注分类冻结绑定"):
            expression_driver.load_samples(
                data / "run-freeze.json", source_dir=data, protocol_path="unfrozen.toml"
            )


@pytest.fixture
def financial_inputs():
    nav = pd.DataFrame(
        [
            {"fund_code": code, "nav_date": day, "unit_nav": 1 + i / 100}
            for code in ("000001", "000002")
            for i, day in enumerate(pd.date_range("2020-01-01", periods=20))
        ]
    )
    daily = pd.DataFrame(
        [
            {
                "source_date": "2020-01-10",
                "base_nav_date": "2020-01-11",
                "assumed_available_at": "2020-01-11T12:00:00+08:00",
                "event_count": 2,
                "daily_text": "原文重复 原文重复",
                "source_row_present": True,
                "expression_log_posts": 1.0986122886681098,
                "expression_probability_mean": 0.4,
            }
        ]
    )
    protocol = {
        "cohort": {
            "fund_codes": ["000001", "000002"],
            "reserved_from": "2021-01-01",
            "last_target_date": "2020-01-20",
        },
        "source": {"last_training_date": "2020-01-01"},
    }
    return nav, daily, protocol


def test_expression_financial_exact_date_join(financial_inputs):
    samples = financial_driver.build_samples(*financial_inputs)
    assert len(samples) == 2
    assert samples.base_nav_date.dt.strftime("%Y-%m-%d").tolist() == ["2020-01-11"] * 2
    assert samples.target_nav_date.dt.strftime("%Y-%m-%d").tolist() == ["2020-01-12"] * 2
    assert samples.expression_probability_mean.eq(0.4).all()


@pytest.mark.parametrize("change", ["late", "training", "next_day", "zero", "reserved"])
def test_expression_financial_invalid_scope_rejected(financial_inputs, change):
    nav, daily, protocol = financial_inputs
    if change == "late":
        daily["assumed_available_at"] = "2020-01-12T00:00:00+08:00"
    elif change == "training":
        protocol["source"]["last_training_date"] = "2020-01-10"
    elif change == "next_day":
        daily["base_nav_date"] = "2020-01-12"
    elif change == "zero":
        daily["event_count"] = 0
    else:
        protocol["cohort"]["reserved_from"] = "2020-01-15"
    with pytest.raises(ValueError):
        financial_driver.build_samples(nav, daily, protocol)


def test_expression_financial_failure_retains_completed_candidates(monkeypatch):
    outputs = iter(
        [
            {"status": "completed", "oof_predictions": [{"fund_code": "synthetic"}]},
            {"status": "partial", "oof_predictions": [{"fund_code": "partial"}]},
        ]
    )
    monkeypatch.setattr(
        financial_driver.baseline, "evaluate_development", lambda *args, **kwargs: next(outputs)
    )
    result = financial_driver.evaluate_financial(object())
    assert result["status"] == "failed"
    assert len(result["candidates"]) == 2
    assert result["candidates"][0]["oof_predictions"][0]["fund_code"] == "synthetic"
    assert result["candidates"][1]["oof_predictions"][0]["fund_code"] == "partial"
