"""用合成 NAV 验证 recent120_prior 研究脚本，不读取真实行情或运行历史拟合。

synthetic 构造三折及符合 feedback 契约的原价格 OOF；所有输入写入 pytest 临时目录。
测试覆盖原折精确复原、身份和分数漂移拒绝、120 个目标日期与不齐日历日期等权、
单类别概率、方法/冻结缺失以及输出不覆盖。仅合成数据允许调用 DummyClassifier.fit；
脚本通过 importlib 加载，因此导入自身不会触发真实研究主入口。
"""

from __future__ import annotations

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from fund_research import experiment

SPEC = importlib.util.spec_from_file_location(
    "recent_prior_research", Path(__file__).with_name("run_recent_prior_research.py")
)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


@pytest.fixture
def synthetic():
    dates = pd.bdate_range("2018-01-01", periods=241)
    records = []
    for number, fund in enumerate(("000001", "000002")):
        daily = 0.001 * np.sin(np.arange(len(dates)) / (2.7 + number)) + 0.0001
        values = np.cumprod(1 + daily)
        records.extend(
            {"fund_code": fund, "nav_date": day, "unit_nav": float(value)}
            for day, value in zip(dates, values, strict=True)
            if not (fund == "000002" and day in dates[30:80:3])
        )
    nav = pd.DataFrame(records)
    samples = experiment.build_features(nav)
    unique = np.sort(samples.base_nav_date.unique())
    folds, fold_records, cases, metrics, ps = [], [], [], [], []
    for fold_id, start in enumerate((140, 170, 200), start=1):
        train = samples.loc[
            (samples.base_nav_date < unique[start - 1]) & (samples.target_nav_date < unique[start])
        ].copy()
        validation = samples.loc[samples.base_nav_date.isin(unique[start : start + 30])].copy()
        prior = float(train.groupby("target_nav_date").y_up.mean().mean())
        p = np.full(len(validation), prior)
        metric = experiment._metrics(validation.y_up, p, validation.target_nav_date)
        record = {
            "train": experiment._range(train),
            "validation": experiment._range(validation),
            "baseline_p_up": prior,
            "baseline": metric,
        }
        cases.extend(
            experiment._prediction_rows(
                validation,
                p,
                fold_id=fold_id,
                training_range=record["train"],
                baseline_p_up=prior,
                feature_columns=experiment.PRICE_FEATURES,
            )
        )
        folds.append((train, validation))
        fold_records.append(record)
        metrics.append(metric)
        ps.append(p)
    validation = pd.concat([pair[1] for pair in folds])
    baseline = experiment._metrics(validation.y_up, np.concatenate(ps), validation.target_nav_date)
    previous = {
        "status": "completed",
        "evaluation_mode": "development_only",
        "experiment_id": "synthetic",
        "point_in_time_status": "archival_research_only",
        "usage_restriction": "archival_research_only",
        "split": {
            "development": experiment._range(samples),
            "test": {"first_base_date": "2019-01-01"},
        },
        "validation_folds": fold_records,
        "validation_baseline_metrics": baseline,
        "validation_baseline_brier_score": baseline["brier_score"],
        "development_feedback": {
            "evaluation_role": "out_of_fold_development",
            "independent_test": False,
            "direction_threshold": 0.5,
            "status": "completed",
            "features_included": True,
            "feature_stage": "pre_imputation",
        },
        "candidates": [
            {
                "name": "price_only",
                "status": "completed",
                "feedback_status": "completed",
                "feature_columns": experiment.PRICE_FEATURES.copy(),
                "oof_predictions": cases,
            }
        ],
    }
    protocol = {
        "source": {
            "development_last_target_date": dates[-1].date().isoformat(),
            "previous_candidate": "price_only",
            "expected_validation_cases": len(cases),
            "expected_validation_target_dates": validation.target_nav_date.nunique(),
        },
        "candidate": {
            "name": "recent120_prior",
            "estimator": "sklearn.dummy.DummyClassifier",
            "strategy": "prior",
            "recent_target_dates": 120,
            "positive_class": 1,
            "direction_threshold": 0.5,
        },
        "evaluation": {
            "mode": "development_only",
            "status": "development_reuse",
            "primary_metric": "brier_score",
            "weighting": "equal_target_dates",
            "original_frequency_brier": baseline["brier_score"],
            "constant_half_brier": 0.25,
            "usage_restriction": "historical_development_research_only",
            **{
                key: False
                for key in (
                    "promote_automatically",
                    "search_windows",
                    "calibrate_models",
                    "test_predictions",
                    "create_model_artifact",
                )
            },
        },
    }
    provenance = {
        "method_id": "synthetic",
        "script_sha256": "0" * 64,
        "source_result_sha256": "1" * 64,
        "nav_sha256": "2" * 64,
    }
    return nav, previous, protocol, provenance, folds


def test_reconstruct_and_fit_only_three_synthetic_priors(synthetic, monkeypatch):
    nav, previous, protocol, provenance, expected_folds = synthetic
    before = deepcopy(previous)
    checked = driver.development_projection(previous)
    calls = []
    original = DummyClassifier.fit

    def fit(self, x, y, sample_weight=None):
        calls.append((np.asarray(y).copy(), sample_weight.copy()))
        return original(self, x, y, sample_weight=sample_weight)

    monkeypatch.setattr(DummyClassifier, "fit", fit)
    folds = driver.reconstruct_folds(nav, checked, protocol)
    assert calls == []
    result = driver.evaluate_recent_prior(folds, checked, protocol, provenance)
    assert len(calls) == 3
    candidate = result["candidates"][0]
    assert len(candidate["oof_predictions"]) == protocol["source"]["expected_validation_cases"]
    for record, (train, _), (labels, weights) in zip(
        candidate["recent_training_folds"], expected_folds, calls, strict=True
    ):
        dates = np.sort(train.target_nav_date.unique())[-120:]
        recent = train.loc[train.target_nav_date.isin(dates)]
        assert record["n_target_dates"] == len(record["target_dates"]) == 120
        assert record["actual_recent_training_range"] == experiment._range(recent)
        assert record["p_up"] == pytest.approx(recent.groupby("target_nav_date").y_up.mean().mean())
        assert (
            record["target_dates_sha256"]
            == driver.sha256(driver.json_bytes(record["target_dates"])).hexdigest()
        )
        assert sum(weights) == pytest.approx(120)
        np.testing.assert_array_equal(labels, recent.y_up)
        assert record["within_fold_updates"] is False
    assert result["references"]["constant_half"]["overall"]["brier_score"] == 0.25
    assert result["promotion"] == "no_auto_promotion"
    assert result["evaluation_status"] == "development_reuse"
    assert previous == before
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "change", ["label", "return", "feature", "range", "score", "count", "frequency"]
)
def test_identity_drift_rejected_before_any_fit(synthetic, monkeypatch, change):
    nav, previous, protocol, _, _ = synthetic
    row = previous["candidates"][0]["oof_predictions"][0]
    if change == "label":
        row["y_up"] = 1 - row["y_up"]
    elif change == "return":
        row["target_return"] += 0.00001
    elif change == "feature":
        row["features"]["return_1"] += 0.00001
    elif change == "range":
        previous["validation_folds"][0]["train"]["n_rows"] += 1
    elif change == "score":
        previous["validation_folds"][0]["baseline"]["brier_score"] += 0.00001
    elif change == "count":
        protocol["source"]["expected_validation_cases"] += 1
    elif change == "frequency":
        previous["validation_folds"][0]["baseline_p_up"] += 0.00001
    monkeypatch.setattr(
        DummyClassifier, "fit", lambda *a, **k: pytest.fail("preflight must precede fit")
    )
    with pytest.raises(ValueError):
        driver.reconstruct_folds(nav, previous, protocol)


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_probability(label):
    classifier = DummyClassifier(strategy="prior").fit(np.zeros((3, 1)), [label] * 3)
    np.testing.assert_array_equal(driver.up_probability(classifier, np.zeros((4, 1))), [label] * 4)


def test_projection_does_not_read_test_predictions(synthetic):
    _, previous, _, _, _ = synthetic

    class Guard(dict):
        def __getitem__(self, key):
            if key in {"test_predictions", "test_metrics", "model"}:
                pytest.fail("must not read heldout or model")
            return super().__getitem__(key)

    previous = Guard(previous)
    previous["test_predictions"] = object()
    assert driver.development_projection(previous)["status"] == "completed"


def test_later_nav_rejected_and_window_fixed(synthetic):
    nav, previous, protocol, _, _ = synthetic
    later = pd.DataFrame([{"fund_code": "000001", "nav_date": "2019-01-01", "unit_nav": 1.0}])
    with pytest.raises(ValueError, match="裁剪"):
        driver.reconstruct_folds(pd.concat([nav, later]), previous, protocol)
    protocol["candidate"]["recent_target_dates"] = 60
    with pytest.raises(ValueError, match="120"):
        driver.verify_protocol(protocol)


def test_missing_freeze_records_failure_and_refuses_rerun(tmp_path, monkeypatch):
    run = tmp_path / driver.RUN_REL
    run.mkdir(parents=True)
    monkeypatch.setattr(
        DummyClassifier, "fit", lambda *a, **k: pytest.fail("missing freeze must not fit")
    )
    with pytest.raises(FileNotFoundError):
        driver.main(tmp_path)
    failure = run / "recent-prior-failure.json"
    raw = failure.read_bytes()
    assert json.loads(raw)["stage"] == "freeze_and_inputs"
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main(tmp_path)
    assert failure.read_bytes() == raw
    assert not (run / "recent-prior-development.json").exists()


def test_existing_output_refuses_overwrite(tmp_path):
    run = tmp_path / driver.RUN_REL
    run.mkdir(parents=True)
    output = run / "recent-prior-development.json"
    output.write_text("sentinel")
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main(tmp_path)
    assert output.read_text() == "sentinel"
    assert not (run / "recent-prior-failure.json").exists()


@pytest.fixture
def frozen_project(tmp_path, synthetic):
    """仅在临时目录登记一份合成方法和冻结材料，验证真实入口的哈希交接。"""
    nav, previous, protocol, _, _ = synthetic
    files = {
        driver.SCRIPT_REL: Path(driver.__file__).read_text(),
        driver.EXPERIMENT_REL: Path(experiment.__file__).read_text(),
        driver.FEEDBACK_REL: Path(driver.feedback.__file__).read_text(),
    }
    source_path = driver.RUN_REL / "title-development.json"
    nav_path = Path("data/research/title-panel/nav.csv")
    nav_raw = nav.to_csv(index=False).encode()
    previous["code_hash"] = driver.sha256(files[driver.EXPERIMENT_REL].encode()).hexdigest()
    previous_raw = driver.json_bytes(previous)
    protocol["source"].update(
        {
            "previous_result": source_path.as_posix(),
            "previous_result_sha256": driver.sha256(previous_raw).hexdigest(),
            "nav": nav_path.as_posix(),
            "nav_sha256": driver.sha256(nav_raw).hexdigest(),
            "fund_codes": sorted(nav.fund_code.unique().tolist()),
            "reserved_from": "2026-01-01",
        }
    )
    protocol_text = "\n".join(
        f"[{section}]\n"
        + "\n".join(
            f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in fields.items()
        )
        for section, fields in protocol.items()
    )
    files[driver.PROTOCOL_REL] = protocol_text
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    for path, raw in ((source_path, previous_raw), (nav_path, nav_raw)):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(raw)
    identity = {
        "name": "synthetic",
        "hypothesis": "synthetic only",
        "parent_method_id": None,
        "files": {key.as_posix(): value for key, value in files.items()},
    }
    method_id = driver.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    method = {**identity, "method_id": method_id, "recorded_at": "2020-01-01T00:00:00Z"}
    method_path = tmp_path / "data/research/ledger/methods.jsonl"
    method_path.parent.mkdir(parents=True)
    method_path.write_text(json.dumps(method) + "\n")
    freeze = {
        "protocol_path": driver.PROTOCOL_REL.as_posix(),
        "script_path": driver.SCRIPT_REL.as_posix(),
        "method_id": method_id,
        "frozen_at": "2020-01-01T00:00:01Z",
        **{
            name: driver.sha256(files[path].encode()).hexdigest()
            for path, name in (
                (driver.PROTOCOL_REL, "protocol_sha256"),
                (driver.SCRIPT_REL, "script_sha256"),
                (driver.EXPERIMENT_REL, "experiment_code_sha256"),
                (driver.FEEDBACK_REL, "feedback_code_sha256"),
            )
        },
    }
    (tmp_path / driver.RUN_REL / "recent-prior-freeze.json").write_bytes(driver.json_bytes(freeze))
    return tmp_path, protocol, method_path


def test_frozen_input_handoff_crops_before_building(frozen_project, monkeypatch):
    project, expected, _ = frozen_project
    monkeypatch.setattr(
        experiment, "build_features", lambda *a, **k: pytest.fail("load must not build or fit")
    )
    protocol, previous, nav, provenance = driver.load_frozen_inputs(project)
    assert protocol == expected
    assert pd.to_datetime(nav.nav_date).max() == pd.Timestamp(
        expected["source"]["development_last_target_date"]
    )
    assert previous["status"] == "completed"
    assert provenance["source_result_sha256"] == expected["source"]["previous_result_sha256"]


@pytest.mark.parametrize(
    "target",
    ["protocol", "script", "source", "nav", "method_missing", "method_changed", "method_late"],
)
def test_frozen_input_tampering_rejected_before_fit(frozen_project, monkeypatch, target):
    project, protocol, method_path = frozen_project
    paths = {
        "protocol": driver.PROTOCOL_REL,
        "script": driver.SCRIPT_REL,
        "source": Path(protocol["source"]["previous_result"]),
        "nav": Path(protocol["source"]["nav"]),
    }
    if target in paths:
        with (project / paths[target]).open("ab") as handle:
            handle.write(b" ")
    elif target == "method_missing":
        method_path.write_text("")
    else:
        method = json.loads(method_path.read_text())
        if target == "method_changed":
            method["files"][driver.SCRIPT_REL.as_posix()] += "# changed\n"
        else:
            method["recorded_at"] = "2020-01-02T00:00:00Z"
        method_path.write_text(json.dumps(method) + "\n")
    monkeypatch.setattr(
        DummyClassifier, "fit", lambda *a, **k: pytest.fail("invalid freeze must not fit")
    )
    with pytest.raises(ValueError):
        driver.load_frozen_inputs(project)
