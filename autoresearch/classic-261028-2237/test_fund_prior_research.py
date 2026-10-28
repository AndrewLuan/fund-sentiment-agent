"""功能概述：用完整的四基金合成面板测试逐基金先验研究，不读取真实 NAV 或结果。

主要职责：synthetic 生成三折、原价格 OOF 和数学计算的 pooled 先验；验证正式
runner 恰好执行十二个合成 DummyClassifier 拟合，单类别处理、基金映射、固定窗口
和分数正确。frozen_project 在临时目录登记合成方法与冻结文件，覆盖所有哈希交接。
代码库关系：importlib 载入新 runner 及其复用的旧函数，原文件不修改；pytest
monkeypatch 在失败路径禁止 fit，并用 Guard 阻止读取测试指标。FileLock 测试同步
验证第二次执行被拒绝，不启动线程或真实研究。
输入输出与副作用：只写 pytest 临时目录；当前目录真实结果、冻结、账本均不访问。
断言包括输入不可变、全量检查先于 fit、源代码/登记/数据漂移拒绝、独占结果和失败，
以及载入先裁剪、禁止重做 80/20 切分的行为边界。
"""

from __future__ import annotations

import importlib.util
import json
import tomllib
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from filelock import FileLock, Timeout
from sklearn.dummy import DummyClassifier

from fund_research import experiment

SPEC = importlib.util.spec_from_file_location(
    "fund_prior_research_tests_driver", Path(__file__).with_name("run_fund_prior_research.py")
)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


@pytest.fixture
def synthetic():
    dates = pd.bdate_range(end="2021-03-17", periods=781)
    records = []
    for index, fund in enumerate(driver.FUNDS):
        daily = (
            np.full(len(dates), 0.001)
            if index == 0
            else np.full(len(dates), -0.001)
            if index == 1
            else 0.001 * np.sin(np.arange(len(dates)) / (2.7 + index)) + 0.0001
        )
        values = np.cumprod(1 + daily)
        records.extend(
            {"fund_code": fund, "nav_date": day, "unit_nav": round(float(value), 4)}
            for day, value in zip(dates, values, strict=True)
        )
    nav = pd.DataFrame(records)
    samples = experiment.build_features(nav)
    unique = np.sort(samples.base_nav_date.unique())
    assert len(unique) == 775
    folds, fold_records, price_cases, pooled_cases, windows, pooled_scores, baseline_ps, pool_ps = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for fold_id, start in enumerate((196, 389, 582), 1):
        train = samples.loc[
            (samples.base_nav_date < unique[start - 1]) & (samples.target_nav_date < unique[start])
        ].copy()
        validation = samples.loc[samples.base_nav_date.isin(unique[start : start + 193])].copy()
        baseline = float(train.groupby("target_nav_date").y_up.mean().mean())
        p = np.full(len(validation), baseline)
        record = {
            "train": experiment._range(train),
            "validation": experiment._range(validation),
            "baseline_p_up": baseline,
            "baseline": experiment._metrics(validation.y_up, p, validation.target_nav_date),
        }
        price_cases.extend(
            experiment._prediction_rows(
                validation,
                p,
                fold_id=fold_id,
                training_range=record["train"],
                baseline_p_up=baseline,
                feature_columns=experiment.PRICE_FEATURES,
            )
        )
        recent_dates = np.sort(train.target_nav_date.unique())[-120:]
        recent = train.loc[train.target_nav_date.isin(recent_dates)]
        q = float(recent.groupby("target_nav_date").y_up.mean().mean())
        qp = np.full(len(validation), q)
        day_strings = [pd.Timestamp(day).date().isoformat() for day in recent_dates]
        windows.append(
            {
                "fold_id": fold_id,
                "target_dates": day_strings,
                "target_dates_sha256": driver.sha256(
                    driver.prior.json_bytes(day_strings)
                ).hexdigest(),
                "original_training_range": record["train"],
                "actual_recent_training_range": experiment._range(recent),
                "n_target_dates": 120,
                "training_weight_sum": 120.0,
                "classes": [0, 1],
                "p_up": q,
                "within_fold_updates": False,
            }
        )
        pooled_cases.extend(
            experiment._prediction_rows(
                validation,
                qp,
                fold_id=fold_id,
                training_range=record["train"],
                baseline_p_up=baseline,
            )
        )
        pooled_scores.append(experiment._metrics(validation.y_up, qp, validation.target_nav_date))
        folds.append((train, validation))
        fold_records.append(record)
        baseline_ps.append(p)
        pool_ps.append(qp)
    combined = pd.concat([v for _, v in folds])
    baseline_metrics = experiment._metrics(
        combined.y_up, np.concatenate(baseline_ps), combined.target_nav_date
    )
    pool_metrics = experiment._metrics(
        combined.y_up, np.concatenate(pool_ps), combined.target_nav_date
    )
    previous = {
        "status": "completed",
        "evaluation_mode": "development_only",
        "experiment_id": "synthetic",
        "code_hash": "0" * 64,
        "point_in_time_status": "historical_archive_assumption",
        "usage_restriction": "archival_research_only",
        "split": {
            "development": experiment._range(samples),
            "test": {"first_base_date": "2021-03-18"},
        },
        "validation_folds": fold_records,
        "validation_baseline_metrics": baseline_metrics,
        "validation_baseline_brier_score": baseline_metrics["brier_score"],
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
                "oof_predictions": price_cases,
            }
        ],
    }
    pooled = deepcopy(previous)
    pooled.update(evaluation_status="development_reuse", provenance={})
    pooled["development_feedback"].update(features_included=False, feature_stage=None)
    pooled["candidates"] = [
        {
            "name": "recent120_prior",
            "status": "completed",
            "feedback_status": "completed",
            "feature_columns": [],
            "oof_predictions": pooled_cases,
            "recent_target_dates": 120,
            "recent_training_folds": windows,
            "folds": pooled_scores,
            "validation_metrics": pool_metrics,
        }
    ]
    project = Path(__file__).resolve().parents[2]
    protocol = tomllib.loads((project / driver.PROTOCOL_REL).read_text())
    protocol["evaluation"].update(
        original_frequency_brier=baseline_metrics["brier_score"],
        pooled_recent120_brier=pool_metrics["brier_score"],
    )
    provenance = {
        "method_id": "synthetic",
        "script_sha256": "1" * 64,
        "source_result_sha256": "2" * 64,
        "pooled_result_sha256": "3" * 64,
        "nav_sha256": "4" * 64,
    }
    return nav, previous, pooled, protocol, provenance, folds


def test_exact_windows_twelve_fits_and_fund_probabilities(synthetic, monkeypatch):
    nav, previous, pooled, protocol, provenance, expected_folds = synthetic
    before = deepcopy((previous, pooled, protocol))
    calls = []
    original_fit = DummyClassifier.fit

    def fit(self, x, y, sample_weight=None):
        calls.append((np.asarray(y).copy(), sample_weight.copy()))
        return original_fit(self, x, y, sample_weight=sample_weight)

    monkeypatch.setattr(DummyClassifier, "fit", fit)
    previous = driver.prior.development_projection(previous)
    pooled = driver.pooled_projection(pooled)
    folds = driver.prior.reconstruct_folds(nav, previous, protocol)
    assert calls == []
    result = driver.evaluate_fund_prior(folds, previous, pooled, protocol, provenance)
    assert len(calls) == 12
    candidate = result["candidates"][0]
    cases = pd.DataFrame(candidate["oof_predictions"])
    assert len(cases) == 2316 and cases.target_nav_date.nunique() == 579
    assert cases.loc[cases.fund_code == "000001", "p_up"].eq(1).all()
    assert cases.loc[cases.fund_code == "000051", "p_up"].eq(0).all()
    for fold_id, ((train, _), window) in enumerate(
        zip(expected_folds, candidate["fund_training_folds"], strict=True), 1
    ):
        selected = np.sort(train.target_nav_date.unique())[-120:]
        assert window["within_fold_updates"] is False
        assert window["target_dates"] == [pd.Timestamp(d).date().isoformat() for d in selected]
        for index, record in enumerate(window["fund_priors"]):
            group = train.loc[
                train.target_nav_date.isin(selected) & train.fund_code.eq(record["fund_code"])
            ]
            y, w = calls[(fold_id - 1) * 4 + index]
            np.testing.assert_array_equal(y, group.y_up)
            np.testing.assert_array_equal(w, np.ones(120))
            assert record["p_up"] == pytest.approx(group.y_up.mean())
            assert record["training_range"] == experiment._range(group)
            assert (
                cases.loc[
                    (cases.fold_id == fold_id) & cases.fund_code.eq(record["fund_code"]), "p_up"
                ].nunique()
                == 1
            )
    assert synthetic[1:4] == before
    assert result["references"]["constant_half"]["overall"]["brier_score"] == 0.25
    assert (
        result["promotion"] == "no_auto_promotion"
        and result["evaluation_status"] == "development_reuse"
    )
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "change",
    [
        "last_window_missing_fund",
        "last_window_duplicate",
        "purge",
        "pooled_probability",
        "pooled_label",
        "pooled_dates",
        "pooled_score",
        "count",
        "window",
        "funds",
    ],
)
def test_preflight_all_folds_before_fit(synthetic, monkeypatch, change):
    _, previous, pooled, protocol, provenance, folds = synthetic
    pooled = driver.pooled_projection(pooled)
    train, validation = folds[-1]
    if change == "last_window_missing_fund":
        last = train.index[-1]
        train.loc[last, "fund_code"] = "unexpected"
    elif change == "last_window_duplicate":
        indices = train.loc[train.fund_code.eq(driver.FUNDS[0])].index[-2:]
        train.loc[indices[-1], "target_nav_date"] = train.loc[indices[0], "target_nav_date"]
    elif change == "purge":
        train.loc[train.index[-1], "target_nav_date"] = validation.base_nav_date.min()
    elif change == "pooled_probability":
        pooled["candidates"][0]["oof_predictions"][-1]["p_up"] += 0.01
    elif change == "pooled_label":
        pooled["candidates"][0]["oof_predictions"][-1]["y_up"] ^= 1
    elif change == "pooled_dates":
        pooled["candidates"][0]["recent_training_folds"][-1]["target_dates"][-1] = "2021-03-17"
    elif change == "pooled_score":
        pooled["candidates"][0]["validation_metrics"]["brier_score"] += 0.01
    elif change == "count":
        protocol["source"]["expected_validation_cases"] -= 1
    elif change == "window":
        protocol["candidate"]["recent_target_dates"] = 60
    else:
        protocol["source"]["fund_codes"] = driver.FUNDS[:3]
    monkeypatch.setattr(
        DummyClassifier, "fit", lambda *a, **k: pytest.fail("must reject before any fit")
    )
    with pytest.raises(ValueError):
        driver.evaluate_fund_prior(folds, previous, pooled, protocol, provenance)


def test_projection_excludes_test_metrics(synthetic):
    class Guard(dict):
        def __getitem__(self, key):
            if key in {"test_predictions", "test_metrics", "model"}:
                pytest.fail("heldout access")
            return super().__getitem__(key)

    for source, function in [
        (synthetic[1], driver.prior.development_projection),
        (synthetic[2], driver.pooled_projection),
    ]:
        source = Guard(source)
        source["test_predictions"] = object()
        assert function(source)["status"] == "completed"


@pytest.fixture
def frozen_project(tmp_path, synthetic):
    nav, previous, pooled, protocol, _, _ = synthetic
    nav = pd.concat(
        [
            nav,
            pd.DataFrame(
                [
                    {"fund_code": fund, "nav_date": pd.Timestamp("2021-03-18"), "unit_nav": 1.0}
                    for fund in driver.FUNDS
                ]
            ),
        ]
    )
    nav_raw = nav.to_csv(index=False).encode()
    previous_raw = driver.prior.json_bytes(previous)
    source = protocol["source"]
    source.update(
        previous_result_sha256=driver.sha256(previous_raw).hexdigest(),
        nav_sha256=driver.sha256(nav_raw).hexdigest(),
        original_experiment_code_sha256=previous["code_hash"],
    )
    pooled["provenance"] = {
        "experiment_code_sha256": previous["code_hash"],
        "source_result_sha256": source["previous_result_sha256"],
        "nav_sha256": source["nav_sha256"],
    }
    pooled_raw = driver.prior.json_bytes(pooled)
    source["pooled_result_sha256"] = driver.sha256(pooled_raw).hexdigest()
    project = Path(__file__).resolve().parents[2]
    snapshots = {path.as_posix(): (project / path).read_text() for path in driver.CODE_PATHS}
    snapshots[driver.PROTOCOL_REL.as_posix()] = "\n".join(
        f"[{section}]\n"
        + "\n".join(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in values.items())
        for section, values in protocol.items()
    )
    for relative, text in snapshots.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for key, raw in [
        ("nav", nav_raw),
        ("previous_result", previous_raw),
        ("pooled_result", pooled_raw),
    ]:
        path = tmp_path / source[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    identity = {
        "name": "synthetic",
        "hypothesis": "synthetic only",
        "files": snapshots,
        "parent_method_id": None,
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
            key: driver.sha256(snapshots[path.as_posix()].encode()).hexdigest()
            for path, key in {driver.PROTOCOL_REL: "protocol_sha256", **driver.CODE_PATHS}.items()
        },
    }
    (tmp_path / driver.RUN_REL / "fund-prior-freeze.json").write_bytes(
        driver.prior.json_bytes(freeze)
    )
    return tmp_path, method_path, protocol


def test_load_frozen_handoff_crops_before_feature_build(frozen_project, monkeypatch):
    project, _, expected = frozen_project
    monkeypatch.setattr(
        experiment, "build_features", lambda *a, **k: pytest.fail("load must not build")
    )
    monkeypatch.setattr(DummyClassifier, "fit", lambda *a, **k: pytest.fail("load must not fit"))
    protocol, previous, pooled, nav, provenance = driver.load_frozen_inputs(project)
    assert protocol == expected
    assert pd.to_datetime(nav.nav_date).max() == pd.Timestamp("2021-03-17")
    assert previous["code_hash"] != provenance["experiment_code_sha256"]
    assert pooled["candidates"][0]["name"] == "recent120_prior"


@pytest.mark.parametrize(
    "target",
    [
        "protocol",
        "runner",
        "helper",
        "experiment",
        "feedback",
        "models",
        "nav",
        "previous_result",
        "pooled_result",
        "method_missing",
        "method_changed",
        "method_late",
        "method_identity",
    ],
)
def test_frozen_input_tamper_rejected_before_fit(frozen_project, monkeypatch, target):
    project, method_path, protocol = frozen_project
    paths = {
        "protocol": driver.PROTOCOL_REL,
        "runner": driver.SCRIPT_REL,
        "helper": driver.HELPER_REL,
        "experiment": driver.EXPERIMENT_REL,
        "feedback": driver.FEEDBACK_REL,
        "models": driver.MODELS_REL,
        **{k: Path(protocol["source"][k]) for k in ("nav", "previous_result", "pooled_result")},
    }
    if target in paths:
        with (project / paths[target]).open("ab") as handle:
            handle.write(b" ")
    elif target == "method_missing":
        method_path.write_text("")
    else:
        method = json.loads(method_path.read_text())
        if target == "method_changed":
            method["files"][driver.HELPER_REL.as_posix()] += "# changed\n"
        elif target == "method_late":
            method["recorded_at"] = "2020-01-02T00:00:00Z"
        else:
            method["hypothesis"] = "changed identity"
        method_path.write_text(json.dumps(method) + "\n")
    monkeypatch.setattr(DummyClassifier, "fit", lambda *a, **k: pytest.fail("tamper must not fit"))
    with pytest.raises(ValueError):
        driver.load_frozen_inputs(project)


@pytest.mark.parametrize("kind", ["fund-prior-development.json", "fund-prior-failure.json"])
def test_existing_output_immutable(tmp_path, kind):
    run = tmp_path / driver.RUN_REL
    run.mkdir(parents=True)
    output = run / kind
    output.write_text("sentinel")
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main(tmp_path)
    assert output.read_text() == "sentinel"


def test_missing_freeze_records_failure_and_blocks_rerun(tmp_path, monkeypatch):
    run = tmp_path / driver.RUN_REL
    run.mkdir(parents=True)
    monkeypatch.setattr(
        DummyClassifier, "fit", lambda *a, **k: pytest.fail("missing freeze must not fit")
    )
    with pytest.raises(FileNotFoundError):
        driver.main(tmp_path)
    failure = run / "fund-prior-failure.json"
    raw = failure.read_bytes()
    assert json.loads(raw)["stage"] == "freeze_and_inputs"
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main(tmp_path)
    assert failure.read_bytes() == raw


def test_lock_blocks_second_runner_without_fit_or_failure(tmp_path, monkeypatch):
    run = tmp_path / driver.RUN_REL
    run.mkdir(parents=True)
    monkeypatch.setattr(
        driver, "load_frozen_inputs", lambda *a: pytest.fail("locked run must not load")
    )
    with FileLock(str(run / "fund-prior-run.lock"), timeout=0):
        with pytest.raises(Timeout):
            driver.main(tmp_path)
    assert not (run / "fund-prior-failure.json").exists()
    assert not (run / "fund-prior-development.json").exists()


def test_synthetic_main_writes_one_result_only(frozen_project):
    project, _, _ = frozen_project
    driver.main(project)
    output = project / driver.RUN_REL / "fund-prior-development.json"
    raw = output.read_bytes()
    assert json.loads(raw)["candidates"][0]["name"] == "fund_recent120_prior"
    with pytest.raises(ValueError, match="拒绝重跑"):
        driver.main(project)
    assert output.read_bytes() == raw
