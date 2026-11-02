"""功能概述：使用临时目录的44份微型合成CSV验证冻结文本研究入口。

主要职责：fixture生成价格、来源、审计、方法和冻结；验证身份漂移、完整来源、
时间守卫、同样本配对、预算失败保留及独占运行。所有文本和价格均现场构造。
另验证显式两折与40日验证窗口配置传入两个候选，仍满足120日训练及标签purge。
显式文本C只传给文本组合候选，结果记录实际参数，价格对照保持1.0。
代码库关系：动态载入相邻driver，复用项目特征/指标及已有原型；不读真实NAV、
语料或实验结果，仅拟合合成资料，不改生产/冻结文件，不调用网络或模型API。
输入输出与副作用：仅pytest tmp_path持久化；同步FileLock与假时钟测试不启动线程。
合成中存在2021年额外行仅用于证明先裁剪再build_features，不是解封真实留出。
"""

from __future__ import annotations

import csv
import importlib.util
import json
import time
import tomllib
from hashlib import md5, sha256
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from filelock import FileLock, Timeout

from fund_research import experiment, models

SPEC = importlib.util.spec_from_file_location(
    "text_baseline_research_tests", Path(__file__).with_name("run_text_baseline_research.py")
)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)
PROJECT = Path(__file__).resolve().parents[2]


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(driver.prior.json_bytes(value))
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(
        requests.sessions.Session,
        "request",
        lambda *args, **kwargs: pytest.fail("network forbidden"),
    )


@pytest.fixture
def frozen(tmp_path):
    run = tmp_path / driver.RUN_REL
    run.mkdir(parents=True)
    for rel in driver.CODE_PATHS:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((PROJECT / rel).read_bytes())
    protocol_text = (PROJECT / driver.PROTOCOL_REL).read_text()
    protocol = tomllib.loads(protocol_text)
    all_business = pd.bdate_range("2019-01-02", "2021-03-16")
    base_dates = all_business[np.linspace(0, len(all_business) - 1, 535).astype(int)]
    days = (
        pd.bdate_range(end="2019-01-01", periods=6)
        .append(base_dates)
        .append(pd.DatetimeIndex(["2021-03-17", "2021-03-18", "2021-03-19"]))
    )
    rows = []
    for j, fund in enumerate(driver.FUNDS):
        values = np.cumprod(1 + 0.004 * np.sin(np.arange(len(days)) / (3.1 + j)))
        rows.extend(
            {"fund_code": fund, "nav_date": day, "unit_nav": float(value)}
            for day, value in zip(days, values, strict=True)
        )
    nav_path = tmp_path / protocol["cohort"]["nav"]
    nav_path.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(nav_path, index=False)
    nav_hash = sha256(nav_path.read_bytes()).hexdigest()
    nav = pd.read_csv(nav_path, dtype={"fund_code": str})
    nav = nav.loc[pd.to_datetime(nav.nav_date) <= pd.Timestamp("2021-03-17")]
    prices = experiment.build_features(nav)
    prices = (
        prices.loc[prices.base_nav_date >= pd.Timestamp("2019-01-02")].copy().reset_index(drop=True)
    )
    folds = driver.prototype.make_folds(
        prices.assign(daily_text="", source_row_present=True), min_train_dates=120
    )
    preflight = {
        "experiment_code_sha256": driver.RUNTIME_HASHES[Path("src/fund_research/experiment.py")],
        "nav_sha256": nav_hash,
        "samples_sha256": experiment._frame_hash(prices),
        "sample_range": experiment._range(prices),
        "fit_executed": False,
        "outcome_metrics_calculated": False,
        "folds": [
            {
                "fold_id": i,
                "train": experiment._range(train),
                "validation": experiment._range(val),
                "train_sha256": experiment._frame_hash(
                    prices.loc[train.index, driver.PRICE_COLUMNS]
                ),
                "validation_sha256": experiment._frame_hash(
                    prices.loc[val.index, driver.PRICE_COLUMNS]
                ),
            }
            for i, (train, val) in enumerate(folds, 1)
        ],
    }
    preflight_ref = put_json(tmp_path / driver.PREFLIGHT_REL, preflight)
    source_dir = tmp_path / "data/research/synthetic-text-source"
    source_dir.mkdir(parents=True)
    source_records, audit_records, raw_files, inventory_files = [], [], [], []
    for index in range(44):
        filename = f"600{index:03d}_合成{index}_complete.csv"
        stream = StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["Date", "Text"])
        writer.writerows(
            (day.date().isoformat(), f"合成{index} 快跑 快跑" if j % 2 else f"合成{index} 关注复苏")
            for j, day in enumerate(pd.date_range("2019-01-01", "2023-12-31"))
        )
        raw = stream.getvalue().encode()
        path = source_dir / filename
        path.write_bytes(raw)
        fingerprint = {
            "bytes": len(raw),
            "md5": md5(raw).hexdigest(),
            "sha256": sha256(raw).hexdigest(),
        }
        inventory_files.append(
            {"filename": filename, "declared_bytes": len(raw), "declared_md5": fingerprint["md5"]}
        )
        source_records.append(
            {
                "filename": filename,
                "path": str(path),
                "status": "downloaded_unparsed",
                **fingerprint,
            }
        )
        report = {
            "filename": filename,
            "status": "completed_structural_audit_only",
            "scan_complete": True,
            "source_unchanged": True,
            "errors": [],
            "invalid_record_count": 0,
            "missing_dates": [],
            "source_before": fingerprint,
            "source_after": fingerprint,
            "data_records": 1826,
            "temporal_integrity": {"status": "unverified"},
        }
        report_ref = put_json(source_dir / "audit" / (filename + ".json"), report)
        audit_records.append(
            {
                "filename": filename,
                "status": "completed_structural_audit_only",
                "source_path": str(path),
                "source_sha256": fingerprint["sha256"],
                "audit_path": report_ref["path"],
                "audit_sha256": report_ref["sha256"],
            }
        )
        raw_files.append(
            {
                "filename": filename,
                "path": str(path),
                "sha256": fingerprint["sha256"],
                "audit_path": report_ref["path"],
                "audit_sha256": report_ref["sha256"],
            }
        )
    # 清单故意倒序，研究连接必须按原文件名排序而非使用清单顺序。
    metadata = put_json(source_dir / "metadata.json", {"id": 17769344, "synthetic": True})
    inventory = put_json(
        source_dir / "inventory.json",
        {
            "record_id": 17769344,
            "raw_metadata_sha256": metadata["sha256"],
            "files": inventory_files[::-1],
        },
    )
    source = put_json(
        source_dir / "source-manifest.json",
        {
            "status": "downloaded_unparsed",
            "protocol_sha256": "a" * 64,
            "completed_at": "2024-01-01T00:00:00Z",
            "records": source_records,
            "temporal_integrity": {"status": "unverified"},
        },
    )
    audit = put_json(
        source_dir / "audit/manifest.json",
        {
            "status": "completed_structural_audit_only",
            "protocol_sha256": "a" * 64,
            "source_manifest_sha256": source["sha256"],
            "source_manifest_unchanged": True,
            "files": audit_records,
            "temporal_integrity": {"status": "unverified"},
        },
    )
    assessment = put_json(
        source_dir / "assessment.json",
        {
            "kind": "zenodo-collection-research-assessment",
            "record_id": 17769344,
            "source_manifest_sha256": source["sha256"],
            "audit_manifest_sha256": audit["sha256"],
            "temporal_integrity": {
                "status": "unverified",
                "reason": "synthetic fixture only",
                "evidence_refs": ["synthetic review"],
            },
            "assessed_at": "2024-01-02T00:00:00Z",
            "archive_research_permitted": True,
            "limitations": ["synthetic"],
            "bounded_review_refs": ["synthetic"],
        },
    )
    for old, new in (
        (protocol["cohort"]["nav_sha256"], nav_hash),
        (protocol["cohort"]["prefit_sample_sha256"], preflight["samples_sha256"]),
        (protocol["source"]["metadata_sha256"], metadata["sha256"]),
        (protocol["source"]["inventory_sha256"], inventory["sha256"]),
    ):
        protocol_text = protocol_text.replace(old, new)
    protocol_path = tmp_path / driver.PROTOCOL_REL
    protocol_path.parent.mkdir(parents=True)
    protocol_path.write_text(protocol_text)
    paths = [driver.PROTOCOL_REL, driver.PREFLIGHT_REL, *driver.CODE_PATHS]
    files = {path.as_posix(): (tmp_path / path).read_text() for path in paths}
    identity = {
        "name": "synthetic text research",
        "hypothesis": "synthetic only",
        "files": files,
        "parent_method_id": None,
    }
    method_id = sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    method = models.Method(method_id=method_id, recorded_at="2024-01-03T00:00:00Z", **identity)
    ledger = tmp_path / "data/research/ledger/methods.jsonl"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(json.dumps(method.model_dump(mode="json"), ensure_ascii=False) + "\n")
    freeze = {
        "kind": "text-baseline-research-freeze",
        "status": "frozen",
        "frozen_at": "2024-01-04T00:00:00Z",
        "protocol_path": driver.PROTOCOL_REL.as_posix(),
        "preflight_path": driver.PREFLIGHT_REL.as_posix(),
        "protocol_sha256": sha256(protocol_path.read_bytes()).hexdigest(),
        "preflight_sha256": preflight_ref["sha256"],
        "method_id": method_id,
        "method_snapshot_sha256": sha256(
            driver.prior.json_bytes(method.model_dump(mode="json"))
        ).hexdigest(),
        **{
            key: sha256((tmp_path / path).read_bytes()).hexdigest()
            for path, key in driver.CODE_PATHS.items()
        },
        "artifacts": {
            "metadata": metadata,
            "inventory": inventory,
            "source": source,
            "audit": audit,
            "assessments": [assessment],
        },
        "raw_files": raw_files,
    }
    put_json(run / "text-baseline-freeze.json", freeze)
    return tmp_path, freeze, prices


def test_synthetic_complete_pipeline_uses_identical_cases_and_crops_before_features(
    frozen, monkeypatch
):
    project, _, _ = frozen
    seen = []
    original = experiment.build_features

    def capture(nav):
        seen.append(pd.to_datetime(nav.nav_date).max())
        return original(nav)

    monkeypatch.setattr(experiment, "build_features", capture)
    result = driver.main(project)
    assert seen == [pd.Timestamp("2021-03-17")]
    assert result["status"] == "completed"
    assert result["split"]["test"] == {"first_base_date": "2021-03-18"}
    assert result["split"]["new_test_split"] is False
    assert result["sentiment_time_mode"] == "archive_assumption"
    assert result["usage_restriction"] == "archival_research_only"
    assert [len(candidate["oof_predictions"]) for candidate in result["candidates"]] == [1596, 1596]
    assert all(
        set(candidate["per_fund_validation_metrics"]) == set(driver.FUNDS)
        for candidate in result["candidates"]
    )
    assert all(
        "daily_text" not in row and "features" not in row
        for candidate in result["candidates"]
        for row in candidate["oof_predictions"]
    )
    with pytest.raises(ValueError, match="运行痕迹"):
        driver.main(project)
    assert not (project / driver.RUN_REL / "text-baseline-failure.json").exists()


def test_fixed_all44_order_exact_previous_day_and_duplicates(frozen):
    project, _, prices = frozen
    contract = driver.load_frozen_contract(project)
    daily = driver.load_daily_text(project, contract, prices.base_nav_date, time.monotonic() + 60)
    pieces = daily["2019-01-02"].split("\n")
    assert len(pieces) == 44
    assert pieces[0] == "合成0 快跑 快跑" and pieces[-1] == "合成43 快跑 快跑"
    samples = driver.attach_text(prices, daily, contract["provenance"])
    first = samples.loc[samples.base_nav_date == pd.Timestamp("2019-01-02")]
    assert set(first.daily_text) == {daily["2019-01-01"]}
    assert first.source_row_present.eq(True).all()
    assert (
        "source_row_present"
        not in driver.prototype.build_pipeline().named_steps["features"].transformers[0][2]
    )


@pytest.mark.parametrize(
    "target", ["protocol", "preflight", "driver", "prototype", "experiment", "method", "raw"]
)
def test_drift_fails_before_fit_and_blocks_second_run(frozen, monkeypatch, target):
    project, freeze, _ = frozen
    paths = {
        "protocol": driver.PROTOCOL_REL,
        "preflight": driver.PREFLIGHT_REL,
        "driver": driver.SCRIPT_REL,
        "prototype": driver.PROTOTYPE_REL,
        "experiment": Path("src/fund_research/experiment.py"),
        "method": Path("data/research/ledger/methods.jsonl"),
        "raw": Path(freeze["raw_files"][0]["path"]),
    }
    path = paths[target]
    path = path if path.is_absolute() else project / path
    if target == "method":
        record = json.loads(path.read_text())
        record["hypothesis"] = "changed"
        path.write_text(json.dumps(record))
    else:
        with path.open("ab") as stream:
            stream.write(b" ")
    monkeypatch.setattr(
        driver.prototype,
        "evaluate_development",
        lambda *args, **kwargs: pytest.fail("fit forbidden"),
    )
    with pytest.raises(ValueError):
        driver.main(project)
    failure = json.loads((project / driver.RUN_REL / "text-baseline-failure.json").read_text())
    assert failure["status"] == "failed"
    assert (project / driver.RUN_REL / "text-baseline-started.json").exists()
    with pytest.raises(ValueError, match="运行痕迹"):
        driver.main(project)


@pytest.mark.parametrize("change", ["challenge", "permission", "wrong_audit", "no_assessment"])
def test_final_assessment_is_required_and_cannot_override_guard(frozen, change):
    project, freeze, _ = frozen
    ref = freeze["artifacts"]["assessments"][0]
    value = json.loads(Path(ref["path"]).read_text())
    if change == "challenge":
        value["temporal_integrity"]["status"] = "challenged"
    elif change == "permission":
        value["archive_research_permitted"] = False
    elif change == "wrong_audit":
        value["audit_manifest_sha256"] = "0" * 64
    else:
        freeze["artifacts"]["assessments"] = []
    ref.update(put_json(Path(ref["path"]), value))
    put_json(project / driver.RUN_REL / "text-baseline-freeze.json", freeze)
    with pytest.raises(ValueError):
        driver.load_frozen_contract(project)


@pytest.mark.parametrize("change", ["omit_file", "audit_partial", "raw_pin", "label_hash"])
def test_all_sources_and_full_fold_identity_required(frozen, change):
    project, _, prices = frozen
    contract = driver.load_frozen_contract(project)
    if change == "label_hash":
        contract["preflight"]["folds"][2]["validation_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="身份改变"):
            driver.load_price_samples(project, contract)
        return
    if change == "omit_file":
        contract["source"]["records"].pop()
    elif change == "audit_partial":
        contract["audit"]["files"][0]["status"] = "partial"
    else:
        contract["freeze"]["raw_files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        driver.load_daily_text(project, contract, prices.base_nav_date, time.monotonic() + 60)


def test_missing_daily_source_and_left_join_nan_are_rejected(frozen, monkeypatch):
    project, _, prices = frozen
    contract = driver.load_frozen_contract(project)
    with pytest.raises(ValueError, match="来源缺行"):
        driver.attach_text(prices, {}, contract["provenance"])
    daily = {
        day.date().isoformat(): "合成" for day in prices.base_nav_date - np.timedelta64(1, "D")
    }
    original = experiment._add_sentiment

    def missing_row(samples, sidecar, **kwargs):
        return original(samples, sidecar.iloc[1:], **kwargs)

    monkeypatch.setattr(experiment, "_add_sentiment", missing_row)
    with pytest.raises(ValueError, match="未完整覆盖"):
        driver.attach_text(prices, daily, contract["provenance"])


def test_deadline_after_returned_candidate_stops_next_fit_and_keeps_cases(frozen, monkeypatch):
    project, _, prices = frozen
    contract = driver.load_frozen_contract(project)
    daily = {
        day.date().isoformat(): "合成文字" for day in prices.base_nav_date - np.timedelta64(1, "D")
    }
    samples = driver.attach_text(prices, daily, contract["provenance"])
    calls, expired = [], False
    original = driver.prototype.evaluate_development

    def expire_after(*args, **kwargs):
        nonlocal expired
        calls.append(kwargs["include_text"])
        result = original(*args, **kwargs)
        expired = True
        return result

    def check(deadline):
        if expired:
            raise TimeoutError("synthetic deadline")

    monkeypatch.setattr(driver.prototype, "evaluate_development", expire_after)
    monkeypatch.setattr(driver.collection, "check_time", check)
    result = driver.evaluate(samples, contract, time.monotonic() + 60)
    assert calls == [False]
    assert result["status"] == "failed"
    assert result["error"]["error_type"] == "TimeoutError"
    assert len(result["candidates"][0]["oof_predictions"]) == 1596
    assert result["comparison"] is None


@pytest.mark.parametrize("validation_dates", [None, 40])
@pytest.mark.parametrize("text_c", [1.0, 0.1])
def test_explicit_two_folds_used_by_both_candidates_with_label_purge(
    frozen, validation_dates, text_c
):
    project, _, prices = frozen
    contract = driver.load_frozen_contract(project)
    contract["protocol"]["evaluation"].update(n_splits=2, min_train_dates=120)
    if text_c != 1.0:
        contract["protocol"]["candidate"]["text_logistic_c"] = text_c
    if validation_dates is not None:
        contract["protocol"]["evaluation"]["validation_dates"] = validation_dates
    daily = {
        day.date().isoformat(): "合成文字" for day in prices.base_nav_date - np.timedelta64(1, "D")
    }
    samples = driver.attach_text(prices, daily, contract["provenance"])
    expected = driver.prototype.make_folds(
        samples, n_splits=2, min_train_dates=120, validation_dates=validation_dates
    )
    result = driver.evaluate(samples, contract, time.monotonic() + 60)
    assert result["status"] == "completed"
    assert len(result["validation_folds"]) == 2
    assert result["candidates"][0]["classifier_parameters"]["C"] == 1.0
    assert result["candidates"][0]["text_parameters"] is None
    assert result["candidates"][1]["classifier_parameters"]["C"] == text_c
    assert result["candidates"][1]["text_parameters"] == json.loads(
        json.dumps(driver.prototype.TEXT_PARAMETERS)
    )
    for candidate in result["candidates"]:
        assert len(candidate["folds"]) == 2
        assert len(candidate["oof_predictions"]) == sum(len(val) for _, val in expected)
        for fold, (train, val) in zip(candidate["folds"], expected, strict=True):
            assert fold["train"] == experiment._range(train)
            assert fold["validation"] == experiment._range(val)
            assert train.target_nav_date.max() < val.base_nav_date.min()
            assert train.base_nav_date.nunique() >= 120
            if validation_dates is not None:
                assert val.base_nav_date.nunique() == validation_dates


def test_missing_freeze_and_preexisting_lock_never_fit(tmp_path, monkeypatch):
    run = tmp_path / driver.RUN_REL
    run.mkdir(parents=True)
    monkeypatch.setattr(
        driver.prototype,
        "evaluate_development",
        lambda *args, **kwargs: pytest.fail("fit forbidden"),
    )
    with FileLock(str(run / "text-baseline-run.lock")):
        with pytest.raises(Timeout):
            driver.main(tmp_path)
    assert not (run / "text-baseline-started.json").exists()
    with pytest.raises(FileNotFoundError):
        driver.main(tmp_path)
    assert (run / "text-baseline-failure.json").exists()
    with pytest.raises(ValueError, match="运行痕迹"):
        driver.main(tmp_path)


def test_started_marker_survives_interruption(frozen, monkeypatch):
    project, _, _ = frozen

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(driver, "load_frozen_contract", interrupt)
    with pytest.raises(KeyboardInterrupt):
        driver.main(project)
    assert (project / driver.RUN_REL / "text-baseline-started.json").exists()
    with pytest.raises(ValueError, match="运行痕迹"):
        driver.main(project)


@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError])
def test_main_preserves_first_candidate_oof_after_aggregation_failure(
    frozen, monkeypatch, error_type
):
    project, _, _ = frozen
    original = experiment._metrics
    calls = 0

    def fail_overall(*args):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise error_type("synthetic final aggregation failure")
        return original(*args)

    monkeypatch.setattr(experiment, "_metrics", fail_overall)
    with pytest.raises(ValueError, match="研究失败"):
        driver.main(project)
    failure = json.loads((project / driver.RUN_REL / "text-baseline-failure.json").read_text())
    result = failure["partial_result"]
    assert calls == 4
    assert result["status"] == "failed"
    assert result["development_feedback"]["status"] == "partial"
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["status"] == "failed" and candidate["feedback_status"] == "partial"
    assert len(candidate["oof_predictions"]) == 1596
    assert candidate["error"]["stage"] == "aggregation"
    assert candidate["error"]["error_type"] == error_type.__name__
    assert result["comparison"] is None


def test_driver_exit_serialization_failure_retains_both_candidates(frozen, monkeypatch):
    project, _, _ = frozen
    original = driver.prior.json_bytes
    raised = False

    def serialization_error(value):
        nonlocal raised
        if (
            isinstance(value, dict)
            and value.get("status") == "completed"
            and len(value.get("candidates", [])) == 2
            and not raised
        ):
            raised = True
            raise TimeoutError("synthetic final serialization timeout")
        return original(value)

    monkeypatch.setattr(driver.prior, "json_bytes", serialization_error)
    with pytest.raises(ValueError, match="研究失败"):
        driver.main(project)
    failure = json.loads((project / driver.RUN_REL / "text-baseline-failure.json").read_text())
    result = failure["partial_result"]
    assert raised
    assert result["status"] == "failed"
    assert result["error"]["stage"] == "serialization"
    assert result["development_feedback"]["status"] == "partial"
    assert [len(candidate["oof_predictions"]) for candidate in result["candidates"]] == [1596, 1596]
    assert result["comparison"] is None


def test_outer_state_survives_exception_after_evaluate_return(frozen, monkeypatch):
    project, _, _ = frozen
    original = driver.evaluate

    def interrupt_after(*args, **kwargs):
        original(*args, **kwargs)
        raise TimeoutError("synthetic exception before caller assignment")

    monkeypatch.setattr(driver, "evaluate", interrupt_after)
    with pytest.raises(TimeoutError):
        driver.main(project)
    failure = json.loads((project / driver.RUN_REL / "text-baseline-failure.json").read_text())
    assert failure["partial_result"]["status"] == "failed"
    assert failure["partial_result"]["comparison"] is None
    assert [
        len(candidate["oof_predictions"]) for candidate in failure["partial_result"]["candidates"]
    ] == [1596, 1596]
