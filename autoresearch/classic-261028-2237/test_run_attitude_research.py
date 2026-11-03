"""分类研究入口的同步边界测试：用临时目录验证防重跑、坏冻结和失败候选留存。

不读取真实标题或价格，不改变分类器参数；计算入口仅在失败留存测试中替换。
新任务复用入口时，计算前异常的失败文件也须保留调用方声明的任务名。
可选计算预算检查真实计时器设置和清理；非法预算不加载资料或生成拟合记录。
投资表达变更协议覆盖独立balanced和ComplementNB选项，混用或清单不符须拒绝。
收益薄适配用合成净值检查来源日期、晚到拒绝和无记录日不补齐，失败保留已完成候选。
亏损焦虑适配用合成二分类标签检查原文绑定、候选协议、日期折与冻结源码拒绝，
跨社区适配另核对两种源Schema、日期身份及重绑哈希后的逐条原文一致性；
权重对照须与冻结协议及调用参数一致，再检查运行器实际选择balanced候选；
多批训练测试沿用risk_sandbox，验证显式新协议、批次计数/主题重叠/截止拒绝和旧入口兼容；
只准备输入，不在测试中读取或拟合真实研究材料。
结果检查适配器测试在真实独占运行器中注入不可序列化、非有限及编码异常，核对
最小失败记录、单次执行、防重跑和计时器清理；合法及部分失败结果仍保留原候选。
"""

import json
import signal
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import run_attitude_research as driver
import run_expression_financial as financial_driver
import run_expression_research as expression_driver
import run_loss_distress_diagnostics as distress_driver
import run_market_risk_transfer as risk_driver

from fund_research import attitude, loss_distress, market_risk
from fund_research.research_output import json_checked_evaluator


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


@pytest.mark.parametrize(
    "value,error_type,error_text",
    [
        ({"status": "completed", "leaves": np.int64(2)}, TypeError, "int64"),
        ({"status": "completed", "score": float("nan")}, ValueError, "JSON"),
        ({"status": "completed", "score": float("inf")}, ValueError, "JSON"),
        ({"status": "completed", "object": object()}, TypeError, "serializable"),
        ({"status": "completed", "text": "\ud800"}, UnicodeEncodeError, "surrogates"),
        ([{"status": "completed"}], TypeError, "JSON对象"),
    ],
)
def test_checked_output_records_failure_without_poisoning_it(
    sandbox, value, error_type, error_text
):
    calls = []

    def evaluate(inputs):
        calls.append(inputs)
        return value

    def invoke():
        return driver.main(
            data_dir=sandbox,
            loader=lambda: ("synthetic input", {"method_id": "synthetic"}),
            evaluator=json_checked_evaluator(evaluate),
            task_name="json_output_probe",
            max_seconds=10,
        )

    with pytest.raises(error_type, match=error_text):
        invoke()
    saved_bytes = (sandbox / "fit-failure.json").read_bytes()
    saved = json.loads(saved_bytes)
    assert set(saved) == {"task", "method_id", "max_seconds", "status", "error", "elapsed_seconds"}
    assert saved["task"] == "json_output_probe"
    assert saved["method_id"] == "synthetic"
    assert saved["status"] == "failed" and error_text in saved["error"]
    assert saved["max_seconds"] == 10 and saved["elapsed_seconds"] >= 0
    assert not (sandbox / "fit-result.json").exists()
    assert (sandbox / "fit-started.json").exists()
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    with pytest.raises(ValueError, match="拒绝重跑"):
        invoke()
    assert calls == ["synthetic input"]
    assert (sandbox / "fit-failure.json").read_bytes() == saved_bytes


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_checked_output_preserves_valid_and_partial_candidate_results(sandbox, status):
    value = {"status": status, "candidates": [{"oof_predictions": [{"row_id": 0, "p_up": 0.25}]}]}

    def invoke():
        return driver.main(
            data_dir=sandbox,
            loader=lambda: (None, {"method_id": "synthetic"}),
            evaluator=json_checked_evaluator(lambda _: value),
            max_seconds=10,
        )

    if status == "completed":
        result = invoke()
        assert result["candidates"] == value["candidates"]
    else:
        with pytest.raises(ValueError, match="未全部完成"):
            invoke()
    path = sandbox / ("fit-result.json" if status == "completed" else "fit-failure.json")
    assert json.loads(path.read_text())["candidates"] == value["candidates"]
    assert value["status"] == status
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


@pytest.mark.parametrize("budget", [0, -1, True, "1", float("inf"), float("nan")])
def test_invalid_compute_budget_rejected_before_loading(sandbox, budget):
    with pytest.raises(ValueError, match="预算"):
        driver.main(
            data_dir=sandbox,
            loader=lambda: pytest.fail("must not read input"),
            max_seconds=budget,
        )
    assert not list(sandbox.glob("fit-*.json"))


def test_explicit_compute_budget_is_active_and_timer_is_cleared(sandbox):
    def evaluate(_):
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        assert 0 < remaining <= 10
        assert interval == 0
        return {"status": "completed"}

    driver.main(
        data_dir=sandbox,
        loader=lambda: (None, {"method_id": "synthetic"}),
        evaluator=evaluate,
        max_seconds=10,
    )
    saved = json.loads((sandbox / "fit-result.json").read_text())
    assert saved["max_seconds"] == 10
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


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


@pytest.fixture
def distress_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(distress_driver, "ROOT", tmp_path)
    data = tmp_path / "study"
    data.mkdir()
    rows = [
        dict(
            topic_id=d * 2 + i + 1,
            source_date=date.date().isoformat(),
            text=f"{label} 原文日期{d}",
            label=label,
        )
        for d, date in enumerate(pd.date_range("2020-01-01", periods=30))
        for i, label in enumerate(["absent", "present"])
    ]
    annotations = [
        dict(
            topic_id=r["topic_id"],
            source_date=r["source_date"],
            text_sha256=sha256(r["text"].encode()).hexdigest(),
            loss_distress=r["label"],
        )
        for r in rows
    ]
    frame = pd.DataFrame(rows)
    resolved, _, audit = loss_distress.prepare_training(frame)
    contents = {n: b"synthetic source" for n in distress_driver.CODE_FILES}
    contents.update(
        {
            "study/train.json": json.dumps(rows).encode(),
            "study/annotations.json": json.dumps(annotations).encode(),
            "study/preflight.json": json.dumps(
                dict(
                    folds=audit,
                    resolved_ids=resolved.topic_id.tolist(),
                    text_parameters=attitude.TEXT_PARAMETERS,
                    classifier_parameters=attitude.CLASSIFIER_PARAMETERS,
                    complement_parameters=attitude.build_candidate("char_tfidf_complement")
                    .named_steps["classifier"]
                    .get_params(),
                )
            ).encode(),
        }
    )
    contents[distress_driver.PROTOCOL] = f'''
[source]
path = "study/train.json"
sha256 = "{sha256(contents["study/train.json"]).hexdigest()}"
rows = 60
resolved_rows = 60
labels = ["absent", "present"]
last_training_date = "2020-01-30"
annotation_path = "study/annotations.json"
annotation_sha256 = "{sha256(contents["study/annotations.json"]).hexdigest()}"
[diagnostic]
n_splits = 2
gap_dates = 1
minimum_train_per_class = 3
candidates = ["training_prior", "char_tfidf_logistic", "char_tfidf_complement"]
max_seconds = 1200
parameter_search = false
financial_outcomes = false
later_evaluation_labels = false
model_export = false
auto_adoption = false
'''.encode()
    for name, content in contents.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    freeze = {
        "method_id": "synthetic",
        "files": {name: sha256(content).hexdigest() for name, content in contents.items()},
    }
    (data / "run-freeze.json").write_text(json.dumps(freeze))
    return data, frame, freeze


def test_binary_loader_accepts_bound_source_without_fit(distress_sandbox):
    data, expected, _ = distress_sandbox
    actual, _ = distress_driver.load_training(data)
    pd.testing.assert_frame_equal(actual, expected)
    assert not (data / "fit-started.json").exists()


@pytest.mark.parametrize("change", ["code", "annotation", "folds", "candidates"])
def test_binary_loader_rejects_mismatched_contract_before_fit(distress_sandbox, change):
    data, _, freeze = distress_sandbox
    root = data.parent
    if change == "code":
        name = "src/fund_research/loss_distress.py"
        (root / name).write_text("modified")
    else:
        if change == "annotation":
            name = "study/annotations.json"
            value = json.loads((root / name).read_text())
            value[0]["text_sha256"] = "0" * 64
            (root / name).write_text(json.dumps(value))
            # Rebind the annotation hash in both places; row-to-text checks must still reject it.
            protocol = root / distress_driver.PROTOCOL
            old = freeze["files"][name]
            protocol.write_text(
                protocol.read_text().replace(old, sha256((root / name).read_bytes()).hexdigest())
            )
            freeze["files"][distress_driver.PROTOCOL] = sha256(protocol.read_bytes()).hexdigest()
        elif change == "folds":
            name = "study/preflight.json"
            value = json.loads((root / name).read_text())
            value["folds"][0]["train_ids"][0] = 999
            (root / name).write_text(json.dumps(value))
        else:
            name = distress_driver.PROTOCOL
            path = root / name
            path.write_text(path.read_text().replace('"char_tfidf_complement"', '"tuned"'))
        freeze["files"][name] = sha256((root / name).read_bytes()).hexdigest()
        (data / "run-freeze.json").write_text(json.dumps(freeze))
    with pytest.raises(ValueError):
        distress_driver.main(data)
    assert not (data / "fit-started.json").exists()


@pytest.fixture
def risk_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(risk_driver, "ROOT", tmp_path)
    data = tmp_path / "study"
    data.mkdir()
    contents = {n: b"synthetic source" for n in risk_driver.CODE_FILES}
    protocol_parts = []
    frames = []
    for role in ("train", "later"):
        samples, annotations, projected = [], [], []
        for index in range(6):
            identifier = index + (1 if role == "train" else 100)
            date = "2015-01-01" if role == "train" else "2018-01-01"
            text = f"{role} synthetic text {index}"
            label = "absent" if index < 3 else "present"
            keys = (
                dict(topic_id=identifier, source_date=date, source_index=index)
                if role == "train"
                else dict(
                    post_id=str(identifier), displayed_date_for_sampling=date, sample_index=index
                )
            )
            digest = sha256(text.encode()).hexdigest()
            samples.append(dict(**keys, text=text, text_sha256=digest))
            annotations.append(
                dict(
                    **keys,
                    text_sha256=digest,
                    **{"market_risk_expression" if role == "train" else "label": label},
                )
            )
            projected.append(dict(topic_id=identifier, source_date=date, text=text, label=label))
        frames.append(pd.DataFrame(projected))
        protocol_parts.append(f"[{role}]")
        for kind, values in (("samples", samples), ("annotations", annotations)):
            path = f"study/{role}-{kind}.json"
            contents[path] = json.dumps(values).encode()
            protocol_parts += [
                f'{kind} = "{path}"',
                f'{kind}_sha256 = "{sha256(contents[path]).hexdigest()}"',
            ]
        protocol_parts += ["rows = 6", "resolved_rows = 6"]
    _, audit = market_risk.prepare_split(*frames)
    contents["study/preflight.json"] = json.dumps(
        dict(
            split=audit,
            text_parameters=attitude.TEXT_PARAMETERS,
            classifier_parameters=attitude.CLASSIFIER_PARAMETERS,
            complement_parameters=attitude.build_candidate("char_tfidf_complement")
            .named_steps["classifier"]
            .get_params(),
        )
    ).encode()
    protocol_parts += [
        "[diagnostic]",
        'labels = ["absent", "present"]',
        'candidates = ["training_prior", "char_tfidf_logistic", "char_tfidf_complement"]',
        'class_weight = "none"',
        "minimum_train_per_class = 3",
        "max_seconds = 1200",
    ]
    protocol_parts += [
        f"{key} = false"
        for key in (
            "parameter_search",
            "threshold_search",
            "financial_outcomes",
            "model_export",
            "auto_adoption",
            "retry_failed_fit",
        )
    ]
    protocol_parts += ["[interpretation]", 'evaluation_status = "development_reuse"']
    contents[risk_driver.PROTOCOL] = "\n".join(protocol_parts).encode()
    for name, content in contents.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    freeze = dict(
        method_id="synthetic", files={n: sha256(c).hexdigest() for n, c in contents.items()}
    )
    (data / "run-freeze.json").write_text(json.dumps(freeze))
    return data, frames, freeze


def test_market_risk_loader_projects_both_sources_without_fitting(risk_sandbox):
    data, expected, _ = risk_sandbox
    frames, _ = risk_driver.load_samples(data)
    for actual, reference in zip(frames, expected, strict=True):
        pd.testing.assert_frame_equal(actual, reference)
    assert not (data / "fit-started.json").exists()


def test_market_risk_weight_choice_requires_matching_frozen_protocol(risk_sandbox):
    data, _, freeze = risk_sandbox
    with pytest.raises(ValueError, match="约定改变"):
        risk_driver.load_samples(data, candidate_set="weight_comparison")
    protocol = data.parent / risk_driver.PROTOCOL
    protocol.write_text(
        protocol.read_text()
        .replace("[diagnostic]", '[diagnostic]\ncandidate_set = "weight_comparison"')
        .replace('"char_tfidf_complement"]', '"char_tfidf_logistic_balanced"]')
    )
    freeze["files"][risk_driver.PROTOCOL] = sha256(protocol.read_bytes()).hexdigest()
    (data / "run-freeze.json").write_text(json.dumps(freeze))
    with pytest.raises(ValueError, match="约定改变"):
        risk_driver.load_samples(data)
    result = risk_driver.main(data, candidate_set="weight_comparison")
    assert result["status"] == "completed"
    assert result["candidates"][-1]["name"] == "char_tfidf_logistic_balanced"
    assert result["candidates"][-1]["classifier_class_weight"] == "balanced"


@pytest.mark.parametrize("change", ["code", "annotation", "split", "candidates"])
def test_market_risk_loader_rejects_changes_before_fit(risk_sandbox, change):
    data, _, freeze = risk_sandbox
    root = data.parent
    if change == "code":
        (root / "src/fund_research/market_risk.py").write_text("changed")
    else:
        if change == "annotation":
            name = "study/later-annotations.json"
            value = json.loads((root / name).read_text())
            value[0]["text_sha256"] = "0" * 64
            (root / name).write_text(json.dumps(value))
            protocol = root / risk_driver.PROTOCOL
            protocol.write_text(
                protocol.read_text().replace(
                    freeze["files"][name], sha256((root / name).read_bytes()).hexdigest()
                )
            )
            freeze["files"][risk_driver.PROTOCOL] = sha256(protocol.read_bytes()).hexdigest()
        elif change == "split":
            name = "study/preflight.json"
            value = json.loads((root / name).read_text())
            value["split"]["later_ids"][0] = 999
            (root / name).write_text(json.dumps(value))
        else:
            name = risk_driver.PROTOCOL
            path = root / name
            path.write_text(path.read_text().replace('"char_tfidf_complement"', '"tuned"'))
        freeze["files"][name] = sha256((root / name).read_bytes()).hexdigest()
        (data / "run-freeze.json").write_text(json.dumps(freeze))
    with pytest.raises(ValueError):
        risk_driver.main(data)
    assert not (data / "fit-started.json").exists()


@pytest.fixture
def expanded_risk_sandbox(risk_sandbox):
    data, expected, freeze = risk_sandbox
    root = data.parent
    original = (root / risk_driver.PROTOCOL).read_text()
    parts = ["[train]", "rows = 6", "resolved_rows = 6", 'last_training_date = "2015-01-01"']
    for index, bounds in enumerate((slice(0, 3), slice(3, 6))):
        parts.append("[[train.cohorts]]")
        for kind in ("samples", "annotations"):
            values = json.loads((data / f"train-{kind}.json").read_text())[bounds]
            name = f"study/cohort-{index}-{kind}.json"
            (root / name).write_text(json.dumps(values))
            digest = sha256((root / name).read_bytes()).hexdigest()
            freeze["files"][name] = digest
            parts += [f'{kind} = "{name}"', f'{kind}_sha256 = "{digest}"']
        parts += ["rows = 3", "resolved_rows = 3"]
    protocol = "config/expanded-risk.toml"
    (root / protocol).write_text("\n".join(parts) + "\n[later]" + original.split("[later]", 1)[1])
    freeze["files"][protocol] = sha256((root / protocol).read_bytes()).hexdigest()
    (data / "run-freeze.json").write_text(json.dumps(freeze))
    return data, expected, freeze, protocol


def test_expanded_risk_loader_preserves_order_and_default_entry(expanded_risk_sandbox):
    data, expected, _, protocol = expanded_risk_sandbox
    for options in ({}, {"protocol_path": protocol}):
        frames, _ = risk_driver.load_samples(data, **options)
        for actual, reference in zip(frames, expected, strict=True):
            pd.testing.assert_frame_equal(actual, reference)
    assert not (data / "fit-started.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        "empty",
        "ambiguous",
        "total",
        "resolved",
        "cutoff",
        "overlap",
        "annotation",
        "unbound_protocol",
    ],
)
def test_expanded_risk_rejects_invalid_cohorts_before_fit(expanded_risk_sandbox, change):
    data, _, freeze, protocol = expanded_risk_sandbox
    root = data.parent
    path = root / protocol
    text = path.read_text()
    if change == "empty":
        text = "[train]\ncohorts = []\n[later]" + text.split("[later]", 1)[1]
    elif change == "ambiguous":
        text = text.replace("[train]", '[train]\nsamples = "ambiguous"')
    elif change == "total":
        text = text.replace("rows = 6", "rows = 7", 1)
    elif change == "resolved":
        text = text.replace("resolved_rows = 3", "resolved_rows = 2", 1)
    elif change == "cutoff":
        text = text.replace(
            'last_training_date = "2015-01-01"', 'last_training_date = "2016-01-01"'
        )
    elif change in ("overlap", "annotation"):
        for kind in ("samples", "annotations") if change == "overlap" else ("annotations",):
            name = f"study/cohort-1-{kind}.json"
            values = json.loads((root / name).read_text())
            if change == "overlap":
                values[0]["topic_id"] = 1
            else:
                values[0]["text_sha256"] = "0" * 64
            (root / name).write_text(json.dumps(values))
            digest = sha256((root / name).read_bytes()).hexdigest()
            text = text.replace(freeze["files"][name], digest)
            freeze["files"][name] = digest
    path.write_text(text)
    freeze["files"][protocol] = sha256(path.read_bytes()).hexdigest()
    if change == "unbound_protocol":
        del freeze["files"][protocol]
    (data / "run-freeze.json").write_text(json.dumps(freeze))
    with pytest.raises(ValueError):
        risk_driver.main(data, protocol_path=protocol)
    assert not (data / "fit-started.json").exists()
    assert not (data / "fit-result.json").exists()
