"""用合成行情验证动作案例的基金隔离、训练时间边界和原文绑定。

改变目标收益不能改变训练帧或截止前特征；同页其他基金、错日期、晚发和摘要拒绝。
来源时间须明确为首发；晚修改、时间缺失及冲突不能绕过历史截止检查。
显式显示时间档案假设只接受unspecified且不改变证据；行业代理保留对象和依据，
默认旧案例及严格时间规则不变。报告交接测试用替身评价器，不实际拟合价格模型。
冻结清单检查以数据读取探针验证方法标识的校验顺序，并覆盖旧格式合法标识。
周末观察测试核对相邻净值、显式截止日及严格训练边界，指数代理保留实际ETF对象。
合成冻结目录覆盖预检的只读行为、证据错误在CSV解析前抛出，以及原加载结果。
命令测试通过替身运行器核对加载器、评价器及120秒预算的交接。
观点测试复用AnnotationInput，核对原句/基金/证据、连续方向、中性、未知及语境交接。
中文日期测试保留原字符串，核对与ISO时间等值、截止和冲突检查。
显式开发上限测试覆盖2026年案例、黄金资产代理、协议冲突及留出期数值裁剪。
不访问金融接口，不读取真实研究净值，不训练模型或变更研究参数。
"""

import json
from copy import deepcopy
from hashlib import sha256

import pandas as pd
import pytest
import run_action_case_research as action

from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput


@pytest.mark.parametrize("value", [None, "", "  ", 1, True, [], {}])
def test_invalid_method_identity_checked_before_data_reads(tmp_path, monkeypatch, value):
    freeze = {"files": {"data/nav.csv": "0" * 64}}
    if value is not None:
        freeze["method_id"] = value
    (tmp_path / "run-freeze.json").write_text(json.dumps(freeze))
    monkeypatch.setattr(action.prior, "checked_bytes", lambda *args: pytest.fail("data read"))
    with pytest.raises(ValueError, match="method_id"):
        action.load_samples(tmp_path)
    assert list(tmp_path.iterdir()) == [tmp_path / "run-freeze.json"]


def test_valid_legacy_method_identity_reaches_bound_file_reader(tmp_path, monkeypatch):
    (tmp_path / "run-freeze.json").write_text(
        json.dumps({"method_id": "synthetic", "files": {"bound-source": "hash"}})
    )
    calls = []

    def capture(path, digest):
        calls.append((path, digest))
        raise RuntimeError("reader reached")

    monkeypatch.setattr(action.prior, "checked_bytes", capture)
    with pytest.raises(RuntimeError, match="reader reached"):
        action.load_samples(tmp_path)
    assert calls == [(action.ROOT / "bound-source", "hash")]


@pytest.fixture
def frozen_study(inputs, tmp_path, monkeypatch):
    _, evidence, case = inputs
    monkeypatch.setattr(action, "ROOT", tmp_path)
    monkeypatch.setattr(action, "__file__", str(tmp_path / "action.py"))
    protocol = {
        "selection_closed": True,
        "max_compute_seconds": 120,
        "probability_step": 0.1,
        "signal_kind": "self_reported_action",
        "nav_path": "nav.csv",
        "evidence_path": "evidence.json",
    }
    protocol.update(blindness="synthetic test", source_scope="one synthetic action")
    payloads = {
        "study/protocol.json": json.dumps(protocol),
        "study/case.json": json.dumps(case),
        "nav.csv": "synthetic CSV read sentinel",
        "evidence.json": json.dumps(evidence),
    }
    for name in [
        "action.py",
        "src/fund_research/experiment.py",
        "src/fund_research/models.py",
        "run_small_window_sentiment.py",
        "run_attitude_research.py",
        "run_recent_prior_research.py",
        "run_text_baseline_research.py",
        "zenodo-collection-plan/driver.py",
    ]:
        key = (
            name
            if name == "action.py" or name.startswith("src/")
            else "autoresearch/classic-261028-2237/" + name
        )
        payloads[key] = "synthetic frozen source"
    for name, content in payloads.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    freeze = {
        "method_id": "synthetic",
        "files": {name: sha256(content.encode()).hexdigest() for name, content in payloads.items()},
    }
    (tmp_path / "study/run-freeze.json").write_text(json.dumps(freeze))
    return tmp_path / "study", freeze


def rewrite_bound(study, relative_path, value):
    """替换合成文件并同步测试冻结哈希，供校验错误路径使用。"""
    data, freeze = study
    path = data.parent / relative_path
    path.write_text(json.dumps(value))
    freeze["files"][relative_path] = sha256(path.read_bytes()).hexdigest()
    (data / "run-freeze.json").write_text(json.dumps(freeze))


@pytest.mark.parametrize("complete", [False, True])
def test_result_context_is_required_before_nav_parse(frozen_study, monkeypatch, complete):
    data, _ = frozen_study
    if not complete:
        protocol = json.loads((data / "protocol.json").read_text())
        del protocol["blindness"]
        rewrite_bound(frozen_study, "study/protocol.json", protocol)
    calls = []

    def read_csv(*args, **kwargs):
        calls.append("nav")
        raise RuntimeError("CSV read reached")

    monkeypatch.setattr(action.pd, "read_csv", read_csv)
    with pytest.raises(
        RuntimeError if complete else ValueError, match="CSV read" if complete else "blindness"
    ):
        action.load_samples(data)
    assert calls == (["nav"] if complete else [])


def test_weekend_observation_keeps_previous_nav_and_training_boundary(inputs):
    history, evidence, case = inputs
    history["nav_date"] = pd.bdate_range("2025-01-03", periods=len(history))
    case = {
        **case,
        "base_date": "2025-02-07",
        "target_date": "2025-02-10",
        "cutoff_date": "2025-02-08",
        "source_time": "2025-02-08 10:42",
        "action_scope": "tracked_index_proxy",
        "action_target": "synthetic index ETF",
        "relation_basis": ["synthetic common index document"],
    }
    evidence["provenance"]["source_times"][0]["text"] = case["source_time"]
    train, test = action.prepare_case(history, evidence, case)
    assert test.base_nav_date.iloc[0] == pd.Timestamp("2025-02-07")
    assert test.target_nav_date.iloc[0] == pd.Timestamp("2025-02-10")
    assert train.target_nav_date.max() < pd.Timestamp("2025-02-07")
    context = action.ActionCase.model_validate(case).context()
    assert context["cutoff_date"] == "2025-02-08"
    assert context["action_scope"] == "tracked_index_proxy"
    for invalid in [None, "2025-02-06", "2025-02-10"]:
        with pytest.raises(ValueError):
            action.prepare_case(history, evidence, {**case, "cutoff_date": invalid})
    intervening = history.loc[history.nav_date.eq("2025-02-07")].assign(
        nav_date=pd.Timestamp("2025-02-08")
    )
    with pytest.raises(ValueError, match="下一条净值"):
        action.prepare_case(pd.concat([history, intervening]), evidence, case)


@pytest.fixture
def inputs(tmp_path):
    dates = pd.bdate_range("2025-01-02", periods=30)
    history = pd.DataFrame(
        {
            "fund_code": "110022",
            "nav_date": dates,
            "unit_nav": [1 + i * 0.001 + (0.01 if i % 2 else 0) for i in range(30)],
        }
    )
    base, target = dates[25], dates[26]
    time = str(base.date()) + " 17:30:00"
    evidence = (
        Ledger(tmp_path / "ledger")
        .add_evidence(
            EvidenceInput(
                url="https://example.org/fund/110022",
                title="卖出自述",
                content="今天卖出了，之后再看。",
                query="offline synthetic case",
                observed_at="2026-01-01T00:00:00Z",
                related_funds=["110022"],
                source_kind="forum_original_post_excerpt",
                provenance={
                    "content_scope": "excerpt",
                    "source_times": [{"role": "publication", "text": time}],
                },
            )
        )
        .model_dump(mode="json")
    )
    case = {
        "fund_code": "110022",
        "base_date": str(base.date()),
        "target_date": str(target.date()),
        "evidence_id": evidence["evidence_id"],
        "content_sha256": sha256(evidence["content"].encode()).hexdigest(),
        "source_time": time,
        "support": "今天卖出了",
        "action": "sell",
    }
    return history, evidence, case


def test_target_and_other_fund_changes_do_not_leak_into_training(inputs):
    history, evidence, case = inputs
    train, test = action.prepare_case(history, evidence, case)
    changed = history.copy()
    changed.loc[changed.nav_date.eq(pd.Timestamp(case["target_date"])), "unit_nav"] = 20
    other = history.assign(fund_code="000001", unit_nav=100)
    train2, test2 = action.prepare_case(pd.concat([changed, other]), evidence, case)
    pd.testing.assert_frame_equal(train, train2)
    pd.testing.assert_frame_equal(
        test[action.experiment.PRICE_FEATURES], test2[action.experiment.PRICE_FEATURES]
    )
    assert train.target_nav_date.max() < pd.Timestamp(case["base_date"])
    assert test.target_return.iloc[0] != test2.target_return.iloc[0]
    assert test.mean_label.tolist() == [-1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("fund_code", "000001"),
        ("support", "我一直买入"),
        ("content_sha256", "bad"),
        ("target_date", "2025-02-20"),
        ("target_date", "2026-01-02"),
        ("base_date", "2025-01-04"),
    ],
)
def test_wrong_bindings_or_dates_rejected(inputs, field, value):
    history, evidence, case = inputs
    with pytest.raises(ValueError):
        action.prepare_case(history, evidence, {**case, field: value})


@pytest.mark.parametrize("time", ["23:01:00", "23:00:01", "22:00:00+00:00"])
def test_late_or_aware_source_time_not_silently_reinterpreted(inputs, time):
    history, evidence, case = inputs
    evidence = deepcopy(evidence)
    time = case["base_date"] + " " + time
    evidence["provenance"]["source_times"][0]["text"] = time
    with pytest.raises(ValueError, match="截止"):
        action.prepare_case(history, evidence, {**case, "source_time": time})


def test_search_snippet_cannot_be_original_action_case(inputs):
    history, evidence, case = inputs
    with pytest.raises(ValueError, match="原文"):
        action.prepare_case(history, {**evidence, "source_kind": "search_snippet"}, case)


def test_buy_action_is_separate_from_text_sentiment(inputs):
    history, evidence, case = inputs
    evidence = {**evidence, "content": "今天买入了一些，但我还是担心亏损。"}
    case = {
        **case,
        "action": "buy",
        "support": "今天买入了一些",
        "content_sha256": sha256(evidence["content"].encode()).hexdigest(),
    }
    _, test = action.prepare_case(history, evidence, case)
    assert test.mean_label.tolist() == [1]  # 动作方向不因担心亏损而翻转。


@pytest.mark.parametrize("role", ["modification", "unspecified", "unknown"])
def test_selected_time_must_be_publication(inputs, role):
    history, evidence, case = inputs
    evidence["provenance"]["source_times"][0]["role"] = role
    with pytest.raises(ValueError, match="首发"):
        action.prepare_case(history, evidence, case)


@pytest.mark.parametrize(
    "time",
    ["23:00:01", "16:00:00", "23:00:00+08:00", "次日修改", "NaT", "2025-02-06"],
)
def test_modification_must_be_unambiguous_and_between_publication_and_cutoff(inputs, time):
    history, evidence, case = inputs
    text = case["base_date"] + " " + time if ":" in time else time
    evidence["provenance"]["source_times"].append({"role": "modification", "text": text})
    with pytest.raises(ValueError):
        action.prepare_case(history, evidence, case)


def test_next_day_modification_cannot_use_original_publication(inputs):
    history, evidence, case = inputs
    evidence["provenance"]["source_times"].append(
        {"role": "modification", "text": case["target_date"] + " 09:00:00"}
    )
    with pytest.raises(ValueError, match="修改"):
        action.prepare_case(history, evidence, case)


@pytest.mark.parametrize("time", ["17:30:00", "22:00", "23:00:00"])
def test_modification_at_or_before_cutoff_preserves_inputs(inputs, time):
    history, evidence, case = inputs
    original = action.prepare_case(history, evidence, case)
    evidence["provenance"]["source_times"].extend(
        [{"role": "modification", "text": case["base_date"] + " " + time}] * 2
    )
    updated = action.prepare_case(history, evidence, case)
    for before, after in zip(original, updated, strict=True):
        pd.testing.assert_frame_equal(before, after)


def test_conflicting_publication_times_rejected(inputs):
    history, evidence, case = inputs
    evidence["provenance"]["source_times"].append(
        {"role": "publication", "text": case["base_date"] + " 18:00:00"}
    )
    with pytest.raises(ValueError, match="首发"):
        action.prepare_case(history, evidence, case)


@pytest.mark.parametrize("time", ["NaT", "2025-02-06", "2025", "yesterday"])
def test_incomplete_publication_time_rejected(inputs, time):
    history, evidence, case = inputs
    evidence["provenance"]["source_times"][0]["text"] = time
    with pytest.raises(ValueError):
        action.prepare_case(history, evidence, {**case, "source_time": time})


def test_explicit_displayed_time_assumption_preserves_unknown_role_and_samples(inputs):
    history, evidence, case = inputs
    original = action.prepare_case(history, evidence, case)
    evidence["provenance"]["source_times"][0]["role"] = "unspecified"
    saved = deepcopy(evidence)
    case = {**case, "timestamp_policy": "displayed_time_archive_assumption"}
    updated = action.prepare_case(history, evidence, case)
    for before, after in zip(original, updated, strict=True):
        pd.testing.assert_frame_equal(before, after)
    assert evidence == saved


@pytest.mark.parametrize("role", ["unknown", "modification", "publication"])
def test_displayed_assumption_cannot_silently_substitute_other_time_roles(inputs, role):
    history, evidence, case = inputs
    evidence["provenance"]["source_times"][0]["role"] = role
    with pytest.raises(ValueError, match="unspecified"):
        action.prepare_case(
            history, evidence, {**case, "timestamp_policy": "displayed_time_archive_assumption"}
        )


@pytest.mark.parametrize(
    "role,time",
    [("publication", "18:00:00"), ("unspecified", "18:00:00"), ("modification", "23:01:00")],
)
def test_displayed_assumption_does_not_bypass_conflicting_or_late_times(inputs, role, time):
    history, evidence, case = inputs
    evidence["provenance"]["source_times"][0]["role"] = "unspecified"
    evidence["provenance"]["source_times"].append(
        {"role": role, "text": case["base_date"] + " " + time}
    )
    with pytest.raises(ValueError):
        action.prepare_case(
            history, evidence, {**case, "timestamp_policy": "displayed_time_archive_assumption"}
        )


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"action_target": "酒类股票"},
        {"action_target": " ", "relation_basis": ["basis"]},
        {"action_target": "酒类股票", "relation_basis": [" "]},
    ],
)
def test_sector_proxy_needs_target_and_basis(inputs, fields):
    _, _, case = inputs
    with pytest.raises(ValueError):
        action.ActionCase.model_validate({**case, "action_scope": "sector_stock_proxy", **fields})


def test_report_keeps_proxy_and_displayed_time_assumption(inputs, monkeypatch):
    _, evidence, case = inputs
    parsed = action.ActionCase.model_validate(
        {
            **case,
            "action_scope": "sector_stock_proxy",
            "action_target": "酒类股票",
            "relation_basis": ["synthetic-sector-document"],
            "timestamp_policy": "displayed_time_archive_assumption",
        }
    )
    context = parsed.context()
    monkeypatch.setattr(action.probe, "evaluate", lambda inputs: {"status": "completed"})
    result = action.evaluate((None, None, {"action_context": context}, None))
    assert result["action_context"] == context
    assert result["declared_source_time_role"] == "unspecified"
    assert result["point_in_time_status"] == "displayed_time_archive_assumption"
    assert result["historical_availability_verified"] is False
    assert evidence["provenance"]["source_times"][0]["role"] == "publication"
    old = action.ActionCase.model_validate(case)
    assert old.action_scope == "fund_product"
    assert old.timestamp_policy == "publication_required"


def test_preflight_is_read_only_and_stops_at_metadata(frozen_study, monkeypatch, capsys):
    data, freeze = frozen_study
    before = {p: p.read_bytes() for p in data.parent.rglob("*") if p.is_file()}
    monkeypatch.setattr(action.pd, "read_csv", lambda *a, **k: pytest.fail("CSV parse"))
    monkeypatch.setattr(action.probe, "evaluate", lambda *a: pytest.fail("fit"))
    result = action.main(["preflight", "--data-dir", str(data)])
    assert json.loads(capsys.readouterr().out) == result
    assert result["status"] == "inputs_validated"
    assert result["method_id"] == freeze["method_id"]
    assert result["files"] == freeze["files"]
    assert "adjacent_nav_dates" in result["checks_pending"]
    assert before == {p: p.read_bytes() for p in data.parent.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["support", "time", "hash"])
@pytest.mark.parametrize("entry", ["preflight", "load_samples"])
def test_evidence_errors_precede_csv(frozen_study, monkeypatch, fault, entry):
    data, _ = frozen_study
    case = json.loads((data / "case.json").read_text())
    if fault == "support":
        case["support"] = "missing synthetic excerpt"
    elif fault == "time":
        case["source_time"] = case["base_date"] + " 23:01:00"
    else:
        (data.parent / "evidence.json").write_text("changed frozen evidence")
    if fault != "hash":
        rewrite_bound(frozen_study, "study/case.json", case)
    monkeypatch.setattr(action.pd, "read_csv", lambda *a, **k: pytest.fail("CSV parse"))
    with pytest.raises(ValueError):
        getattr(action, entry)(data)


def test_shared_loader_preserves_original_samples(frozen_study, inputs):
    data, _ = frozen_study
    history, evidence, case = inputs
    nav = data.parent / "nav.csv"
    nav.write_text(history.to_csv(index=False))
    freeze = json.loads((data / "run-freeze.json").read_text())
    freeze["files"]["nav.csv"] = sha256(nav.read_bytes()).hexdigest()
    (data / "run-freeze.json").write_text(json.dumps(freeze))
    expected = action.prepare_case(history, evidence, case)
    samples, actual_freeze = action.load_samples(data)
    for original, loaded in zip(expected, samples[:2], strict=True):
        pd.testing.assert_frame_equal(original, loaded)
    assert actual_freeze == freeze
    assert samples[2]["action_context"] == action.ActionCase.model_validate(case).context()


def test_run_command_delegates_to_existing_runner(tmp_path, monkeypatch, capsys):
    inputs, freeze = object(), {"method_id": "synthetic"}
    monkeypatch.setattr(action, "load_samples", lambda data: (inputs, freeze))
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        assert kwargs["loader"]() == (inputs, freeze)
        return {"status": "completed"}

    monkeypatch.setattr(action.probe.runner, "main", run)
    action.main(["run", "--data-dir", str(tmp_path)])
    assert calls[0]["data_dir"] == tmp_path
    assert calls[0]["evaluator"] is action.evaluate
    assert calls[0]["max_seconds"] == 120
    assert calls[0]["task_name"] == "investment_signal_case"
    assert json.loads(capsys.readouterr().out) == {"status": "completed"}


@pytest.fixture
def outlook_inputs(inputs):
    history, evidence, case = deepcopy(inputs)
    evidence["content"] = "短期保持谨慎，长期我看好。"
    case.pop("action")
    case.update(
        support="短期保持谨慎",
        content_sha256=sha256(evidence["content"].encode()).hexdigest(),
        outlook_scope="sector_stock_proxy",
        relation_basis=["synthetic sector identity"],
        annotation={
            "fund_code": case["fund_code"],
            "evidence_id": case["evidence_id"],
            "method_id": "synthetic-semantic-method",
            "polarity": -0.5,
            "panic_level": None,
            "relevance": 0.8,
            "rationale": "Synthetic short-term outlook with separate longer horizon",
            "contexts": [
                {"quote": "短期保持谨慎", "target": "synthetic sector", "horizon": "short term"},
                {"quote": "长期我看好", "target": "synthetic sector", "horizon": "long term"},
            ],
        },
    )
    return history, evidence, case


@pytest.mark.parametrize("polarity", [-1, -0.5, 0, 0.25, 1])
def test_outlook_uses_declared_polarity_and_preserves_training(outlook_inputs, polarity):
    history, evidence, case = outlook_inputs
    train, test = action.prepare_case(history, evidence, case)
    case["annotation"].update(polarity=polarity, panic_level=0.9, relevance=0.2)
    updated_train, updated_test = action.prepare_case(history, evidence, case)
    pd.testing.assert_frame_equal(train, updated_train)
    pd.testing.assert_frame_equal(
        test[action.experiment.PRICE_FEATURES], updated_test[action.experiment.PRICE_FEATURES]
    )
    assert updated_test.mean_label.tolist() == [polarity]


@pytest.mark.parametrize(
    "field,value",
    [
        ("polarity", None),
        ("polarity", 1.01),
        ("polarity", -1.01),
        ("polarity", float("nan")),
        ("fund_code", "000051"),
        ("evidence_id", "wrong"),
        ("contexts", []),
        ("contexts", [{"quote": "短期保持谨慎"}]),
        ("contexts", [{"quote": "absent quote", "target": "sector"}]),
        ("method_id", "  "),
        ("rationale", "  "),
    ],
)
def test_outlook_requires_bound_known_meaning(outlook_inputs, field, value):
    history, evidence, case = outlook_inputs
    case["annotation"].update({field: value, "panic_level": 0.5})
    with pytest.raises(ValueError):
        action.prepare_case(history, evidence, case)


@pytest.mark.parametrize("basis", [[], [" "], [""]])
def test_outlook_requires_explicit_relation_basis(outlook_inputs, basis):
    _, _, case = outlook_inputs
    with pytest.raises(ValueError):
        action.OutlookCase.model_validate({**case, "relation_basis": basis})


def test_outlook_report_keeps_context_and_used_field(outlook_inputs, monkeypatch):
    _, _, case = outlook_inputs
    context = action.OutlookCase.model_validate(case).context()
    monkeypatch.setattr(action.probe, "evaluate", lambda inputs: {"status": "completed"})
    result = action.evaluate(
        (None, None, {"signal_kind": "annotated_outlook", "outlook_context": context}, None)
    )
    assert result["outlook_context"] == context
    assert result["signal_kind"] == "annotated_outlook"
    assert result["annotation_field_used"] == "polarity"
    assert result["annotation_method_status"] == "caller_supplied_reference"
    assert "action_context" not in result


@pytest.fixture
def frozen_outlook(frozen_study, outlook_inputs):
    data, freeze = frozen_study
    _, evidence, case = outlook_inputs
    rewrite_bound(frozen_study, "evidence.json", evidence)
    rewrite_bound(frozen_study, "study/case.json", case)
    protocol = json.loads((data / "protocol.json").read_text())
    protocol.update(signal_kind="annotated_outlook", outlook_scope="sector_stock_proxy")
    rewrite_bound(frozen_study, "study/protocol.json", protocol)
    rewrite_bound(frozen_study, "src/fund_research/sentiment.py", "synthetic annotation contract")
    return data, freeze


def test_outlook_preflight_validates_without_csv(frozen_outlook, monkeypatch):
    data, _ = frozen_outlook
    monkeypatch.setattr(action.pd, "read_csv", lambda *a, **k: pytest.fail("CSV parse"))
    result = action.preflight(data)
    assert result["signal_kind"] == "annotated_outlook"
    assert result["case"]["annotation"]["polarity"] == -0.5
    assert result["case"]["outlook_scope"] == "sector_stock_proxy"


@pytest.mark.parametrize("fault", ["annotation_source", "kind", "scope", "quote"])
def test_outlook_contract_failures_precede_csv(frozen_outlook, monkeypatch, fault):
    data, freeze = frozen_outlook
    if fault == "annotation_source":
        del freeze["files"]["src/fund_research/sentiment.py"]
        (data / "run-freeze.json").write_text(json.dumps(freeze))
    elif fault == "quote":
        case = json.loads((data / "case.json").read_text())
        case["annotation"]["contexts"][0]["quote"] = "absent"
        rewrite_bound(frozen_outlook, "study/case.json", case)
    else:
        protocol = json.loads((data / "protocol.json").read_text())
        protocol.update(
            {"signal_kind": "self_reported_action"}
            if fault == "kind"
            else {"outlook_scope": "fund_product"}
        )
        rewrite_bound(frozen_outlook, "study/protocol.json", protocol)
    monkeypatch.setattr(action.pd, "read_csv", lambda *a, **k: pytest.fail("CSV parse"))
    with pytest.raises(ValueError):
        action.load_samples(data)


@pytest.mark.parametrize("suffix", ["17:30", "17:30:00"])
def test_chinese_display_time_preserves_original_and_matches_iso(outlook_inputs, suffix):
    history, evidence, case = outlook_inputs
    expected = action.prepare_case(history, evidence, case)
    chinese = pd.Timestamp(case["base_date"]).strftime("%Y年%m月%d日 ") + suffix
    case.update(source_time=chinese, timestamp_policy="displayed_time_archive_assumption")
    evidence["provenance"]["source_times"] = [
        {"role": "unspecified", "text": chinese},
        {"role": "unspecified", "text": case["base_date"] + " 17:30:00"},
    ]
    original = deepcopy(evidence)
    actual = action.prepare_case(history, evidence, case)
    for old, new in zip(expected, actual, strict=True):
        pd.testing.assert_frame_equal(old, new)
    assert evidence == original
    assert action.validate_case_evidence(evidence, case).source_time == chinese


@pytest.mark.parametrize("suffix", ["23:00:01", "17:30+08:00", "", "下午五点半"])
def test_invalid_or_late_chinese_time_rejected(outlook_inputs, suffix):
    history, evidence, case = outlook_inputs
    chinese = pd.Timestamp(case["base_date"]).strftime("%Y年%m月%d日 ") + suffix
    case.update(source_time=chinese, timestamp_policy="displayed_time_archive_assumption")
    evidence["provenance"]["source_times"] = [{"role": "unspecified", "text": chinese}]
    with pytest.raises(ValueError):
        action.prepare_case(history, evidence, case)


def current_case(inputs):
    """把合成案例移到已声明的2026开发窗口。"""
    history, evidence, case = deepcopy(inputs)
    history.nav_date = pd.bdate_range("2026-06-22", periods=len(history))
    case.update(
        base_date="2026-07-27",
        target_date="2026-07-28",
        source_time="2026-07-27 17:30:00",
        development_target_before="2026-10-01",
        action_scope="gold_asset_proxy",
        action_target="synthetic unnamed gold ETF",
        relation_basis=["synthetic gold asset link, exact ETF unknown"],
    )
    evidence["provenance"]["source_times"][0]["text"] = case["source_time"]
    return history, evidence, case


def test_explicit_current_window_and_gold_proxy_preserve_training_isolation(inputs):
    history, evidence, case = current_case(inputs)
    train, test = action.prepare_case(history, evidence, case)
    assert train.target_nav_date.max() < pd.Timestamp(case["base_date"])
    assert test.target_nav_date.tolist() == [pd.Timestamp("2026-07-28")]
    later = history.iloc[-1:].assign(
        nav_date=pd.Timestamp("2026-10-01"), unit_nav="protected sentinel"
    )
    train2, test2 = action.prepare_case(pd.concat([history, later]), evidence, case)
    pd.testing.assert_frame_equal(train, train2)
    pd.testing.assert_frame_equal(test, test2)
    assert action.ActionCase.model_validate(case).context()["action_scope"] == "gold_asset_proxy"
    for field in ("action_target", "relation_basis"):
        changed = {**case, field: None if field == "action_target" else []}
        with pytest.raises(ValueError, match="动作代理"):
            action.validate_case_evidence(evidence, changed)


@pytest.mark.parametrize(
    "change",
    [
        {"development_target_before": "2026-01-01"},
        {"development_target_before": "2026-10-02"},
        {"target_date": "2026-10-01"},
        {"target_date": "2026-10-02"},
        {"development_target_before": "2026-07-28"},
    ],
)
def test_current_case_rejects_default_or_reserved_dates(inputs, change):
    _, evidence, case = current_case(inputs)
    with pytest.raises(ValueError, match="目标日期范围非法"):
        action.validate_case_evidence(evidence, {**case, **change})


@pytest.mark.parametrize("declared", [None, "2026-09-01", "2026-10-01"])
def test_current_window_preflight_checks_protocol_before_nav_parse(
    frozen_study, inputs, monkeypatch, declared
):
    data, _ = frozen_study
    _, evidence, case = current_case(inputs)
    protocol = json.loads((data / "protocol.json").read_text())
    protocol["action_scope"] = case["action_scope"]
    if declared is not None:
        protocol["development_target_before"] = declared
    for path, value in (
        ("study/case.json", case),
        ("evidence.json", evidence),
        ("study/protocol.json", protocol),
    ):
        rewrite_bound(frozen_study, path, value)
    monkeypatch.setattr(action.pd, "read_csv", lambda *a, **k: pytest.fail("preflight parsed NAV"))
    if declared == "2026-10-01":
        assert action.preflight(data)["case"]["development_target_before"] == declared
    else:
        with pytest.raises(ValueError, match="开发日期上限不一致"):
            action.preflight(data)


def test_loader_crops_reserved_values_before_numeric_conversion(frozen_study, inputs):
    data, freeze = frozen_study
    history, evidence, case = current_case(inputs)
    protocol = json.loads((data / "protocol.json").read_text())
    protocol.update(action_scope=case["action_scope"], development_target_before="2026-10-01")
    for path, value in (
        ("study/case.json", case),
        ("evidence.json", evidence),
        ("study/protocol.json", protocol),
    ):
        rewrite_bound(frozen_study, path, value)
    history = pd.concat(
        [
            history,
            history.iloc[-1:].assign(
                nav_date=pd.Timestamp("2026-10-01"), unit_nav="protected sentinel"
            ),
        ]
    )
    nav = data.parent / "nav.csv"
    history.to_csv(nav, index=False)
    freeze["files"]["nav.csv"] = sha256(nav.read_bytes()).hexdigest()
    (data / "run-freeze.json").write_text(json.dumps(freeze))
    (train, test, loaded, _), _ = action.load_samples(data)
    assert train.target_nav_date.max() < pd.Timestamp(case["base_date"])
    assert test.target_nav_date.tolist() == [pd.Timestamp(case["target_date"])]
    assert loaded["development_target_before"] == "2026-10-01"


@pytest.mark.parametrize("constructor", ["model_copy", "model_construct"])
def test_model_instances_revalidate_development_limit(inputs, constructor):
    from datetime import date

    _, evidence, case = current_case(inputs)
    valid = action.ActionCase.model_validate(case)
    assert action.validate_case_evidence(evidence, valid) == valid
    change = {"target_date": date(2026, 10, 1)}
    malformed = (
        valid.model_copy(update=change)
        if constructor == "model_copy"
        else action.ActionCase.model_construct(**(valid.model_dump() | change))
    )
    with pytest.raises(ValueError, match="目标日期范围非法"):
        action.validate_case_evidence(evidence, malformed)
