"""用合成行情验证动作案例的基金隔离、训练时间边界和原文绑定。

改变目标收益不能改变训练帧或截止前特征；同页其他基金、错日期、晚发和摘要拒绝。
来源时间须明确为首发；晚修改、时间缺失及冲突不能绕过历史截止检查。
显式显示时间档案假设只接受unspecified且不改变证据；行业代理保留对象和依据，
默认旧案例及严格时间规则不变。报告交接测试用替身评价器，不实际拟合价格模型。
冻结清单检查以数据读取探针验证方法标识的校验顺序，并覆盖旧格式合法标识。
周末观察测试核对相邻净值、显式截止日及严格训练边界，指数代理保留实际ETF对象。
协议说明使用合成冻结文件核对CSV读取前的校验，完整说明则继续到读取入口。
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


@pytest.mark.parametrize("complete", [False, True])
def test_result_context_is_required_before_nav_parse(inputs, tmp_path, monkeypatch, complete):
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
    if complete:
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
    calls = []

    def read_csv(*args, **kwargs):
        calls.append("nav")
        raise RuntimeError("CSV read reached")

    monkeypatch.setattr(action.pd, "read_csv", read_csv)
    with pytest.raises(
        RuntimeError if complete else ValueError, match="CSV read" if complete else "blindness"
    ):
        action.load_samples(tmp_path / "study")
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
