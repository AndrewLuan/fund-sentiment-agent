"""合成动作及观点案例验证累计回顾的比较单位、日期权重、算术核验和文件交接。

item 构造手算单例分数；同日多基金、逐日移除、边界截断与单日期空余集覆盖
summarize_action_cases。参数化错误验证范围、身份、标签、步长与旧评分冲突。
request_file 生成临时带哈希清单，CLI 测试校验原字节、相对路径、上下文及只读性；
模型和网络入口设为失败，确保回顾只消费保存的合成概率。
outlook_item复用动作样例的原概率，改为连续、中性或极性观点，验证语义身份绑定；
混合样例检查同日跨类的分组权重及整日移除，保留买卖和观点的不同含义。
current_gold_item验证黄金资产代理和案例、协议、结果共享的开发日期上限。
"""

import json
import socket
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import joblib
import pytest
from sklearn.pipeline import Pipeline
from typer.testing import CliRunner

from fund_research.action_review import SAVED, review_action_files, summarize_action_cases
from fund_research.cli import app


def item(name="a", fund="000001", target="2025-01-03", price=0.2, y=1, action="buy", sign=None):
    sign = (1 if action == "buy" else -1) if sign is None else sign
    probs = dict(
        zip(
            SAVED,
            (
                price,
                min(1, max(0, price + sign * 0.1)),
                min(1, max(0, price - sign * 0.1)),
                0.4,
                0.5,
            ),
            strict=True,
        )
    )
    metrics = {
        key: {
            "n": 1,
            "n_target_dates": 1,
            "weighting": "equal_target_dates",
            "brier_score": (p - y) ** 2,
            "direction_accuracy": float((p >= 0.5) == y),
            "forecast_coverage": 1.0,
        }
        for key, p in probs.items()
    }
    return {
        "name": name,
        "expected_method_id": "synthetic",
        "case": {
            "fund_code": fund,
            "base_date": "2025-01-02",
            "target_date": target,
            "action": action,
            "source_time": "2025-01-02 18:30:00",
        },
        "protocol": {
            "signal_kind": "self_reported_action",
            "selection_closed": True,
            "probability_step": 0.1,
        },
        "result": {
            "status": "completed",
            "evaluation_status": "development_reuse",
            "method_id": "synthetic",
            "fund_code": fund,
            "training_rows": 10,
            "training_first_base": "2024-12-01",
            "training_last_target": "2024-12-31",
            "common_metrics": metrics,
            "development_predictions": [
                {
                    "fund_code": fund,
                    "base_nav_date": "2025-01-02",
                    "target_nav_date": target,
                    "y_up": y,
                    "mean_label": sign,
                    **probs,
                }
            ],
        },
    }


def review(items):
    return summarize_action_cases(items, probability_step=0.1)


def outlook_item(polarity=-1, **kwargs):
    source = item(sign=polarity, **kwargs)
    source["case"].pop("action")
    source["case"].update(
        evidence_id="outlook-evidence",
        outlook_scope="sector_stock_proxy",
        relation_basis=["synthetic sector relation"],
        annotation={
            "evidence_id": "outlook-evidence",
            "fund_code": source["case"]["fund_code"],
            "method_id": "annotation-method",
            "polarity": polarity,
            "panic_level": None,
            "relevance": 1,
            "rationale": "synthetic explanation",
            "contexts": [{"quote": "synthetic quote", "target": "synthetic sector"}],
        },
    )
    source["protocol"]["signal_kind"] = "annotated_outlook"
    source["result"].update(
        signal_kind="annotated_outlook",
        annotation_field_used="polarity",
        annotation_method_status="caller_supplied_reference",
        outlook_context={
            key: deepcopy(source["case"][key])
            for key in ("annotation", "outlook_scope", "relation_basis")
        },
    )
    return source


@pytest.mark.parametrize("polarity", [-1, -0.25, 0, 0.5, 1])
def test_outlook_continuous_and_neutral(polarity):
    source = outlook_item(polarity, price=0.95)
    before = deepcopy(source)
    result = review([source])
    row = result["rows"][0]
    assert row["signal_kind"] == "annotated_outlook"
    assert row["signal_value"] == polarity
    assert "action" not in row
    assert row["price_plus_directional"] == pytest.approx(min(1, max(0, 0.95 + 0.1 * polarity)))
    assert result["changed_from_price"]["price_plus_directional"]["rows"] == int(polarity != 0)
    assert source == before


def test_mixed_kinds_share_dates_and_group_weighting():
    result = review(
        [
            item(price=0.2, y=1),
            outlook_item(name="b", fund="000002", price=0.4, y=1),
            outlook_item(name="c", target="2025-01-06", price=0.8, y=0),
        ]
    )
    assert result["aggregate"]["price_only"]["brier_score"] == pytest.approx(0.57)
    groups = result["by_signal_kind"]
    assert groups["self_reported_action"]["aggregate"]["price_only"][
        "brier_score"
    ] == pytest.approx(0.64)
    assert groups["annotated_outlook"]["aggregate"]["price_only"]["brier_score"] == pytest.approx(
        0.5
    )
    assert groups["annotated_outlook"]["outcome_counts"] == {"up": 1, "not_up": 1}
    assert result["leave_one_target_date_out"]["2025-01-03"]["price_only"]["n"] == 1
    with pytest.raises(ValueError, match="目标日重复"):
        review([item(), outlook_item(name="b")])


@pytest.mark.parametrize(
    "field,value",
    [
        ("polarity", None),
        ("polarity", True),
        ("polarity", "-1"),
        ("polarity", float("nan")),
        ("polarity", -2),
        ("evidence_id", "other"),
        ("fund_code", "000002"),
        ("method_id", " "),
        ("rationale", " "),
        ("contexts", []),
        ("contexts", [{"quote": "quote", "target": None}]),
    ],
)
def test_outlook_annotation_conflicts(field, value):
    source = outlook_item()
    source["case"]["annotation"][field] = value
    with pytest.raises(ValueError):
        review([source])


@pytest.mark.parametrize(
    "field,value",
    [
        ("outlook_scope", "unknown"),
        ("relation_basis", []),
        ("relation_basis", [" "]),
        ("timestamp_policy", "unknown"),
        ("cutoff_date", "2025-01-01"),
        ("annotation", {"polarity": -1}),
    ],
)
def test_outlook_saved_context_conflicts(field, value):
    source = outlook_item()
    source["result"]["outlook_context"][field] = value
    with pytest.raises(ValueError):
        review([source])


@pytest.mark.parametrize(
    "field,value",
    [
        ("signal_kind", "self_reported_action"),
        ("annotation_field_used", "panic_level"),
        ("annotation_method_status", "registered"),
        ("outlook_context", None),
    ],
)
def test_outlook_result_binding_required(field, value):
    source = outlook_item()
    source["result"][field] = value
    with pytest.raises(ValueError):
        review([source])


def test_protocol_annotation_defaults_and_substantive_difference():
    source = outlook_item()
    source["protocol"]["annotation"] = deepcopy(source["case"]["annotation"])
    assert review([source])["status"] == "completed"
    source["protocol"]["annotation"]["contexts"][0]["horizon"] = "next month"
    with pytest.raises(ValueError, match="协议与案例 annotation"):
        review([source])


def test_outlook_protocol_relation_narrative_and_structured_checks():
    source = outlook_item()
    source["protocol"]["relation_basis"] = "Earlier protocol's description of source documents."
    row = review([source])["rows"][0]
    assert row["protocol_relation_basis_status"] == "narrative_provenance"
    assert row["protocol_relation_basis_note"] == source["protocol"]["relation_basis"]
    source["protocol"]["relation_basis"] = list(source["case"]["relation_basis"])
    assert review([source])["status"] == "completed"
    for conflict in (["different basis"], " ", [], None, 12):
        source["protocol"]["relation_basis"] = conflict
        with pytest.raises(ValueError):
            review([source])


def test_equal_dates_and_leave_whole_day_out():
    inputs = [
        item(),
        item("b", "000002", price=0.4),
        item("c", target="2025-01-06", price=0.8, y=0, action="sell"),
    ]
    before = deepcopy(inputs)
    result = review(inputs)
    assert result["aggregate"]["price_only"]["brier_score"] == pytest.approx(0.57)
    assert result["aggregate"]["price_only"]["n_target_dates"] == 2
    loo = result["leave_one_target_date_out"]
    assert loo["2025-01-03"]["price_only"]["n"] == 1
    assert loo["2025-01-03"]["price_only"]["brier_score"] == pytest.approx(0.64)
    assert loo["2025-01-06"]["price_only"]["brier_score"] == pytest.approx(0.5)
    assert result["per_case"]["a"]["price_plus_directional"][
        "delta_brier_vs_price"
    ] == pytest.approx(-0.15)
    assert result["outcome_counts"] == {"up": 2, "not_up": 1}
    assert result["changed_from_price"]["price_plus_directional"] == {"rows": 3, "target_dates": 2}
    assert result["rows"][0]["action_scope"] == "fund_product"
    assert inputs == before


def test_single_day_empty_remainder_and_clipping():
    result = review([item(price=0.95), item("b", "000002", price=0.02, action="sell")])
    assert result["leave_one_target_date_out"] == {"2025-01-03": None}
    assert result["rows"][0]["constant_shift_up"] == 1
    assert result["rows"][1]["constant_shift_down"] == 0
    assert result["fit_count"] == 0
    assert result["probability_contrasts"]["input_target_dates"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("y_up", True),
        ("y_up", 2),
        ("mean_label", 0),
        ("price_only", None),
        ("price_only", "0.2"),
        ("price_only", float("nan")),
        ("constant_half", 0.4),
        ("price_plus_directional", 0.8),
    ],
)
def test_prediction_conflicts(field, value):
    source = item()
    source["result"]["development_predictions"][0][field] = value
    with pytest.raises(ValueError):
        review([source])


@pytest.mark.parametrize(
    "parent,field,value",
    [
        ("result", "method_id", "other"),
        ("result", "status", "failed"),
        ("result", "evaluation_status", "live"),
        ("result", "training_rows", True),
        ("result", "training_last_target", "2025-01-02"),
        ("result", "training_first_base", "2025-01-01"),
        ("result", "fund_code", "000003"),
        ("result", "development_predictions", []),
        ("result", "common_metrics", None),
        ("protocol", "probability_step", 0.2),
        ("protocol", "probability_step", True),
        ("protocol", "selection_closed", False),
        ("protocol", "signal_kind", "annotated_outlook"),
        ("protocol", "base_date", "2025-01-01"),
        ("case", "cutoff_date", "2025-01-03"),
        ("case", "target_date", "2025-01-06"),
        ("case", "action", "hold"),
        ("case", "action_scope", "sector_stock_proxy"),
        ("case", "action_scope", "unknown"),
    ],
)
def test_context_conflicts(parent, field, value):
    source = item()
    source[parent][field] = value
    with pytest.raises(ValueError):
        review([source])


def test_old_score_mismatch_and_duplicate_identity():
    source = item()
    source["result"]["common_metrics"]["price_only"]["brier_score"] = 0.2
    with pytest.raises(ValueError, match="原评分"):
        review([source])
    with pytest.raises(ValueError, match="目标日重复"):
        review([item(), item("b")])
    with pytest.raises(ValueError, match="名称"):
        review([item(), item(fund="000002")])


def test_serialized_precision_tolerance():
    source = item()
    source["result"]["common_metrics"]["price_only"]["brier_score"] += 1e-10
    assert review([source])["status"] == "completed"


def test_explicit_null_cutoff_and_result_context_match():
    source = item()
    source["case"]["cutoff_date"] = None
    source["protocol"]["cutoff_date"] = None
    source["result"]["action_context"] = {"action": "buy", "cutoff_date": "2025-01-02"}
    assert review([source])["status"] == "completed"


@pytest.mark.parametrize(
    "field,value",
    [
        ("action", "sell"),
        ("timestamp_policy", "displayed_time_archive_assumption"),
        ("cutoff_date", "2025-01-01"),
        ("action_target", "other product"),
        ("relation_basis", ["other basis"]),
    ],
)
def test_conflicting_result_context(field, value):
    source = item()
    source["result"]["action_context"] = {"action": "buy", field: value}
    with pytest.raises(ValueError, match="上下文"):
        review([source])


@pytest.mark.parametrize(
    "field,value",
    [
        ("action_target", 12),
        ("action_target", " "),
        ("relation_basis", "wrong"),
        ("relation_basis", [12]),
        ("relation_basis", [" "]),
        ("cutoff_date", []),
        ("cutoff_date", ""),
    ],
)
def test_context_field_types(field, value):
    source = item()
    source["case"][field] = value
    with pytest.raises(ValueError):
        review([source])


def test_weekend_proxy_and_original_result_context():
    source = item(target="2025-01-06")
    context = {
        "action": "buy",
        "action_scope": "tracked_index_proxy",
        "action_target": "CSI300",
        "relation_basis": ["synthetic document"],
        "cutoff_date": "2025-01-04",
        "timestamp_policy": "displayed_time_archive_assumption",
    }
    source["case"].update(context)
    source["protocol"].update(context)
    source["result"]["action_context"] = dict(context)
    assert review([source])["rows"][0]["action_scope"] == "tracked_index_proxy"
    source["result"]["action_context"]["action_scope"] = "sector_stock_proxy"
    with pytest.raises(ValueError, match="上下文"):
        review([source])


def request_file(tmp_path, source=None):
    source = item() if source is None else source

    def save(name, value):
        raw = json.dumps(value).encode()
        (tmp_path / name).write_bytes(raw)
        return {"path": name, "sha256": sha256(raw).hexdigest()}

    refs = {key: save(key + ".json", source[key]) for key in ("result", "case", "protocol")}
    request = {
        "evaluation_status": "development_reuse",
        "selection_basis": "synthetic fixed set",
        "probability_step": 0.1,
        "inputs": [
            {
                "name": "a",
                **refs,
                "provenance": [save("review.json", {"binding": "synthetic checked"})],
                "expected_method_id": "synthetic",
                "execution_history": "synthetic example",
            }
        ],
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    return path


@pytest.mark.parametrize("factory", [item, outlook_item])
def test_cli_readonly_and_context(tmp_path, monkeypatch, factory):
    path = request_file(tmp_path, factory())
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    fail = Mock(side_effect=AssertionError("model or network called"))
    for name in ("fit", "predict", "predict_proba"):
        monkeypatch.setattr(Pipeline, name, fail)
    monkeypatch.setattr(joblib, "load", fail)
    monkeypatch.setattr(socket, "create_connection", fail)
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    response = CliRunner().invoke(
        app,
        [
            "--config",
            str(config),
            "--data-dir",
            str(tmp_path / "ledger"),
            "action-case-review",
            str(path),
        ],
    )
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)
    assert result["contexts"][0]["input"]["execution_history"] == "synthetic example"
    assert result["source_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert len(result["diagnostic_method"]["code_sha256"]) == 6
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    fail.assert_not_called()


@pytest.mark.parametrize("file", ["result.json", "case.json", "protocol.json", "review.json"])
def test_changed_input_rejected(tmp_path, file):
    path = request_file(tmp_path)
    with (tmp_path / file).open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="哈希"):
        review_action_files(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("probability_step", True),
        ("probability_step", "0.1"),
        ("probability_step", 0),
        ("selection_basis", " "),
        ("inputs", []),
    ],
)
def test_request_rejects_invalid_scope(tmp_path, field, value):
    path = request_file(tmp_path)
    request = json.loads(path.read_bytes())
    request[field] = value
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError):
        review_action_files(path)


def current_gold_item():
    """显式开发上限随案例、协议和结果一同传递。"""
    source = item(target="2026-07-28")
    source["case"].update(
        base_date="2026-07-27",
        action_scope="gold_asset_proxy",
        action_target="unnamed gold ETF",
        relation_basis=["gold asset proxy"],
    )
    source["result"]["development_predictions"][0]["base_nav_date"] = "2026-07-27"
    for key in ("case", "protocol", "result"):
        source[key]["development_target_before"] = "2026-10-01"
    return source


def test_current_gold_proxy_roundtrip():
    row = review([current_gold_item()])["rows"][0]
    assert row["action_scope"] == "gold_asset_proxy"
    assert row["development_target_before"] == "2026-10-01"


@pytest.mark.parametrize("key", ["case", "protocol", "result"])
@pytest.mark.parametrize("before", [None, "2026-09-01", "2026-10-02"])
def test_review_rejects_mismatched_or_expanded_current_window(key, before):
    source = current_gold_item()
    if before is None:
        source[key].pop("development_target_before")
    else:
        source[key]["development_target_before"] = before
    with pytest.raises(ValueError, match="开发|目标日期范围"):
        review([source])
