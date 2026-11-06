"""用合成多对象消息验证逐基金风险交接，不读真实材料或行情。

覆盖对象范围标签与原标签分离、一般市场不转基金值、日期/标签缺失、重复内容、
完整关联矩阵与原句约束。CLI只读临时JSON，schema可用，原输入字节和内容保持不变。
行业范围关系须保留独立类别和引用依据，不由类别自动推导证券或组合权重。
"""

import copy
import json
from hashlib import sha256

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.fund_risk import summarize_fund_risk


@pytest.fixture
def request_data():
    return {
        "review_ref": "synthetic-protocol",
        "fund_codes": ["000051", "161725"],
        "messages": [
            {
                "case": {
                    "case_id": "mixed",
                    "text": "沪深300适合长期持有。白酒指数短期可能下跌。",
                    "label": "present",
                    "source_date": "2025-08-20",
                },
                "source_ref": "synthetic-source",
                "relations": [
                    {
                        "fund_code": "000051",
                        "relation": "tracked_index",
                        "risk_label": "absent",
                        "rationale": "对象仅为沪深300，保留长期观点。",
                        "basis_refs": ["synthetic-300-basis"],
                        "contexts": [
                            {
                                "quote": "沪深300适合长期持有。",
                                "target": "沪深300",
                                "horizon": "长期",
                            }
                        ],
                    },
                    {
                        "fund_code": "161725",
                        "relation": "tracked_index",
                        "risk_label": "present",
                        "rationale": "仅为白酒指数风险。",
                        "basis_refs": ["synthetic-liquor-basis"],
                        "contexts": [
                            {
                                "quote": "白酒指数短期可能下跌。",
                                "target": "白酒指数",
                                "horizon": "短期",
                            }
                        ],
                    },
                ],
            }
        ],
    }


def test_asset_scoped_labels_do_not_inherit_whole_message(request_data):
    before = copy.deepcopy(request_data)
    result = summarize_fund_risk(request_data)
    assert request_data == before
    assert result["input"]["messages"][0]["case"] == before["messages"][0]["case"]
    context = result["input"]["messages"][0]["relations"][0]["contexts"][0]
    assert context["quote"] == "沪深300适合长期持有。"
    assert context["horizon"] == "长期"
    assert context["speaker"] is None
    assert result["usage"] == "semantic_review_only"
    assert result["forecast_feature_ready"] is False
    assert result["historical_availability_verified"] is False
    rows = {row["fund_code"]: row for row in result["by_fund_source_date"]}
    assert rows["000051"]["risk_share"] == 0
    assert rows["161725"]["risk_share"] == 1
    json.dumps(result, allow_nan=False)


def test_general_market_and_unknown_do_not_become_zero_risk(request_data):
    for relation, kind in zip(
        request_data["messages"][0]["relations"], ["general_market", "unresolved"], strict=True
    ):
        relation.update(relation=kind, risk_label="unresolved", basis_refs=[])
    result = summarize_fund_risk(request_data)
    for row in result["by_fund_source_date"]:
        assert row["messages"] == 1
        assert row["specific_messages"] == row["resolved_specific_messages"] == 0
        assert row["risk_share"] is None


def test_unknown_date_and_label_remain_distinct(request_data):
    request_data["messages"][0]["case"]["source_date"] = None
    request_data["messages"][0]["relations"][1]["risk_label"] = "unresolved"
    rows = summarize_fund_risk(request_data)["by_fund_source_date"]
    assert [row["resolved_specific_messages"] for row in rows] == [1, 0]
    assert [row["unresolved_specific_messages"] for row in rows] == [0, 1]
    assert all(row["source_date"] is None and row["risk_share"] is None for row in rows)


def test_declared_sector_scope_keeps_category_and_requires_basis(request_data):
    relation = request_data["messages"][0]["relations"][1]
    relation["relation"] = "sector_scope"
    relation["rationale"] = "已声明白酒证券行业范围，不认证持仓或权重。"
    result = summarize_fund_risk(request_data)
    row = result["by_fund_source_date"][1]
    assert row["relations"] == {"sector_scope": 1}
    assert row["risk_share"] == 1
    assert result["forecast_feature_ready"] is False
    assert result["input"]["messages"][0]["relations"][1]["basis_refs"] == [
        "synthetic-liquor-basis"
    ]
    relation["basis_refs"] = []
    with pytest.raises(ValueError, match="依据引用"):
        summarize_fund_risk(request_data)


def test_different_identity_duplicate_text_kept_with_explicit_denominator(request_data):
    duplicate = copy.deepcopy(request_data["messages"][0])
    duplicate["case"]["case_id"] = "same-text-another-source"
    duplicate["relations"][1]["risk_label"] = "unresolved"
    request_data["messages"].append(duplicate)
    result = summarize_fund_risk(request_data)
    assert result["message_count"] == 2
    rows = result["by_fund_source_date"]
    assert rows[0]["resolved_specific_messages"] == 2
    assert rows[1]["resolved_specific_messages"] == 1
    assert rows[1]["unresolved_specific_messages"] == 1
    assert rows[1]["risk_share"] == 1
    changed = copy.deepcopy(request_data)
    changed["messages"][1]["source_ref"] += "-revision"
    assert summarize_fund_risk(changed)["input_sha256"] != result["input_sha256"]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "outside", "same_id"])
def test_identity_and_complete_mapping_required(request_data, problem):
    relations = request_data["messages"][0]["relations"]
    if problem == "missing":
        relations.pop()
    elif problem == "duplicate":
        relations[1]["fund_code"] = relations[0]["fund_code"]
    elif problem == "outside":
        relations[1]["fund_code"] = "999999"
    else:
        request_data["messages"].append(copy.deepcopy(request_data["messages"][0]))
    with pytest.raises(ValueError):
        summarize_fund_risk(request_data)


@pytest.mark.parametrize("problem", ["quote", "basis", "target", "market_label", "date"])
def test_unsupported_or_invalid_declarations_rejected(request_data, problem):
    relation = request_data["messages"][0]["relations"][0]
    if problem == "quote":
        relation["contexts"][0]["quote"] = "不存在的句子"
    elif problem == "basis":
        relation["basis_refs"] = []
    elif problem == "target":
        relation["contexts"][0]["target"] = None
    elif problem == "market_label":
        relation["relation"] = "general_market"
    else:
        request_data["messages"][0]["case"]["source_date"] = "2025-8-20"
    with pytest.raises(ValueError):
        summarize_fund_risk(request_data)


def test_empty_batch_and_cli_read_only(tmp_path, request_data):
    request_data["messages"] = []
    source = tmp_path / "input.json"
    source.write_text(json.dumps(request_data), encoding="utf-8")
    original = source.read_bytes()
    runner = CliRunner()
    result = runner.invoke(app, ["fund-risk-coverage", str(source)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["message_count"] == 0
    assert report["by_fund_source_date"] == []
    assert [row["specific_messages"] for row in report["by_fund"]] == [0, 0]
    assert report["source_sha256"] == sha256(original).hexdigest()
    assert source.read_bytes() == original
    assert list(tmp_path.iterdir()) == [source]
    schema = runner.invoke(app, ["schema", "fund-risk"])
    assert schema.exit_code == 0
    assert json.loads(schema.stdout)["title"] == "FundRiskRequest"
