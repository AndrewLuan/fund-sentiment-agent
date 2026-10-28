# 功能概述：用临时合成三列 XLSX 验证 CMIN 标题档案，不读取实际标题、净值或训练模型。
# 主要职责：_source 生成字节/仓库清单；测试核对完整行序、重复、占位来源、日期范围、
# Git blob/SHA256/字节数及真实获取时间；日期拒绝年/月精度和歧义格式。特征测试核对固定词表逐标题布尔计数、全来源
# 分母、零记录日 NaN、全部基金键保留、自然日滞后与已有 archive_assumption 消费兼容。
# 代码库关系：仅调用 titles 公开函数及 experiment 的纯档案校验/合并 helper；不调用训练器。
# 输入输出与副作用：openpyxl 在 tmp_path 写合成工作簿，返回结构与输入清单做深拷贝核对；
# 全部测试无网络、LLM、真实基金资料或正式预测；不把本地摘要当作签名认证。
# 多文件来源和既有 audit 的显式时间质疑均在特征准备前阻断，未验证声明原样传递。

import hashlib
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from fund_research import titles
from fund_research.experiment import _add_sentiment, _archive_context
from fund_research.titles import TITLE_FEATURES, prepare_title_features, read_cmin_titles


def _source(tmp_path, rows=None, *, name="one", extra_sheet=False):
    if rows is None:
        rows = [
            [datetime(2018, 1, 1), "快跑快跑：不要恐慌", "--"],
            [datetime(2018, 1, 1), "快跑快跑：不要恐慌", "--"],
            ["2018-01-02", "暴跌与大跌后下跌", "合成报纸"],
        ]
    workbook = Workbook()
    for row in rows:
        workbook.active.append(row)
    if extra_sheet:
        workbook.create_sheet("additional")
    path = tmp_path / f"{name}.xlsx"
    workbook.save(path)
    raw = path.read_bytes()
    return {
        "xlsx_path": str(path),
        "repository_path": f"dataset/{name}.xlsx",
        "commit_sha": "a" * 40,
        "git_blob_sha": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "retrieved_at": "2024-01-02T12:00:00+00:00",
        "url": f"https://example.com/repo/{name}.xlsx",
        "extra_note": {"synthetic": True},
    }


def _keys(dates=("2018-01-02", "2018-01-03", "2018-01-04")):
    return pd.DataFrame({"fund_code": ["000001"] * len(dates), "base_nav_date": list(dates)})


def test_nested_second_source_temporal_issue_blocks_before_reading_any_workbook(
    tmp_path, monkeypatch
):
    sources = [_source(tmp_path), _source(tmp_path, name="two")]
    sources[1]["temporal_integrity"] = {
        "status": "rejected",
        "reason": "synthetic mismatch",
        "evidence_refs": ["evidence.json"],
    }
    monkeypatch.setattr(
        titles, "_read_rows", lambda *a: pytest.fail("blocked source must not parse")
    )
    with pytest.raises(ValueError, match=r"sources\[1\].temporal_integrity"):
        read_cmin_titles(sources)


def test_prepared_title_audit_cannot_bypass_explicit_temporal_issue(tmp_path):
    source = _source(tmp_path)
    source["temporal_integrity"] = {
        "status": "unverified",
        "reason": " still unknown ",
        "evidence_refs": ["local/unread.json"],
    }
    archive = read_cmin_titles([source])
    prepared = prepare_title_features(archive, _keys())
    assert prepared["provenance"]["manifest"]["title_archive_audit"]["files"][0]["source"] == source
    archive["audit"]["files"][0]["source"]["temporal_integrity"]["status"] = "challenged"
    with pytest.raises(ValueError, match="来源时间判断阻止研究"):
        prepare_title_features(archive, _keys())


def test_read_keeps_source_order_original_rows_duplicates_and_complete_provenance(tmp_path):
    first = _source(tmp_path)
    second = deepcopy(first)
    second["repository_path"] = "dataset/same-content.xlsx"
    second["retrieved_at"] = "2024-01-03T12:00:00+00:00"
    sources = [first, second]
    original = deepcopy(sources)
    archive = read_cmin_titles(sources)
    rows, audit = archive["rows"], archive["audit"]
    assert len(rows) == 6
    assert (
        rows["repository_path"].tolist()
        == [first["repository_path"]] * 3 + [second["repository_path"]] * 3
    )
    assert rows["excel_row"].tolist() == [1, 2, 3, 1, 2, 3]
    assert rows["title"].iloc[0] == rows["title"].iloc[1] == "快跑快跑：不要恐慌"
    assert rows["source_placeholder"].tolist() == [True, True, False] * 2
    assert rows["source_sha256"].eq(first["sha256"]).all()
    assert audit["row_count"] == 6 and audit["source_placeholder_rows"] == 4
    assert audit["duplicate_title_rows"] == 6 and audit["duplicate_title_excess_rows"] == 4
    assert audit["duplicate_full_rows"] == 6 and audit["duplicate_full_excess_rows"] == 4
    assert audit["files"][0]["duplicate_full_excess_rows"] == 1
    assert audit["source_date_range"] == {"start": "2018-01-01", "end": "2018-01-02"}
    missing_months = audit["files"][0]["missing_months_in_declared_calendar"]
    assert len(missing_months) == 47 and "2018-02" in missing_months
    assert [item["source"] for item in audit["files"]] == original
    assert sources == original
    json.dumps(audit, allow_nan=False)
    audit["files"][0]["source"]["extra_note"]["synthetic"] = False
    assert sources == original


def test_features_use_literal_title_hits_all_rows_and_unknown_empty_days(tmp_path):
    first = _source(tmp_path)
    second = _source(tmp_path, [["2018-01-01", "上涨的标题", "另一报纸"]], name="two")
    second["retrieved_at"] = "2024-01-03T12:00:00+00:00"
    archive = read_cmin_titles([first, second])
    keys = pd.DataFrame(
        {
            "fund_code": ["000002", "000001", "000001", "000001"],
            "base_nav_date": ["2018-01-02", "2018-01-04", "2018-01-02", "2018-01-03"],
        }
    )
    original_keys, original_rows = keys.copy(deep=True), archive["rows"].copy(deep=True)
    original_audit = deepcopy(archive["audit"])
    result = prepare_title_features(archive, keys)
    features, provenance = result["features"], result["provenance"]
    assert features["fund_code"].tolist() == keys["fund_code"].tolist()
    assert (
        features["base_nav_date"].dt.strftime("%Y-%m-%d").tolist() == keys["base_nav_date"].tolist()
    )
    np.testing.assert_allclose(features["title_log_count"], np.log1p([3, 0, 3, 1]))
    for word in ("快跑", "恐慌"):
        assert features.loc[0, f"literal_title_share_{word}"] == pytest.approx(2 / 3)
        assert features.loc[3, f"literal_title_share_{word}"] == 0
    for word in ("暴跌", "大跌", "下跌"):
        assert features.loc[0, f"literal_title_share_{word}"] == 0
        assert features.loc[3, f"literal_title_share_{word}"] == 1
    assert features.loc[1, TITLE_FEATURES[1:]].isna().all()
    pd.testing.assert_series_equal(
        features.loc[0, TITLE_FEATURES], features.loc[2, TITLE_FEATURES], check_names=False
    )
    assert features.loc[0, "assumed_available_at"] == pd.Timestamp("2018-01-02T12:00:00+08:00")
    assert features.loc[0, "cutoff_at"] == pd.Timestamp("2018-01-02T23:00:00+08:00")
    assert provenance["retrieved_at"] == second["retrieved_at"]
    assert (
        provenance["manifest"]["method"]["code_sha256"]
        == hashlib.sha256(Path(titles.__file__).read_bytes()).hexdigest()
    )
    assert provenance["manifest"]["title_archive_audit"] == original_audit
    assert "observed_at" not in features.columns
    assert "observed_at" not in json.dumps(provenance, allow_nan=False)
    pd.testing.assert_frame_equal(keys, original_keys)
    pd.testing.assert_frame_equal(archive["rows"], original_rows)
    assert archive["audit"] == original_audit


def test_archive_context_and_feature_merge_accept_output_without_training(tmp_path):
    archive = read_cmin_titles([_source(tmp_path)])
    keys = _keys()
    prepared = prepare_title_features(archive, keys)
    assumption = _archive_context(prepared["provenance"])
    samples = keys.copy()
    samples["base_nav_date"] = pd.to_datetime(samples["base_nav_date"])
    samples["target_nav_date"] = samples["base_nav_date"] + np.timedelta64(1, "D")
    merged, feature_columns = _add_sentiment(
        samples,
        prepared["features"],
        time_mode="archive_assumption",
        availability_assumption=assumption,
    )
    assert feature_columns == TITLE_FEATURES and len(merged) == len(keys)
    assert merged.loc[2, TITLE_FEATURES[1:]].isna().all()
    with pytest.raises(ValueError, match="显式"):
        _add_sentiment(samples, prepared["features"])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sha256", "0" * 64, "SHA256"),
        ("bytes", 1, "bytes"),
        ("bytes", True, "bytes"),
        ("git_blob_sha", "0" * 40, "Git blob"),
        ("git_blob_sha", "short", "git_blob_sha"),
        ("commit_sha", "short", "commit_sha"),
        ("retrieved_at", "2024-01-01", "带时区"),
        ("retrieved_at", "2099-01-01T00:00:00Z", "当前时间"),
        ("url", "file:///local", "URL"),
        ("repository_path", "../outside.xlsx", "repository_path"),
        ("repository_path", "./one.xlsx", "repository_path"),
    ],
)
def test_rejects_wrong_bytes_or_incomplete_source_metadata(tmp_path, field, value, message):
    source = _source(tmp_path)
    source[field] = value
    with pytest.raises(ValueError, match=message):
        read_cmin_titles([source])


def test_changed_file_is_rejected_before_excel_parsing(tmp_path):
    source = _source(tmp_path)
    Path(source["xlsx_path"]).write_bytes(b"changed workbook")
    with pytest.raises(ValueError, match="SHA256"):
        read_cmin_titles([source])


def test_duplicate_repository_path_is_rejected_but_same_bytes_elsewhere_are_allowed(tmp_path):
    source = _source(tmp_path)
    with pytest.raises(ValueError, match="repository_path.*重复"):
        read_cmin_titles([source, source])


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([[20180101, "标题", "报纸"]], "数字时间戳"),
        ([[True, "标题", "报纸"]], "数字时间戳"),
        ([["2017-12-31", "标题", "报纸"]], "2018–2021"),
        ([["2022-01-01", "标题", "报纸"]], "2018–2021"),
        ([["2019-02-29", "标题", "报纸"]], "日期无效"),
        ([["2018", "标题", "报纸"]], "完整 ISO"),
        ([["2018-02", "标题", "报纸"]], "完整 ISO"),
        ([["03/04/2018", "标题", "报纸"]], "完整 ISO"),
        ([["2018-01-01T12:00:00", "标题", "报纸"]], "完整 ISO"),
        ([["2018-01-01T00:00:00+08:00", "标题", "报纸"]], "完整 ISO"),
        ([[datetime(2018, 1, 1, 12), "标题", "报纸"]], "午夜"),
        ([["2018-01-01", " ", "报纸"]], "title"),
        ([["2018-01-01", 12, "报纸"]], "title"),
        ([["2018-01-01", "标题", " "]], "source_name"),
        ([["2018-01-01", "标题"]], "三列"),
        ([["2018-01-01", "标题", "报纸", "extra"]], "三列"),
        (
            [["2018-01-01", "标题", "报纸"], [None, None, None], ["2018-01-03", "标题", "报纸"]],
            "日期无效",
        ),
        ([], "非空"),
    ],
)
def test_rejects_invalid_rows_without_skipping_or_guessing(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        read_cmin_titles([_source(tmp_path, rows)])


def test_complete_iso_and_excel_datetime_keep_exact_calendar_dates(tmp_path):
    source = _source(
        tmp_path,
        [["2018-02-03", "ISO 日期", "报纸"], [datetime(2018, 3, 4), "Excel 日期", "报纸"]],
    )
    rows = read_cmin_titles([source])["rows"]
    assert rows["source_date"].tolist() == [pd.Timestamp("2018-02-03"), pd.Timestamp("2018-03-04")]


def test_rejects_extra_sheet(tmp_path):
    with pytest.raises(ValueError, match="一个工作表"):
        read_cmin_titles([_source(tmp_path, extra_sheet=True)])


@pytest.mark.parametrize("lag", [0, -1, True, 1.5, "1"])
def test_positive_integer_lag_required(tmp_path, lag):
    archive = read_cmin_titles([_source(tmp_path)])
    with pytest.raises(ValueError, match="lag_calendar_days"):
        prepare_title_features(archive, _keys(), lag_calendar_days=lag)


@pytest.mark.parametrize("hour", [-1, 24, True, 1.5, "12"])
def test_available_hour_must_not_pass_cutoff(tmp_path, hour):
    archive = read_cmin_titles([_source(tmp_path)])
    with pytest.raises(ValueError, match="available_hour"):
        prepare_title_features(archive, _keys(), available_hour=hour)


def test_configurable_lag_calendar_boundary_and_unseen_months(tmp_path):
    archive = read_cmin_titles([_source(tmp_path)])
    result = prepare_title_features(
        archive, _keys(["2018-01-03", "2022-01-02"]), lag_calendar_days=2, available_hour=23
    )
    assert result["features"]["source_date"].tolist() == [
        pd.Timestamp("2018-01-01"),
        pd.Timestamp("2021-12-31"),
    ]
    assert result["features"].loc[1, "title_log_count"] == 0
    assert result["features"].loc[1, TITLE_FEATURES[1:]].isna().all()
    assert (result["features"]["assumed_available_at"] == result["features"]["cutoff_at"]).all()
    for day in ("2018-01-01", "2022-01-02"):
        with pytest.raises(ValueError, match="超出声明"):
            prepare_title_features(archive, _keys([day]))


@pytest.mark.parametrize(
    "change",
    [
        lambda frame: frame.assign(fund_code=1),
        lambda frame: frame.assign(base_nav_date=0),
        lambda frame: frame.assign(extra=1),
        lambda frame: pd.concat([frame, frame.iloc[[0]]]),
    ],
)
def test_existing_key_contract_is_reused(tmp_path, change):
    archive = read_cmin_titles([_source(tmp_path)])
    with pytest.raises(ValueError):
        prepare_title_features(archive, change(_keys()))


@pytest.mark.parametrize("target", ["title", "intraday", "source", "audit", "identity"])
def test_modified_read_output_is_rejected(tmp_path, target):
    archive = read_cmin_titles([_source(tmp_path)])
    if target == "title":
        archive["rows"].loc[0, "title"] = "被修改的标题"
    elif target == "intraday":
        archive["rows"].loc[0, "source_date"] += np.timedelta64(1, "h")
    elif target == "source":
        archive["audit"]["files"][0]["source"]["retrieved_at"] = "2099-01-01T00:00:00Z"
    elif target == "identity":
        archive["rows"].loc[0, "excel_row"] = 5
    else:
        archive["audit"]["row_count"] = 99
    with pytest.raises(ValueError, match="摘要不一致"):
        prepare_title_features(archive, _keys())


def test_fabricated_or_empty_archive_has_no_implicit_contract():
    with pytest.raises(ValueError, match="read_cmin_titles"):
        prepare_title_features({"rows": pd.DataFrame(), "audit": {}}, _keys())
    with pytest.raises(ValueError, match="sources"):
        read_cmin_titles([])
