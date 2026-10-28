# 功能概述：用临时合成 XLSX 验证本地 EPU 适配，不读取真实基金净值或研究留出集。
# 主要职责：_workbook 生成两列日频表及下载清单；测试检查精确日历滞后、log1p 数值、
# 上海时区、行审计、文件哈希、来源留存，以及坏页脚、缺日、重复和非有限值拒绝。
# 代码库关系：仅调用 fund_research.epu.prepare_epu_features；复用 openpyxl 写测试
# 工作簿和 pandas 断言返回特征，不调用实验训练器、网络、CLI 或额外模型。
# 输入输出与副作用：仅在 pytest tmp_path 写合成文件；测试真实时间只用于拒绝未来下载，
# 成功路径使用固定过去时间，并验证调用者 DataFrame 和下载清单未被修改。
# 显式来源时间判断须在工作簿解析前阻断；未验证判断完整保留，不访问所列证据引用。

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from fund_research import epu
from fund_research.epu import prepare_epu_features

pytestmark = pytest.mark.filterwarnings(
    "error:The 'generic' unit for NumPy timedelta:DeprecationWarning"
)


def _workbook(tmp_path, rows=None, *, columns=None, sheet_name="CNEPU_Daily"):
    if rows is None:
        rows = [
            ["2015.01.01", 0],
            ["2015.01.02", 99],
            ["2015.01.03", 3],
            [None, None],
            ["18 June 2022 updated", None],
        ]
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = sheet_name
    worksheet.append(columns or ["Date", "CNEPU_Daily"])
    for row in rows:
        worksheet.append(row)
    path = tmp_path / "epu.xlsx"
    workbook.save(path)
    raw = path.read_bytes()
    manifest = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "retrieved_at": "2024-01-02T12:30:00+00:00",
        "source_url": "https://example.org/epu.xlsx",
        "license_note": "synthetic test input",
        "headers": {"ETag": "synthetic"},
    }
    return path, manifest


@pytest.fixture
def keys():
    return pd.DataFrame(
        {
            "fund_code": ["000002", "000001", "000001"],
            "base_nav_date": ["2015-01-04", "2015-01-02", "2015-01-04"],
        }
    )


def test_exact_calendar_join_transform_times_and_full_provenance(tmp_path, keys):
    path, manifest = _workbook(tmp_path)
    original_keys, original_manifest = keys.copy(deep=True), deepcopy(manifest)
    result = prepare_epu_features(path, manifest, keys)
    features, source = result["features"], result["provenance"]
    assert list(features.columns) == [
        "fund_code",
        "base_nav_date",
        "source_date",
        "assumed_available_at",
        "cutoff_at",
        "log_epu",
    ]
    assert features["fund_code"].tolist() == ["000002", "000001", "000001"]
    assert features["source_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2015-01-03",
        "2015-01-01",
        "2015-01-03",
    ]
    np.testing.assert_allclose(features["log_epu"], np.log1p([3, 0, 3]))
    assert str(features["assumed_available_at"].dt.tz) == "Asia/Shanghai"
    assert features["assumed_available_at"].iloc[0] == pd.Timestamp("2015-01-04T12:00:00+08:00")
    assert features["cutoff_at"].iloc[0] == pd.Timestamp("2015-01-04T23:00:00+08:00")
    assert source["kind"] == "historical_archive"
    assert source["retrieved_at"] == manifest["retrieved_at"]
    assert source["availability_assumption"] == {
        "lag_calendar_days": 1,
        "available_hour": 12,
        "timezone": "Asia/Shanghai",
    }
    assert source["manifest"]["sha256"] == manifest["sha256"]
    assert source["manifest"]["source_manifest"] == manifest
    assert source["manifest"]["row_audit"] == {
        "sheet_name": "CNEPU_Daily",
        "raw_rows": 5,
        "data_rows": 3,
        "source_date_range": {"start": "2015-01-01", "end": "2015-01-03"},
        "removed_rows": [
            {"excel_row": 5, "kind": "blank", "cells": ["", ""]},
            {"excel_row": 6, "kind": "known_footer", "cells": ["18 June 2022 updated", ""]},
        ],
    }
    assert (
        source["manifest"]["method"]["code_sha256"]
        == hashlib.sha256(Path(epu.__file__).read_bytes()).hexdigest()
    )
    assert "observed_at" not in features
    assert "observed_at" not in json.dumps(source, ensure_ascii=False, allow_nan=False)
    pd.testing.assert_frame_equal(keys, original_keys)
    assert manifest == original_manifest
    source["manifest"]["source_manifest"]["headers"]["ETag"] = "changed copy"
    assert manifest == original_manifest


def test_configurable_positive_calendar_lag_and_hour(tmp_path):
    path, manifest = _workbook(tmp_path)
    keys = pd.DataFrame({"fund_code": ["000001"], "base_nav_date": ["2015-01-04"]})
    result = prepare_epu_features(path, manifest, keys, lag_calendar_days=2, available_hour=0)
    row = result["features"].iloc[0]
    assert row["source_date"] == pd.Timestamp("2015-01-02")
    assert row["assumed_available_at"] == pd.Timestamp("2015-01-04T00:00:00+08:00")
    assert row["log_epu"] == pytest.approx(np.log1p(99))
    assert result["provenance"]["availability_assumption"]["lag_calendar_days"] == 2


@pytest.mark.parametrize("status", ["challenged", "rejected"])
def test_temporal_issue_blocks_epu_before_parsing(tmp_path, keys, monkeypatch, status):
    path, manifest = _workbook(tmp_path)
    manifest["temporal_integrity"] = {
        "status": status,
        "reason": "synthetic mismatch",
        "evidence_refs": ["local/report.json"],
    }
    monkeypatch.setattr(epu, "_read_index", lambda *a: pytest.fail("blocked source must not parse"))
    with pytest.raises(ValueError, match="来源时间判断阻止研究"):
        prepare_epu_features(path, manifest, keys)


def test_unverified_epu_assessment_preserved(tmp_path, keys):
    path, manifest = _workbook(tmp_path)
    manifest["temporal_integrity"] = {
        "status": "unverified",
        "reason": " still unknown ",
        "evidence_refs": ["local/unread.json"],
    }
    result = prepare_epu_features(path, manifest, keys)
    assert result["provenance"]["manifest"]["source_manifest"] == manifest


def test_key_column_order_does_not_change_features(tmp_path, keys):
    path, manifest = _workbook(tmp_path)
    result = prepare_epu_features(path, manifest, keys[["base_nav_date", "fund_code"]])
    expected = prepare_epu_features(path, manifest, keys)
    pd.testing.assert_frame_equal(result["features"], expected["features"])


@pytest.mark.parametrize("lag", [0, -1, True, 1.5, "1"])
def test_rejects_invalid_lag(tmp_path, keys, lag):
    path, manifest = _workbook(tmp_path)
    with pytest.raises(ValueError, match="lag_calendar_days"):
        prepare_epu_features(path, manifest, keys, lag_calendar_days=lag)


@pytest.mark.parametrize("hour", [-1, 23, 24, True, 1.5, "12"])
def test_rejects_invalid_hour(tmp_path, keys, hour):
    path, manifest = _workbook(tmp_path)
    with pytest.raises(ValueError, match="available_hour"):
        prepare_epu_features(path, manifest, keys, available_hour=hour)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("sha256", "0" * 64, "SHA256"),
        ("sha256", "short", "sha256"),
        ("bytes", 1, "bytes"),
        ("bytes", True, "bytes"),
        ("retrieved_at", "2024-01-01", "带时区"),
        ("retrieved_at", None, "带时区"),
        ("retrieved_at", "not a timestamp", "真实下载"),
        ("retrieved_at", "2100-01-01T00:00:00Z", "当前时间"),
    ],
)
def test_rejects_invalid_download_manifest(tmp_path, keys, field, value, error):
    path, manifest = _workbook(tmp_path)
    manifest[field] = value
    with pytest.raises(ValueError, match=error):
        prepare_epu_features(path, manifest, keys)


def test_rejects_changed_file_before_excel_parse(tmp_path, keys):
    path, manifest = _workbook(tmp_path)
    path.write_bytes(b"not the originally downloaded workbook")
    with pytest.raises(ValueError, match="SHA256"):
        prepare_epu_features(path, manifest, keys)


@pytest.mark.parametrize(
    "rows,error",
    [
        ([["2015.01.01", 1], ["unknown updated footer", None]], "未知日期或页脚"),
        ([["2015.02.30", 1]], "日期无效"),
        ([["2015.01.01", 1], ["2015.01.01", 2]], "来源日期重复"),
        ([["2015.01.01", 1], ["2015.01.03", 2]], "缺失自然日"),
        ([["18 June 2022 updated", None], ["2015.01.01", 1]], "页脚后"),
        ([["18 June 2022 updated", None], ["18 June 2022 updated", None]], "页脚重复"),
        ([[None, 1]], "未知日期或页脚"),
        ([["18 June 2022 updated", None]], "没有日频数据"),
    ],
)
def test_rejects_unknown_rows_and_incomplete_calendar(tmp_path, keys, rows, error):
    path, manifest = _workbook(tmp_path, rows)
    with pytest.raises(ValueError, match=error):
        prepare_epu_features(path, manifest, keys)


@pytest.mark.parametrize("value", [-1, "inf", "-inf", "NaN", "bad", True, None])
def test_rejects_missing_nonfinite_negative_or_boolean_epu(tmp_path, keys, value):
    path, manifest = _workbook(tmp_path, [["2015.01.01", value]])
    with pytest.raises(ValueError, match="非负有限数值"):
        prepare_epu_features(path, manifest, keys)


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda frame: pd.concat([frame, frame.iloc[[0]]]), "键重复"),
        (lambda frame: frame.assign(extra=1), "仅含"),
        (lambda frame: frame.assign(fund_code=1), "六位数字字符串"),
        (lambda frame: frame.assign(base_nav_date=None), "空值"),
        (lambda frame: frame.assign(base_nav_date=0), "数字时间戳"),
        (lambda frame: frame.assign(base_nav_date="2015-01-02T12:00:00"), "日内时间"),
        (lambda frame: frame.assign(base_nav_date="2015-01-02T00:00:00+08:00"), "无时区"),
        (lambda frame: frame.head(0), "不能为空"),
    ],
)
def test_rejects_ambiguous_or_invalid_keys(tmp_path, keys, change, error):
    path, manifest = _workbook(tmp_path)
    with pytest.raises(ValueError, match=error):
        prepare_epu_features(path, manifest, change(keys))


def test_missing_exact_source_date_never_fills_from_last_available(tmp_path):
    path, manifest = _workbook(tmp_path)
    keys = pd.DataFrame({"fund_code": ["000001"], "base_nav_date": ["2015-01-05"]})
    with pytest.raises(ValueError, match="不填充.*2015-01-04"):
        prepare_epu_features(path, manifest, keys)


def test_rejects_changed_excel_schema(tmp_path, keys):
    path, manifest = _workbook(tmp_path, columns=["Date", "Another_Index"])
    with pytest.raises(ValueError, match="两列"):
        prepare_epu_features(path, manifest, keys)
