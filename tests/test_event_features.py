# 功能概述：用合成完整净值和固定 build_features 样本验证事件遮罩，不训练或读取真实资料。
# 主要职责：检查每个独立回看窗口、基金隔离、观测日期缺口、公告可用时间等号与晚到不回填，
# 保留样本原列/标签/索引、重复公告 OR 留证及严格 JSON 元数据，并拒绝错误来源或错配样本。
# 代码库关系：调用 event_features.mask_event_features 和已有 build_features；模型拟合、
# 推理与 requests 请求在测试中设为禁止入口，所有示例仅为内存中的非真实研究数据。

from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from fund_research.event_features import MASKED_PRICE_FEATURES, mask_event_features
from fund_research.experiment import PRICE_FEATURES, build_features


@pytest.fixture
def inputs():
    dates = pd.to_datetime(
        [
            "2020-01-02",
            "2020-01-03",
            "2020-01-06",
            "2020-01-07",
            "2020-01-08",
            "2020-01-09",
            "2020-01-10",
            "2020-01-14",
            "2020-01-15",
            "2020-01-16",
            "2020-01-17",
            "2020-01-20",
            "2020-01-21",
            "2020-01-22",
            "2020-01-23",
            "2020-01-24",
        ]
    )
    history = pd.concat(
        [
            pd.DataFrame(
                {
                    "fund_code": code,
                    "nav_date": dates,
                    "unit_nav": 1
                    + np.arange(len(dates)) * 0.01
                    + np.sin(np.arange(len(dates))) * 0.002,
                }
            )
            for code in ("000001", "000002")
        ],
        ignore_index=True,
    )
    samples = build_features(history)
    archive = {
        "kind": "historical_event_announcements",
        "availability_assumption": {
            "lag_calendar_days": 0,
            "available_hour": 23,
            "cutoff_hour": 23,
            "timezone": "Asia/Shanghai",
        },
        "events": [
            {
                "fund_code": "000001",
                "event_date": "2020-01-14",
                "source_date": "2020-01-14",
                "source_url": "https://example.org/business-announcement.pdf",
                "source_role": "business_announcement",
                "retrieved_at": "2025-01-01T12:00:00+00:00",
                "response_sha256": "a" * 64,
            }
        ],
    }
    return history, samples, archive


def _masked_dates(frame, column, fund="000001"):
    return (
        frame.loc[(frame.fund_code == fund) & frame[column].isna(), "base_nav_date"]
        .dt.strftime("%Y-%m-%d")
        .tolist()
    )


def test_exact_independent_windows_and_fund_isolation(inputs):
    history, samples, archive = inputs
    result, metadata = mask_event_features(history, samples, archive)
    assert MASKED_PRICE_FEATURES == [
        "masked_return_1",
        "masked_return_3",
        "masked_return_5",
        "masked_volatility_5",
    ]
    assert _masked_dates(result, "masked_return_1") == ["2020-01-14"]
    assert _masked_dates(result, "masked_return_3") == ["2020-01-14", "2020-01-15", "2020-01-16"]
    five_dates = ["2020-01-14", "2020-01-15", "2020-01-16", "2020-01-17", "2020-01-20"]
    assert _masked_dates(result, "masked_return_5") == five_dates
    assert _masked_dates(result, "masked_volatility_5") == five_dates
    for masked in MASKED_PRICE_FEATURES:
        assert _masked_dates(result, masked, "000002") == []
    assert metadata["mask_counts"] == dict(zip(MASKED_PRICE_FEATURES, [1, 3, 5, 5], strict=True))
    for original, masked in zip(PRICE_FEATURES, MASKED_PRICE_FEATURES, strict=True):
        untouched = result[masked].notna()
        pd.testing.assert_series_equal(
            result.loc[untouched, masked], samples.loc[untouched, original], check_names=False
        )


def test_missing_event_nav_date_uses_complete_observation_intervals(inputs):
    history, samples, archive = inputs
    archive["events"][0]["event_date"] = "2020-01-13"
    archive["events"][0]["source_date"] = "2020-01-13"
    assert pd.Timestamp("2020-01-13") not in history.nav_date.values
    # 稀疏样本不改变完整历史中的回看序号，不能用 samples 的行数当作净值观测序号。
    sparse = samples.loc[
        samples.base_nav_date.isin(pd.to_datetime(["2020-01-14", "2020-01-20", "2020-01-21"]))
    ]
    result, metadata = mask_event_features(history, sparse, archive)
    assert _masked_dates(result, "masked_return_1") == ["2020-01-14"]
    assert _masked_dates(result, "masked_return_3") == ["2020-01-14"]
    assert _masked_dates(result, "masked_return_5") == ["2020-01-14", "2020-01-20"]
    assert metadata["mask_counts"]["masked_volatility_5"] == 2


def test_cutoff_equality_is_inclusive_and_configurable_hours_and_lag_apply(inputs):
    history, samples, archive = inputs
    equal, metadata = mask_event_features(history, samples, archive)
    first = metadata["affected_samples"][0]
    assert first["cutoff_at"] == first["event_references"][0]["assumed_available_at"]
    assert _masked_dates(equal, "masked_return_1") == ["2020-01-14"]
    archive["availability_assumption"]["cutoff_hour"] = 22
    later, _ = mask_event_features(history, samples, archive)
    assert _masked_dates(later, "masked_return_1") == []
    assert _masked_dates(later, "masked_return_3") == ["2020-01-15", "2020-01-16"]
    archive["availability_assumption"].update(lag_calendar_days=1, available_hour=0, cutoff_hour=0)
    lagged, _ = mask_event_features(history, samples, archive)
    assert _masked_dates(lagged, "masked_return_3") == ["2020-01-15", "2020-01-16"]


def test_late_and_future_announcements_do_not_backfill_past_samples(inputs):
    history, samples, archive = inputs
    archive["events"][0]["source_date"] = "2020-01-16"
    result, metadata = mask_event_features(history, samples, archive)
    assert _masked_dates(result, "masked_return_1") == []
    assert _masked_dates(result, "masked_return_3") == ["2020-01-16"]
    assert _masked_dates(result, "masked_return_5") == ["2020-01-16", "2020-01-17", "2020-01-20"]
    early = result.base_nav_date < pd.Timestamp("2020-01-16")
    for original, masked in zip(PRICE_FEATURES, MASKED_PRICE_FEATURES, strict=True):
        pd.testing.assert_series_equal(
            result.loc[early, masked], samples.loc[early, original], check_names=False
        )
    for event_date, source_date in (("2020-01-30", "2020-01-01"), ("2020-01-14", "2020-02-01")):
        future = deepcopy(archive["events"][0])
        future.update(event_date=event_date, source_date=source_date)
        archive["events"].append(future)
    with_future, future_metadata = mask_event_features(history, samples, archive)
    pd.testing.assert_frame_equal(with_future, result)
    assert future_metadata["affected_samples"] == metadata["affected_samples"]
    assert len(future_metadata["event_archive"]["events"]) == 3


def test_duplicate_announcements_or_masks_but_preserve_every_reference(inputs):
    history, samples, archive = inputs
    single, single_metadata = mask_event_features(history, samples, archive)
    another = deepcopy(archive["events"][0])
    another.update(
        source_url="https://example.org/second-announcement.pdf", response_sha256="b" * 64
    )
    archive["events"].extend([another, deepcopy(archive["events"][0])])
    repeated, metadata = mask_event_features(history, samples, archive)
    pd.testing.assert_frame_equal(single, repeated)
    assert metadata["mask_counts"] == single_metadata["mask_counts"]
    assert len(metadata["event_archive"]["events"]) == 3
    assert all(len(item["event_references"]) == 3 for item in metadata["affected_samples"])
    assert metadata["affected_samples"][0]["event_references"][1]["response_sha256"] == "b" * 64


def test_original_columns_labels_order_index_and_provenance_remain_unchanged(inputs, monkeypatch):
    history, samples, archive = inputs
    samples = samples.sample(frac=1, random_state=7).copy()
    samples.index = np.arange(len(samples)) // 2  # 行索引可重复，基金/日期键仍然唯一。
    samples["caller_note"] = "fixed labels"
    archive["source_notes"] = {"precision": "source table rounded; values must not adjust returns"}
    archive["events"][0].update(amount_per_unit=100.5, ratio=999.0)
    original_history, original_samples, original_archive = (
        history.copy(),
        samples.copy(),
        deepcopy(archive),
    )
    forbidden = Mock(side_effect=AssertionError("masking cannot fit, predict or request"))
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "predict_proba", forbidden)
    monkeypatch.setattr("requests.sessions.Session.request", forbidden)
    extended, metadata = mask_event_features(history, samples, archive)
    pd.testing.assert_frame_equal(extended[original_samples.columns], original_samples)
    pd.testing.assert_frame_equal(samples, original_samples)
    pd.testing.assert_frame_equal(history, original_history)
    assert archive == original_archive
    assert metadata["event_archive"] == original_archive
    assert metadata["usage_restriction"] == "archival_research_only"
    assert metadata["point_in_time_status"] == "historical_archive_assumption"
    assert "add_indicator=True" in metadata["method"]["imputation_note"]
    assert metadata["method"]["labels_modified"] is False
    assert metadata["method"]["amounts_or_ratios_used"] is False
    metadata["event_archive"]["events"][0]["response_sha256"] = "changed"
    assert archive == original_archive
    forbidden.assert_not_called()


def test_empty_archive_and_existing_nan_are_preserved_for_fold_imputation(inputs):
    history, samples, archive = inputs
    archive["events"] = []
    samples.loc[samples.index[0], "return_1"] = np.nan
    result, metadata = mask_event_features(history, samples, archive)
    for original, masked in zip(PRICE_FEATURES, MASKED_PRICE_FEATURES, strict=True):
        pd.testing.assert_series_equal(result[masked], samples[original], check_names=False)
    assert all(count == 0 for count in metadata["mask_counts"].values())
    assert metadata["affected_samples"] == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("fund_code", "999999"),
        ("source_date", "2020-02-30"),
        ("source_date", "2020-01-14T00:00:00"),
        ("event_date", "not a date"),
        ("source_url", "http://example.org/announcement.pdf"),
        ("source_role", "news"),
        ("response_sha256", "a" * 63),
        ("retrieved_at", "2020-01-01"),
        ("retrieved_at", "2100-01-01T00:00:00Z"),
    ],
)
def test_invalid_announcement_is_rejected(inputs, field, value):
    history, samples, archive = inputs
    archive["events"][0][field] = value
    with pytest.raises(ValueError):
        mask_event_features(history, samples, archive)


@pytest.mark.parametrize(
    "field,value",
    [
        ("lag_calendar_days", -1),
        ("lag_calendar_days", True),
        ("available_hour", 24),
        ("cutoff_hour", -1),
        ("timezone", "UTC"),
    ],
)
def test_invalid_availability_assumption_is_rejected(inputs, field, value):
    history, samples, archive = inputs
    archive["availability_assumption"][field] = value
    with pytest.raises(ValueError):
        mask_event_features(history, samples, archive)


@pytest.mark.parametrize(
    "change",
    [
        lambda frame: frame.drop(columns=["return_1"]),
        lambda frame: frame.assign(masked_return_1=1),
        lambda frame: pd.concat([frame, frame.iloc[[0]]]),
        lambda frame: frame.assign(fund_code="999999"),
        lambda frame: frame.assign(base_nav_date=pd.Timestamp("2020-01-11")),
        lambda frame: frame.assign(return_1=np.inf),
    ],
)
def test_invalid_or_mismatched_samples_are_rejected(inputs, change):
    history, samples, archive = inputs
    with pytest.raises(ValueError):
        mask_event_features(history, change(samples), archive)


def test_full_history_context_is_required_and_non_json_provenance_is_rejected(inputs):
    history, samples, archive = inputs
    with pytest.raises(ValueError, match="五条历史观测"):
        mask_event_features(
            history.loc[history.nav_date >= samples.base_nav_date.min()], samples, archive
        )
    archive["source_notes"] = {"not_json_finite": float("nan")}
    with pytest.raises(ValueError, match="JSON"):
        mask_event_features(history, samples, archive)
