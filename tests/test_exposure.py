"""用同步合成输入验证 exposure 的整快照选择规则，不读取持仓引用或真实数据。

覆盖报告期优先、同报告期更正、时区和截止边界、请求顺序、未知状态、身份冲突及
全部输入的时间质疑守卫。非存在路径与 URL 只作为字符串引用，测试不取数或训练。
选择结果不展开证券行，不修改输入，也不把已选择的部分披露来源认证为完整组合。
"""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from fund_research.exposure import ExposureRequest, HoldingsSnapshot, select_holdings_snapshots


def _request(day="2018-09-01", cutoff="2018-09-01T23:00:00+08:00", fund="000001"):
    return {"fund_code": fund, "base_nav_date": day, "cutoff_at": cutoff}


def _snapshot(identity="q1", period="2018-03-31", available="2018-04-20T00:00:00+08:00", **extra):
    return {
        "snapshot_id": identity,
        "fund_code": "000001",
        "report_period_end": period,
        "available_at": available,
        "holdings_ref": f"nonexistent/{identity}-holdings.json",
        **extra,
    }


def test_latest_report_wins_over_old_report_late_correction_without_combining_rows():
    snapshots = [
        _snapshot("q1-correction", available="2018-08-01T00:00:00+08:00"),
        _snapshot("q2", "2018-06-30", "2018-07-20T00:00:00+08:00", holdings_ref="partial/B-C.json"),
        _snapshot("q1", holdings_ref="partial/A-B.json"),
    ]
    result = select_holdings_snapshots([_request()], snapshots)
    assert result == [
        {
            **_request(),
            "snapshot_id": "q2",
            "selection_status": "selected_snapshot",
            "holdings_ref": "partial/B-C.json",
        }
    ]


def test_revision_changes_only_at_its_available_time_and_keeps_request_order():
    queries = [
        _request("2018-05-02", "2018-05-02T00:00:00+08:00"),
        _request("2018-05-01", "2018-05-01T23:59:59+08:00"),
    ]
    versions = [
        _snapshot("a-new", available="2018-05-01T16:00:00Z"),
        _snapshot("z-old"),
    ]
    result = select_holdings_snapshots(queries, versions)
    assert [row["snapshot_id"] for row in result] == ["a-new", "z-old"]
    assert [row["base_nav_date"] for row in result] == ["2018-05-02", "2018-05-01"]
    assert [row["cutoff_at"] for row in result] == [row["cutoff_at"] for row in queries]


def test_unknown_preserves_every_request_without_making_empty_holdings():
    queries = [
        _request(fund="000051"),
        _request("2018-04-19", "2018-04-19T15:59:59Z"),
        _request("2018-04-20", "2018-04-19T16:00:00Z"),
    ]
    result = select_holdings_snapshots(queries, [_snapshot()])
    assert [row["selection_status"] for row in result] == [
        "unknown",
        "unknown",
        "selected_snapshot",
    ]
    assert all(row["snapshot_id"] is None and row["holdings_ref"] is None for row in result[:2])
    assert result[2]["snapshot_id"] == "q1"
    assert result[0]["fund_code"] == "000051"


def test_models_are_accepted_inputs_and_references_are_returned_without_reading():
    query = ExposureRequest(**_request())
    version = HoldingsSnapshot(**_snapshot(holdings_ref="https://example.invalid/duplicate-rows"))
    result = select_holdings_snapshots([query], [version])
    assert result[0]["holdings_ref"] == version.holdings_ref
    assert version.temporal_integrity.status == "unverified"


def test_inputs_remain_unchanged():
    queries, versions = [_request()], [_snapshot()]
    original = deepcopy((queries, versions))
    select_holdings_snapshots(queries, versions)
    assert (queries, versions) == original


def test_empty_inputs_keep_unknown_or_return_empty_list():
    assert select_holdings_snapshots([], []) == []
    assert select_holdings_snapshots([], [_snapshot()]) == []
    assert select_holdings_snapshots([_request()], [])[0]["selection_status"] == "unknown"


@pytest.mark.parametrize("cutoff", ["2018-09-01T23:00:00", "2018-09-02T23:00:00+08:00"])
def test_invalid_or_repeated_requests_are_rejected(cutoff):
    with pytest.raises(ValueError):
        select_holdings_snapshots([_request(), _request(cutoff=cutoff)], [])


@pytest.mark.parametrize(
    "change",
    [
        {"available_at": "2018-04-20T00:00:00"},
        {"available_at": "2018-03-30T15:59:59Z"},
        {"fund_code": "1"},
        {"snapshot_id": ""},
        {"holdings_ref": ""},
        {"holdings_ref": {"rows": []}},
        {"holdings_ref": ["file.json"]},
        {"unrecognised_source_field": "value"},
    ],
)
def test_invalid_snapshot_contracts_are_rejected(change):
    with pytest.raises(ValidationError):
        select_holdings_snapshots([_request()], [_snapshot(**change)])


def test_report_period_check_uses_shanghai_date():
    version = _snapshot(available="2018-03-30T16:00:00Z")
    assert select_holdings_snapshots([_request()], [version])[0]["snapshot_id"] == "q1"


@pytest.mark.parametrize("empty_requests", [False, True])
def test_duplicate_snapshot_ids_are_rejected_even_if_no_query_would_select_them(empty_requests):
    versions = [_snapshot(), _snapshot(available="2018-08-01T00:00:00+08:00")]
    with pytest.raises(ValueError, match="snapshot_id"):
        select_holdings_snapshots([] if empty_requests else [_request(fund="000051")], versions)


def test_equivalent_timezones_do_not_hide_version_conflicts():
    versions = [_snapshot("first"), _snapshot("second", available="2018-04-19T16:00:00Z")]
    with pytest.raises(ValueError, match="不同快照版本"):
        select_holdings_snapshots([_request()], versions)


def test_funds_are_selected_independently():
    versions = [
        _snapshot("other-q2", "2018-06-30", "2018-07-01T00:00:00Z", fund_code="000051"),
        _snapshot("q1"),
        _snapshot("future-q3", "2018-09-30", "2018-10-20T00:00:00Z"),
    ]
    result = select_holdings_snapshots([_request(), _request(fund="000051")], versions)
    assert [row["snapshot_id"] for row in result] == ["q1", "other-q2"]


@pytest.mark.parametrize("status", ["challenged", "rejected"])
@pytest.mark.parametrize("empty_requests", [False, True])
def test_problematic_sources_are_not_filtered_before_selection(status, empty_requests):
    versions = [
        _snapshot(),
        _snapshot(
            "future-other-fund",
            "2018-09-30",
            "2018-10-20T00:00:00+08:00",
            fund_code="000051",
            temporal_integrity={
                "status": status,
                "reason": "合成来源日期问题",
                "evidence_refs": ["nonexistent/source-assessment.json"],
            },
        ),
    ]
    before = deepcopy(versions)
    with pytest.raises(ValueError, match="来源时间判断阻止研究"):
        select_holdings_snapshots([] if empty_requests else [_request()], versions)
    assert versions == before
