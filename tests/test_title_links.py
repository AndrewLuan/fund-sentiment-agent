"""用合成 XLSX 验证声明持仓子集的标题连接，不读取真实来源或训练模型。

检查基金/快照范围、原行重复和顺序、零记录日与未知输入的区别，以及三类时间截止。
另检查实体映射质疑在选快照之前阻断整个输入，不能借未选中快照绕过。
文件与范围引用只作为字符串，哈希用于本地追溯；测试不把选择结果当作实体认证。
"""

from copy import deepcopy
from hashlib import sha1, sha256
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

from fund_research import titles
from fund_research.title_links import TitleSubset, link_cmin_titles

AVAILABILITY = {"lag_calendar_days": 1, "available_hour": 12, "timezone": "Asia/Shanghai"}


def _source(tmp_path, name, rows):
    workbook = Workbook()
    for row in rows:
        workbook.active.append(row)
    path = tmp_path / f"{name}.xlsx"
    workbook.save(path)
    raw = path.read_bytes()
    return {
        "xlsx_path": str(path),
        "repository_path": f"dataset/{name}.xlsx",
        "commit_sha": "a" * 40,
        "git_blob_sha": sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
        "sha256": sha256(raw).hexdigest(),
        "bytes": len(raw),
        "retrieved_at": "2024-01-02T12:00:00+00:00",
        "url": f"https://example.com/repo/{name}.xlsx",
    }


@pytest.fixture
def archive(tmp_path):
    return titles.read_cmin_titles(
        [
            _source(
                tmp_path,
                "Z-first",
                [
                    ["2018-04-22", "相同标题", "--"],
                    ["2018-04-22", "相同标题", "--"],
                    ["2018-07-22", "旧 A 标题", "合成来源"],
                ],
            ),
            _source(
                tmp_path,
                "A-second",
                [
                    ["2018-04-22", "相同标题", "合成来源"],
                    ["2018-04-22", "异股标题", "合成来源"],
                    ["2018-07-22", "新 B 标题", "合成来源"],
                ],
            ),
        ]
    )


def _request(day="2018-04-23", fund="000001", cutoff=None):
    return {
        "fund_code": fund,
        "base_nav_date": day,
        "cutoff_at": cutoff or f"{day}T23:00:00+08:00",
    }


def _snapshot(identity="q1", **overrides):
    return {
        "snapshot_id": identity,
        "fund_code": "000001",
        "report_period_end": "2018-03-31",
        "available_at": "2018-04-20T00:00:00+08:00",
        "holdings_ref": f"nonexistent/{identity}-holdings.json",
        **overrides,
    }


def _subset(identity="q1", paths=("dataset/Z-first.xlsx",), **overrides):
    return {
        "snapshot_id": identity,
        "scope_status": "declared_subset",
        "scope_ref": f"nonexistent/{identity}-subset-and-entity-assumptions.json",
        "mapping_available_at": "2018-04-20T00:00:00+08:00",
        "links": [
            {"security_ref": f"explicit-security-{i}", "repository_path": path}
            for i, path in enumerate(paths)
        ],
        **overrides,
    }


def _link(archive, *, requests=None, snapshots=None, subsets=None, availability=None):
    return link_cmin_titles(
        archive,
        [_request()] if requests is None else requests,
        [_snapshot()] if snapshots is None else snapshots,
        [_subset()] if subsets is None else subsets,
        title_availability=AVAILABILITY if availability is None else availability,
    )


def test_preserves_source_order_and_duplicate_rows_without_relation_multiplication(archive):
    subset = _subset(
        paths=("dataset/A-second.xlsx", "dataset/Z-first.xlsx", "dataset/Z-first.xlsx")
    )
    subset["links"].append(deepcopy(subset["links"][0]))
    result = _link(archive, subsets=[subset])
    row = result["rows"].iloc[0]
    assert row["daily_text"] == "相同标题\n相同标题\n相同标题\n异股标题"
    assert row["title_count"] == 4
    assert [(r["repository_path"], r["excel_row"]) for r in row["source_row_refs"]] == [
        ("dataset/Z-first.xlsx", 1),
        ("dataset/Z-first.xlsx", 2),
        ("dataset/A-second.xlsx", 1),
        ("dataset/A-second.xlsx", 2),
    ]
    assert row["scope_ref"] == subset["scope_ref"]
    assert row["holdings_ref"] == _snapshot()["holdings_ref"]
    assert result["provenance"]["usage_restriction"] == "archival_research_only"


def test_fund_specific_subsets_keep_request_order(archive):
    result = _link(
        archive,
        requests=[_request(fund="000051"), _request()],
        snapshots=[_snapshot(), _snapshot("other", fund_code="000051")],
        subsets=[_subset(), _subset("other", paths=("dataset/A-second.xlsx",))],
    )["rows"]
    assert result["fund_code"].tolist() == ["000051", "000001"]
    assert result["daily_text"].tolist() == ["相同标题\n异股标题", "相同标题\n相同标题"]
    assert result["snapshot_id"].tolist() == ["other", "q1"]


def test_selected_new_snapshot_uses_only_its_subset_and_never_falls_back(archive):
    snapshots = [
        _snapshot(),
        _snapshot("q2", report_period_end="2018-06-30", available_at="2018-07-20T00:00:00+08:00"),
    ]
    requests = [_request("2018-07-23"), _request()]
    subsets = [_subset(), _subset("q2", paths=("dataset/A-second.xlsx",))]
    rows = _link(archive, requests=requests, snapshots=snapshots, subsets=subsets)["rows"]
    assert rows["snapshot_id"].tolist() == ["q2", "q1"]
    assert rows["daily_text"].tolist() == ["新 B 标题", "相同标题\n相同标题"]
    with pytest.raises(ValueError, match="不能填空或回退"):
        _link(archive, requests=requests, snapshots=snapshots, subsets=[_subset()])


def test_zero_rows_means_only_no_archived_records_in_declared_subset(archive):
    row = _link(archive, requests=[_request("2018-04-24")])["rows"].iloc[0]
    assert row["daily_text"] == ""
    assert row["title_count"] == 0
    assert row["source_row_refs"] == []
    assert bool(row["source_row_present"]) is True
    # 范围以 scope_ref 及 links 为准，不要求未声明的其余证券有任何文件。
    assert row["source_date"] == pd.Timestamp("2018-04-23")


@pytest.mark.parametrize(
    "subsets",
    [
        [],
        [_subset(paths=("dataset/missing.xlsx",))],
        [_subset(scope_status="unknown")],
        [_subset(scope_status="failed")],
        [_subset(links=[])],
        [_subset(), _subset()],
        [_subset("unknown-snapshot")],
    ],
)
def test_missing_failed_or_conflicting_scope_is_not_empty_text(archive, subsets):
    with pytest.raises(ValueError):
        _link(archive, subsets=subsets)


@pytest.mark.parametrize("boundary", ["snapshot", "mapping", "title"])
def test_each_availability_gate_rejects_late_input(archive, boundary):
    snapshots, subsets = [_snapshot()], [_subset()]
    cutoff = "2018-04-23T11:59:59+08:00" if boundary == "title" else "2018-04-23T23:00:00+08:00"
    if boundary == "snapshot":
        snapshots[0]["available_at"] = "2018-04-23T23:00:01+08:00"
    if boundary == "mapping":
        subsets[0]["mapping_available_at"] = "2018-04-23T23:00:01+08:00"
    with pytest.raises(ValueError, match="缺少可用快照|映射晚于|标题假定可用时间晚于"):
        _link(archive, requests=[_request(cutoff=cutoff)], snapshots=snapshots, subsets=subsets)


def test_equal_times_in_different_timezones_are_allowed(archive):
    result = _link(
        archive,
        requests=[_request(cutoff="2018-04-23T04:00:00Z")],
        snapshots=[_snapshot(available_at="2018-04-23T12:00:00+08:00")],
        subsets=[TitleSubset(**_subset(mapping_available_at="2018-04-23T04:00:00+00:00"))],
    )
    assert result["rows"].iloc[0]["title_assumed_available_at"] == pd.Timestamp("2018-04-23T04:00Z")


@pytest.mark.parametrize("boundary", ["snapshot", "mapping", "cutoff"])
def test_naive_datetimes_are_not_assumed_to_be_shanghai(archive, boundary):
    requests, snapshots, subsets = [_request()], [_snapshot()], [_subset()]
    if boundary == "snapshot":
        snapshots[0]["available_at"] = "2018-04-20T00:00:00"
    elif boundary == "mapping":
        subsets[0]["mapping_available_at"] = "2018-04-20T00:00:00"
    else:
        requests[0]["cutoff_at"] = "2018-04-23T23:00:00"
    with pytest.raises(ValueError):
        _link(archive, requests=requests, snapshots=snapshots, subsets=subsets)


@pytest.mark.parametrize(
    "change",
    [
        {"lag_calendar_days": 0},
        {"lag_calendar_days": True},
        {"available_hour": 24},
        {"available_hour": 12.5},
        {"timezone": "UTC"},
    ],
)
def test_title_time_assumption_reuses_archive_contract(archive, change):
    with pytest.raises(ValueError):
        _link(archive, availability={**AVAILABILITY, **change})


@pytest.mark.parametrize("day", ["2018-01-01", "2022-01-02", "2099-01-01"])
def test_source_date_outside_archive_calendar_is_not_filled(archive, day):
    with pytest.raises(ValueError, match="标题 source_date 超出归档声明日历"):
        _link(
            archive,
            requests=[_request(day)],
            snapshots=[
                _snapshot(report_period_end="2017-12-31", available_at="2018-01-01T00:00:00Z")
            ],
            subsets=[_subset(mapping_available_at="2018-01-01T00:00:00Z")],
        )


def test_source_day_after_cutoff_is_rejected(archive):
    with pytest.raises(ValueError, match="标题假定可用时间晚于"):
        _link(archive, requests=[_request(cutoff="2018-04-21T23:00:00+08:00")])


@pytest.mark.parametrize("location", ["title_archive", "snapshot", "subset"])
def test_challenged_inputs_stop_before_text_aggregation(archive, location, monkeypatch):
    problem = {
        "status": "challenged",
        "reason": "合成时间冲突",
        "evidence_refs": ["missing/audit.json"],
    }
    snapshots, subsets = [_snapshot()], [_subset()]
    if location == "title_archive":
        archive["audit"]["temporal_integrity"] = problem
    elif location == "snapshot":
        snapshots[0]["temporal_integrity"] = problem
    else:
        subsets[0]["temporal_integrity"] = problem

    def unexpected_aggregation(*args, **kwargs):
        pytest.fail("challenged 来源不应进入文本聚合")

    monkeypatch.setattr(pd.core.strings.accessor.StringMethods, "cat", unexpected_aggregation)
    with pytest.raises(ValueError, match="来源时间判断阻止研究"):
        _link(archive, snapshots=snapshots, subsets=subsets)


def test_altered_archive_is_rejected_without_repair(archive):
    archive["rows"].loc[0, "title"] = "被改动"
    with pytest.raises(ValueError, match="摘要不一致"):
        _link(archive)


def test_inputs_unchanged_and_output_records_actual_code_and_source_hashes(archive):
    from fund_research import title_links

    requests, snapshots, subsets = [_request()], [_snapshot()], [_subset()]
    inputs = deepcopy((requests, snapshots, subsets, AVAILABILITY))
    original_rows, original_audit = archive["rows"].copy(deep=True), deepcopy(archive["audit"])
    result = _link(archive, requests=requests, snapshots=snapshots, subsets=subsets)
    manifest = result["provenance"]["manifest"]
    assert (
        manifest["code_sha256"]["title_links.py"]
        == sha256(Path(title_links.__file__).read_bytes()).hexdigest()
    )
    assert manifest["title_archive_audit"]["rows_sha256"] == archive["audit"]["rows_sha256"]
    assert manifest["subsets"][0]["temporal_integrity"]["status"] == "unverified"
    assert result["provenance"]["retrieved_at"] == "2024-01-02T12:00:00+00:00"
    result["provenance"]["manifest"]["title_archive_audit"]["files"][0]["source"]["url"] = "changed"
    result["provenance"]["manifest"]["subsets"][0]["links"].clear()
    assert (requests, snapshots, subsets, AVAILABILITY) == inputs
    pd.testing.assert_frame_equal(archive["rows"], original_rows)
    assert archive["audit"] == original_audit


@pytest.mark.parametrize("state", ["challenged", "rejected"])
@pytest.mark.parametrize("selected", [True, False])
def test_entity_mapping_issue_rejects_even_unselected_scope(archive, state, selected):
    scopes = [_subset()]
    snapshots = [_snapshot()]
    if not selected:
        scopes.append(_subset("later"))
        snapshots.append(_snapshot("later", available_at="2018-08-01T00:00:00+08:00"))
    scopes[-1].update(entity_mapping_status=state, entity_mapping_reason="文件名称与正文实体不符")
    with pytest.raises(ValueError, match="实体映射.*阻止连接"):
        _link(archive, subsets=scopes, snapshots=snapshots)


def test_unverified_mapping_remains_explicit_in_provenance(archive):
    output = _link(archive)
    scope = output["provenance"]["manifest"]["subsets"][0]
    assert scope["entity_mapping_status"] == "unverified"
    assert output["provenance"]["point_in_time_status"] == "historical_assumptions_unverified"
