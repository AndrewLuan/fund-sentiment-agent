# 功能概述：用内存合成 HTML 与净值验证事件解析和审计，不下载网页或读取真实行情。
# 主要职责：页面工厂覆盖表头定位、每份/每十份分红、拆分比例、重复与窗外行；测试拒绝
# 清单损坏、身份错误、失败下载、错误空占位和含糊单位，保留实际来源时间而不伪造可见性。
# 审计测试检查精确事件日期关联、原始收益、五个观测行影响窗口、未匹配事件和日历提示。
# 生命周期测试覆盖登记/除息/支付边界、跨越查询窗口、重复、日期倒置和旧消费者拒绝。
# 代码库关系：仅调用 nav_audit 两个纯入口，并确认 pandas 输入与来源对象不被修改；
# 所有 source_manifest 的字节数与哈希由合成页面即时计算，无网络、模型训练或文件写入。

import hashlib
import json
from copy import deepcopy

import pandas as pd
import pytest

from fund_research.nav_audit import audit_nav_events, parse_event_page


def _table(headers, rows, *, marker=None, colspan=None):
    head = "<tr>" + "".join(f"<th>{value}</th>" for value in headers) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    if marker is not None:
        body += f'<tr><td colspan="{colspan or len(headers)}">{marker}</td></tr>'
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def _page(dividends=(), splits=(), *, dividend_header="每10份分红", title_code="000001"):
    dividend = _table(
        ["年份", "权益登记日", "除息日", dividend_header, "分红发放日"],
        dividends,
        marker=None if dividends else "暂无分红信息!",
    )
    split = _table(
        ["年份", "拆分折算日", "拆分类型", "拆分折算比例"],
        splits,
        marker=None if splits else "暂无拆分信息!",
        colspan=5,
    )
    return (
        f'<html><head><meta charset="utf-8"><title>合成基金({title_code})基金分红送配</title></head>'
        f"<body><table><tr><th>无关表</th></tr><tr><td>忽略</td></tr></table>{split}{dividend}</body></html>"
    ).encode()


def _manifest(raw):
    return {
        "fund_code": "000001",
        "url": "https://fundf10.eastmoney.com/fhsp_000001.html",
        "status": "downloaded_unparsed",
        "http_status": 200,
        "retrieved_at": "2026-01-02T00:00:00+00:00",
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _parse(raw, **kwargs):
    options = {
        "fund_code": "000001",
        "source_manifest": _manifest(raw),
        "start_date": "2015-01-01",
        "end_date": "2025-12-31",
    }
    options.update(kwargs)
    return parse_event_page(raw, **options)


def _dividend(day, amount="每10份派现金0.1000元"):
    return [f"{day[:4]}年", day, day, amount, day]


def test_parser_keeps_explicit_units_raw_duplicates_and_window_counts():
    dividend = _dividend("2020-01-03")
    raw = _page(
        [_dividend("2014-12-30"), dividend, dividend, _dividend("2026-01-02")],
        [["2020年", "2020-01-03", "份额折算", "1:1.4982"]],
    )
    source = _manifest(raw)
    result = _parse(raw, source_manifest=source)
    dividends = [row for row in result["events"] if row["event_type"] == "dividend"]
    assert len(dividends) == 2
    assert dividends[0]["raw_cells"] == dividends[1]["raw_cells"] == dividend
    assert dividends[0]["source_row_number"] != dividends[1]["source_row_number"]
    assert dividends[0]["distribution_raw"] == "每10份派现金0.1000元"
    assert dividends[0]["distribution_base"] == 10
    assert dividends[0]["amount_per_base"] == 0.1
    assert dividends[0]["amount_per_unit"] == 0.01
    split = next(row for row in result["events"] if row["event_type"] == "share_conversion")
    assert (split["ratio_raw"], split["ratio_left"], split["ratio_right"], split["factor"]) == (
        "1:1.4982",
        1.0,
        1.4982,
        1.4982,
    )
    info = result["tables"]["dividend"]
    assert (
        info["total_rows"],
        info["included_rows"],
        info["excluded_before"],
        info["excluded_after"],
    ) == (4, 2, 1, 1)
    assert info["source_status"] == "events_present"
    assert result["point_in_time_status"] == "historical_publication_unverified"
    assert all("observed_at" not in row for row in result["events"])
    assert all("2015-01-01" <= row["event_date"] <= "2025-12-31" for row in result["events"])
    source["sha256"] = "changed"
    assert result["source_manifest"]["sha256"] == hashlib.sha256(raw).hexdigest()
    json.dumps(result, allow_nan=False)


def test_per_unit_dividend_and_ratio_both_sides_are_explicit():
    result = _parse(
        _page(
            [_dividend("2020-01-03", "每份派现金0.1000元")],
            [["2020年", "2020-01-03", "份额折算", "2:3"]],
            dividend_header="每份分红",
        )
    )
    cash = next(row for row in result["events"] if row["event_type"] == "dividend")
    assert cash["distribution_base"] == 1
    assert cash["amount_per_unit"] == 0.1
    split = next(row for row in result["events"] if row["event_type"] == "share_conversion")
    assert split["ratio_left"] == 2 and split["ratio_right"] == 3 and split["factor"] == 1.5


def test_explicit_empty_marker_precedes_pandas_colspan_handling(monkeypatch):
    def must_not_parse(*args, **kwargs):
        pytest.fail("明确空占位无需交给 pandas 推断第5列")

    monkeypatch.setattr(pd, "read_html", must_not_parse)
    result = _parse(_page())
    assert result["events"] == []
    assert all(table["source_status"] == "confirmed_empty" for table in result["tables"].values())


def test_outside_window_events_are_not_confirmed_empty():
    result = _parse(_page(splits=[["2007年", "2007-01-03", "份额折算", "1:2"]]))
    info = result["tables"]["share_conversion"]
    assert result["events"] == []
    assert info["source_status"] == "events_present"
    assert info["total_rows"] == info["excluded_before"] == 1
    assert info["included_rows"] == 0 and info["empty_marker"] is None


@pytest.mark.parametrize(
    ("day", "milestones", "included"),
    [
        ("2020-01-02", [], False),
        ("2020-01-03", ["record_date"], True),
        ("2020-01-05", ["ex_date"], True),
        ("2020-01-07", [], True),
        ("2020-01-10", ["payment_date"], True),
        ("2020-01-11", [], False),
    ],
)
def test_lifecycle_overlap_includes_between_milestones_and_preserves_duplicates(
    day, milestones, included
):
    dividend = ["2020年", "2020-01-03", "2020-01-05", "每10份派现金1.00元", "2020-01-10"]
    raw = _page([dividend, dividend])
    result = _parse(raw, start_date=day, end_date=day, window_basis="lifecycle_overlap")
    legacy = _parse(raw, start_date=day, end_date=day)
    assert len(result["events"]) == (2 if included else 0)
    assert len(legacy["events"]) == (2 if day == "2020-01-05" else 0)
    assert "window_basis" not in legacy
    assert result["format"] == "fund-research-event-lifecycles"
    assert result["automatic_settlement"] is False
    for index, row in enumerate(result["events"]):
        assert row["milestones_in_window"] == milestones
        assert row["lifecycle_start"] == "2020-01-03"
        assert row["lifecycle_end"] == "2020-01-10"
        assert row["source_row_number"] == index + 2
        assert row["raw_cells"] == dividend
    info = result["tables"]["dividend"]
    assert info["excluded_before"] == (2 if day == "2020-01-11" else 0)
    assert info["excluded_after"] == (2 if day == "2020-01-02" else 0)
    assert info["source_status"] == "events_present"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("record", "ex", "payment"),
    [
        ("2020-01-06", "2020-01-05", "2020-01-10"),
        ("2020-01-03", "2020-01-05", "2020-01-04"),
        ("--", "2020-01-05", "2020-01-10"),
    ],
)
def test_lifecycle_rejects_unknown_or_inverted_dates_even_outside_window(record, ex, payment):
    raw = _page([["2020年", record, ex, "每10份派现金1.00元", payment]])
    with pytest.raises(ValueError):
        _parse(raw, start_date="2021-01-01", window_basis="lifecycle_overlap")
    # 原模式只核验窗内分红字段，保持旧研究协议。
    assert _parse(raw, start_date="2021-01-01")["events"] == []


def test_lifecycle_split_empty_unknown_mode_and_old_audit_boundary():
    empty = _parse(_page(), window_basis="lifecycle_overlap")
    assert all(info["source_status"] == "confirmed_empty" for info in empty["tables"].values())
    raw = _page(splits=[["2020年", "2020-01-03", "份额折算", "1:2"]])
    result = _parse(
        raw, start_date="2020-01-03", end_date="2020-01-03", window_basis="lifecycle_overlap"
    )
    event = result["events"][0]
    assert event["lifecycle_start"] == event["lifecycle_end"] == "2020-01-03"
    assert event["milestones_in_window"] == ["event_date"]
    with pytest.raises(ValueError, match="window_basis"):
        _parse(raw, window_basis="anything")
    history = pd.DataFrame({"fund_code": ["000001"], "nav_date": ["2020-01-03"], "unit_nav": [1.0]})
    with pytest.raises(ValueError, match="非本模块解析结果"):
        audit_nav_events(history, [result])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", "0" * 64),
        ("bytes", 1),
        ("bytes", True),
        ("http_status", 404),
        ("http_status", "200"),
        ("status", "failed"),
        ("fund_code", "000002"),
        ("url", "https://fundf10.eastmoney.com/fhsp_000002.html"),
        ("url", "http://fundf10.eastmoney.com/fhsp_000001.html"),
        ("retrieved_at", "2026-01-01T00:00:00"),
        ("retrieved_at", "2099-01-01T00:00:00+00:00"),
    ],
)
def test_manifest_mismatch_rejects_even_structurally_valid_page(field, value):
    raw = _page()
    source = _manifest(raw)
    source[field] = value
    with pytest.raises(ValueError):
        _parse(raw, source_manifest=source)


@pytest.mark.parametrize(
    "mutation",
    [
        "title",
        "unicode_code",
        "missing",
        "bad_header",
        "empty_without_marker",
        "mixed_marker",
        "wrong_marker",
        "duplicate_table",
    ],
)
def test_ambiguous_page_structure_or_identity_rejects(mutation):
    raw = _page()
    options = {}
    if mutation == "title":
        raw = _page(title_code="000002")
    elif mutation == "unicode_code":
        options["fund_code"] = "０００００１"
    elif mutation == "missing":
        raw = raw.decode()
        start = raw.index("<table><thead>")
        end = raw.index("</table>", start) + len("</table>")
        raw = (raw[:start] + raw[end:]).encode()
    elif mutation == "bad_header":
        raw = raw.replace("拆分折算比例".encode(), "未知比例".encode())
    elif mutation == "empty_without_marker":
        raw = raw.replace("暂无拆分信息!".encode(), b"")
    elif mutation == "mixed_marker":
        extra = "<tr><td>2020年</td><td>2020-01-03</td><td>份额折算</td><td>1:2</td></tr>"
        raw = raw.decode().replace("</tbody>", extra + "</tbody>", 1).encode()
    elif mutation == "wrong_marker":
        raw = raw.replace("暂无拆分信息!".encode(), "暂无分红信息!".encode())
    else:
        extra = _table(
            ["年份", "拆分折算日", "拆分类型", "拆分折算比例"], [], marker="暂无拆分信息!"
        )
        raw = raw.decode().replace("</body>", extra + "</body>").encode()
    with pytest.raises(ValueError):
        _parse(raw, **options)


@pytest.mark.parametrize(
    "amount", ["每份派现金0.1000元", "0.1000元", "每10份派现金-0.1000元", "每10份派现金0.1000%"]
)
def test_dividend_base_or_unit_ambiguity_rejects(amount):
    with pytest.raises(ValueError):
        _parse(_page([_dividend("2020-01-03", amount)]))


@pytest.mark.parametrize("ratio", ["149.82%", "1:0", "0:1", "1:-1", "1:2:3"])
def test_invalid_split_ratio_rejects(ratio):
    with pytest.raises(ValueError):
        _parse(_page(splits=[["2020年", "2020-01-03", "份额折算", ratio]]))


def test_audit_uses_exact_dates_and_five_observed_rows_without_changing_nav():
    raw = _page([_dividend("2020-01-05")], [["2020年", "2020-01-03", "份额折算", "1:2"]])
    source = _parse(raw)
    days = [
        "2020-01-02",
        "2020-01-03",
        "2020-01-06",
        "2020-01-07",
        "2020-01-08",
        "2020-01-09",
        "2020-01-10",
        "2020-01-11",
    ]
    history = pd.DataFrame(
        {"fund_code": "000001", "nav_date": days, "unit_nav": [2, 1, 1, 1, 1, 1, 0.6, 0.6]}
    )
    original, source_copy = history.copy(deep=True), deepcopy(source)
    result = audit_nav_events(history, [source])
    pd.testing.assert_frame_equal(history, original)
    assert source == source_copy
    assert result["nav_modified"] is result["total_return_computed"] is False
    assert len(result["unexplained_jumps"]) == 1
    assert result["unexplained_jumps"][0]["target_nav_date"] == "2020-01-10"
    split = next(
        row for row in result["event_matches"] if row["event"]["event_type"] == "share_conversion"
    )
    assert split["has_nav_on_event_date"] is True and split["raw_return"] == -0.5
    assert (
        split["previous_nav_date"] == "2020-01-02" and split["following_nav_date"] == "2020-01-06"
    )
    assert split["affected_feature_base_dates"] == days[1:6]
    unmatched = next(
        row for row in result["event_matches"] if row["event"]["event_type"] == "dividend"
    )
    assert unmatched["has_nav_on_event_date"] is False
    assert unmatched["raw_return"] is None and unmatched["affected_feature_base_dates"] == []
    assert unmatched["event_date_status"] == "not_matched_needs_calendar_verification"
    assert (
        unmatched["previous_nav_date"] == "2020-01-03"
        and unmatched["following_nav_date"] == "2020-01-06"
    )
    assert result["weekend_nav_dates"] == [{"fund_code": "000001", "nav_date": "2020-01-11"}]
    assert result["calendar_status"] == "needs_calendar_verification"
    assert (
        next(row for row in result["nav_intervals"] if row["target_nav_date"] == "2020-01-06")[
            "calendar_days"
        ]
        == 3
    )
    assert (
        result["feature_impact"]["scope"] == "PRICE_FEATURES_only_not_longer_technical_indicators"
    )
    assert result["feature_impact"]["automatic_exclusion"] is False
    json.dumps(result, allow_nan=False)


def test_audit_retains_duplicate_events_and_accepts_confirmed_empty_sources():
    history = pd.DataFrame(
        {"fund_code": "000001", "nav_date": ["2020-01-02", "2020-01-03"], "unit_nav": [1, 0.5]}
    )
    dividend = _dividend("2020-01-03")
    duplicated = audit_nav_events(history, [_parse(_page([dividend, dividend]))])
    assert len(duplicated["event_matches"]) == 2
    assert duplicated["nav_intervals"][0]["matched_event_indices"] == [0, 1]
    assert duplicated["unexplained_jumps"] == []
    empty = audit_nav_events(history, [_parse(_page())])
    assert empty["event_matches"] == [] and len(empty["unexplained_jumps"]) == 1


@pytest.mark.parametrize("threshold", [0, -1, float("nan"), float("inf"), True, "0.2"])
def test_audit_rejects_invalid_threshold_or_uncovered_dates(threshold):
    history = pd.DataFrame(
        {"fund_code": "000001", "nav_date": ["2020-01-02", "2020-01-03"], "unit_nav": [1, 1]}
    )
    source = _parse(_page())
    with pytest.raises(ValueError):
        audit_nav_events(history, [source], jump_threshold=threshold)
    source["window"]["end_date"] = "2019-12-31"
    with pytest.raises(ValueError, match="覆盖输入净值区间"):
        audit_nav_events(history, [source])
