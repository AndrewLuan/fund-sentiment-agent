"""EMM薄适配的同步离线测试，不读取真实股吧或基金数据。

workbooks用已有openpyxl生成两份临时表，read验证源身份和完整结构；测试覆盖
重复/空白保留、字面NA、原行号、按下一自然日聚合，以及缺来源和错误日期拒绝。
无网络、模型或异步等待；文件修改后同步重建测试清单，隔离结构错误与哈希错误。
"""

from hashlib import sha1, sha256

import pandas as pd
import pytest

from fund_research.emm_archive import COLUMNS, daily_text, read_workbooks


def spec(path, stock, rows=3):
    raw = path.read_bytes()
    return dict(
        path=f"POSTS/{stock}.xls",
        sha256=sha256(raw).hexdigest(),
        git_blob_sha1=sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(),
        bytes=len(raw),
        rows=rows,
    )


@pytest.fixture
def workbooks(tmp_path):
    files, paths = [], {}
    for stock in ("000001", "000002"):
        frame = pd.DataFrame(
            [
                ["作者", "NA", "重复", "2020-01-03 12:01:00", "99", "0", "01-03"],
                ["作者", "NA", "重复", "2020-01-03 12:01:00", "99", "0", "01-03"],
                ["作者", "", "", "2020-01-04 23:59:59", "99", "0", "01-04"],
            ],
            columns=COLUMNS,
        )
        path = tmp_path / f"{stock}.xlsx"
        frame.to_excel(path, index=False)
        files.append(spec(path, stock))
        paths[files[-1]["path"]] = path
    return files, paths


def read(workbooks):
    return read_workbooks(*workbooks, temporal_integrity="unverified")


def test_complete_read_preserves_duplicates_blank_and_literal_na(workbooks):
    events, audit = read(workbooks)
    assert len(events) == audit["rows"] == 6
    assert audit["complete_stream"] is True
    assert events.text.tolist() == ["NA\n重复", "NA\n重复", "\n"] * 2
    assert events.excel_row.tolist() == [2, 3, 4] * 2
    assert events.record_id.nunique() == 6
    assert [f["both_blank"] for f in audit["files"]] == [1, 1]
    daily, selected = daily_text(
        events, base_dates=("2020-01-04", "2020-01-05"), stocks=("000001", "000002")
    )
    assert len(selected) == 6
    assert daily.daily_text.tolist() == ["\n".join(["NA\n重复"] * 4), "\n\n\n"]
    assert daily.source_rows.tolist() == [4, 2]
    assert daily.assumed_available_at.tolist() == [
        "2020-01-04T12:00:00+08:00",
        "2020-01-05T12:00:00+08:00",
    ]


@pytest.mark.parametrize("status", ["challenged", "rejected", "verified", ""])
def test_only_explicit_archive_assumption(workbooks, status):
    with pytest.raises(ValueError, match="unverified"):
        read_workbooks(*workbooks, temporal_integrity=status)


@pytest.mark.parametrize(
    "field,value", [("sha256", "0" * 64), ("bytes", 1), ("git_blob_sha1", "0" * 40), ("rows", 99)]
)
def test_wrong_manifest_fails(workbooks, field, value):
    workbooks[0][0][field] = value
    with pytest.raises(ValueError):
        read(workbooks)


@pytest.mark.parametrize("mutation", ["month_day", "time", "title_type", "columns", "sheet"])
def test_invalid_workbook_never_returns_partial(workbooks, mutation):
    files, paths = workbooks
    path = paths[files[1]["path"]]
    frame = pd.read_excel(path, dtype=object, keep_default_na=False)
    sheet = "Sheet1"
    if mutation == "month_day":
        frame.loc[0, "日期"] = "01-02"
    elif mutation == "time":
        frame.loc[0, "时间"] = "2020-1-3 12:01:00"
    elif mutation == "title_type":
        frame.loc[0, "标题"] = 123
    elif mutation == "columns":
        frame = frame.drop(columns=["评论数量"])
    else:
        sheet = "unexpected"
    frame.to_excel(path, index=False, sheet_name=sheet)
    files[1] = spec(path, "000002")
    with pytest.raises(ValueError):
        read(workbooks)


@pytest.mark.parametrize("mutation", ["missing_file", "duplicate_file", "duplicate_stock"])
def test_incomplete_manifest_rejected(workbooks, mutation):
    files, paths = workbooks
    if mutation == "missing_file":
        paths.pop(files[-1]["path"])
    elif mutation == "duplicate_file":
        files.append(files[0])
    else:
        old = files[-1]["path"]
        files[-1]["path"] = "other/000001.xls"
        paths[files[-1]["path"]] = paths.pop(old)
    with pytest.raises(ValueError, match="清单"):
        read(workbooks)


@pytest.mark.parametrize(
    "mutation", ["stock_day", "missing_day", "duplicate_id", "wrong_base", "different_stocks"]
)
def test_daily_join_does_not_fill_or_duplicate(workbooks, mutation):
    events, _ = read(workbooks)
    dates, stocks = ("2020-01-04", "2020-01-05"), ("000001", "000002")
    if mutation == "stock_day":
        events = events.iloc[:-1]
    elif mutation == "missing_day":
        dates += ("2020-01-06",)
    elif mutation == "duplicate_id":
        events = pd.concat([events, events.iloc[:1]])
    elif mutation == "wrong_base":
        events.loc[0, "base_nav_date"] = "2020-01-05"
    else:
        stocks = ("000001",)
    with pytest.raises(ValueError):
        daily_text(events, base_dates=dates, stocks=stocks)
