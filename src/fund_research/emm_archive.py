"""将固定 EMM 股吧工作簿交给现有日频文本研究，不解释情绪或计算收益。

Workbook 用 Pydantic 校验原文件身份；read_workbooks 复用 pandas/calamine 完整读取
每个工作簿，核对哈希、字节数、页签、列、行数和两个时间字段，返回带原行号的事件
及完整审计。标题与正文用换行连接，保留空白、HTML字面内容和重复，不读取作者身份
作为特征，不把累计阅读/评论数当作历史量。任何文件失败都不返回部分结果。
daily_text 只接收显式基准日期与股票集合，要求每日全部股票有源行；按股票代码、
Excel行号拼接全文，输出供 text_baseline 使用的 daily_text/source_row_present。
时间采用明确的北京时间档案假设，源日期的下一自然日12点才假定可用；不向交易日
前填，不认证历史版本。模块无网络、写盘、训练或正式预测；调用者冻结输入和保存
实际获取时间、方法与失败。这里只补现有单一JSON归档读取器缺少的多工作簿适配。
"""

from __future__ import annotations

from hashlib import sha1, sha256
from importlib.metadata import version
from pathlib import Path, PurePosixPath

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

COLUMNS = ["作者", "标题", "帖子内容", "时间", "阅读数量", "评论数量", "日期"]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class Workbook(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    git_blob_sha1: str = Field(pattern=r"^[a-f0-9]{40}$")
    bytes: int = Field(gt=0)
    rows: int = Field(gt=0)


def read_workbooks(
    files: list[dict], local_paths: dict[str, Path], *, temporal_integrity: str
) -> tuple[pd.DataFrame, dict]:
    """全量验证后返回事件与审计；只接受未核验档案研究，存疑来源直接拒绝。"""
    if temporal_integrity != "unverified":
        raise ValueError("只允许显式 unverified 档案研究")
    specs = [Workbook.model_validate(item) for item in files]
    names = [s.path for s in specs]
    stocks = [PurePosixPath(s.path).stem for s in specs]
    if (
        not specs
        or len(set(names)) != len(names)
        or len(set(stocks)) != len(stocks)
        or any(len(s) != 6 or not s.isascii() or not s.isdigit() for s in stocks)
        or set(names) != set(local_paths)
    ):
        raise ValueError("工作簿清单或股票身份不完整/重复")
    frames, audits = [], []
    for spec, stock in zip(specs, stocks, strict=True):
        path = local_paths[spec.path]
        raw = path.read_bytes()
        if len(raw) != spec.bytes or sha256(raw).hexdigest() != spec.sha256:
            raise ValueError(f"工作簿字节身份不符: {spec.path}")
        # Git blob SHA1仅用于验证上游固定快照的文件身份，不用于安全认证。
        blob = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if blob != spec.git_blob_sha1:
            raise ValueError(f"Git blob身份不符: {spec.path}")
        with pd.ExcelFile(path, engine="calamine") as book:
            if book.sheet_names != ["Sheet1"]:
                raise ValueError(f"工作簿页签不符: {spec.path}")
            frame = pd.read_excel(book, dtype=object, keep_default_na=False)
        if list(frame.columns) != COLUMNS or len(frame) != spec.rows:
            raise ValueError(f"工作簿结构或行数不符: {spec.path}")
        for column in ("标题", "帖子内容", "时间", "日期"):
            if not frame[column].map(lambda value: isinstance(value, str)).all():
                raise ValueError(f"非文本字段: {spec.path}:{column}")
        dates = pd.to_datetime(frame["时间"], format=TIME_FORMAT, errors="raise")
        if (
            not dates.dt.strftime(TIME_FORMAT).eq(frame["时间"]).all()
            or not dates.dt.strftime("%m-%d").eq(frame["日期"]).all()
        ):
            raise ValueError(f"日期字段不一致: {spec.path}")
        result = pd.DataFrame(
            {
                "stock": stock,
                "excel_row": range(2, len(frame) + 2),
                "source_time": frame["时间"],
                "source_date": dates.dt.strftime("%Y-%m-%d"),
                "base_nav_date": (dates.dt.normalize() + pd.Timedelta(days=1)).dt.strftime(
                    "%Y-%m-%d"
                ),
                "text": frame["标题"] + "\n" + frame["帖子内容"],
                "title_length": frame["标题"].str.len(),
                "body_length": frame["帖子内容"].str.len(),
                "file_sha256": spec.sha256,
            }
        )
        result["record_id"] = stock + ":excel-row-" + result.excel_row.astype(str)
        frames.append(result)
        audits.append(
            {
                **spec.model_dump(),
                "empty_title": int(frame["标题"].eq("").sum()),
                "empty_body": int(frame["帖子内容"].eq("").sum()),
                "both_blank": int((frame["标题"].eq("") & frame["帖子内容"].eq("")).sum()),
                "first_source_time": dates.min().strftime(TIME_FORMAT),
                "last_source_time": dates.max().strftime(TIME_FORMAT),
            }
        )
    return pd.concat(frames, ignore_index=True), {
        "complete_stream": True,
        "rows": sum(s.rows for s in specs),
        "files": audits,
        "temporal_integrity": "unverified",
        "versions": {name: version(name) for name in ("pandas", "python-calamine")},
    }


def daily_text(
    events: pd.DataFrame, *, base_dates: tuple[str, ...], stocks: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回固定日期的完整原文和选中事件；少一个日期或股票均失败，不替换样本。"""
    if (
        not isinstance(base_dates, tuple)
        or not base_dates
        or any(type(d) is not str for d in base_dates)
        or len(set(base_dates)) != len(base_dates)
        or not isinstance(stocks, tuple)
        or not stocks
        or len(set(stocks)) != len(stocks)
    ):
        raise ValueError("日期和股票必须为非空无重复 tuple")
    parsed = pd.to_datetime(list(base_dates), format="%Y-%m-%d", errors="raise")
    if parsed.strftime("%Y-%m-%d").tolist() != list(base_dates):
        raise ValueError("基准日期格式不符")
    if events.record_id.duplicated().any() or not events.text.map(type).eq(str).all():
        raise ValueError("事件身份重复或原文非字符串")
    if set(events.stock) != set(stocks):
        raise ValueError("事件股票集合与声明不符")
    dates = pd.to_datetime(events.source_time, format=TIME_FORMAT, errors="raise")
    expected = (dates.dt.normalize() + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    if not expected.eq(events.base_nav_date).all():
        raise ValueError("事件基准日期不是源日期下一自然日")
    selected = events.loc[events.base_nav_date.isin(base_dates)].sort_values(
        ["base_nav_date", "stock", "excel_row"], kind="stable"
    )
    coverage = selected.groupby("base_nav_date").stock.agg(set)
    if set(coverage.index) != set(base_dates) or any(s != set(stocks) for s in coverage):
        raise ValueError("固定日期缺少股票源行")
    daily = selected.groupby("base_nav_date", sort=True).agg(
        daily_text=("text", "\n".join), source_rows=("record_id", "size")
    )
    daily["source_row_present"] = True
    daily["assumed_available_at"] = daily.index + "T12:00:00+08:00"
    return daily.reset_index(), selected.reset_index(drop=True)
