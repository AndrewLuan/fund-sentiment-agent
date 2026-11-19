# 功能概述：对一份已冻结的净值 CSV 字节计算哈希并生成规范行情表。
# 主要职责：parse_nav_snapshot_csv 校验 UTF-8、CSV 结构和带时区校验时刻；使用 pandas
# C 引擎的 round_trip 浮点解析，保留基金代码、日期、来源字符串及字面 NA；
# 净值日期须是有效的 YYYY-MM-DD，再调用 validate_history。旧宽松格式须沿用旧解析契约。
# 代码库关系：复用 ledger.validate_history；当前提供独立入口，由后续前向接线显式调用。
# 输入输出与副作用：接收不可变 bytes 和时刻，返回 SHA256、解析规则、pandas 版本及表；
# 不读写文件、不取行情、不认证来源。数值按 pandas 整数或 float64 表示，不保证十进制精度；
# 字节哈希对应调用者提供的原字节，不证明这些字节来自上游原始 HTTP 响应。

import csv
import hashlib
import re
from datetime import date, datetime
from io import BytesIO, StringIO

import pandas as pd

from .ledger import validate_history

PARSER_ID = "nav_csv_utf8_pandas_c_round_trip_v1"


def parse_nav_snapshot_csv(payload: bytes, *, now: datetime) -> dict:
    """从同一份不可变字节返回哈希与已校验 DataFrame。"""
    if not isinstance(payload, bytes):
        raise ValueError("snapshot payload must be immutable bytes")
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("validation time must be timezone-aware")
    if b"\x00" in payload:
        raise ValueError("snapshot CSV contains null bytes")
    try:
        # csv 标准库只检查边界，不参与行情数值解析；原 bytes 仍交给 pandas。
        decoded = payload.decode("utf-8-sig")
        reader = csv.reader(StringIO(decoded, newline=""), strict=True)
        header = next((row for row in reader if row), None)
        if not header or len(header) != len(set(header)):
            raise ValueError("invalid or duplicate snapshot CSV header")
        if any(row and len(row) != len(header) for row in reader):
            raise ValueError("snapshot CSV row width mismatch")
        data = pd.read_csv(
            BytesIO(payload),
            engine="c",
            encoding="utf-8",
            dtype={"fund_code": str, "nav_date": str, "source": str},
            keep_default_na=False,
            float_precision="round_trip",
            on_bad_lines="error",
        )
    except (UnicodeDecodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("invalid snapshot CSV bytes") from exc
    if "nav_date" in data:
        for value in data["nav_date"]:
            if (
                not isinstance(value, str)
                or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None
            ):
                raise ValueError("nav_date must be a valid YYYY-MM-DD date")
            try:
                date.fromisoformat(value)
            except ValueError as exc:
                raise ValueError("nav_date must be a valid YYYY-MM-DD date") from exc
    return dict(
        snapshot_sha256=hashlib.sha256(payload).hexdigest(),
        parser_id=PARSER_ID,
        pandas_version=pd.__version__,
        numeric_precision="pandas_integer_or_float64_not_decimal_exact",
        history=validate_history(data, now),
    )
