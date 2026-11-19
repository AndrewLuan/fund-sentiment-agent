"""用合成字节验证净值快照解析、哈希与浮点精度边界。"""

from datetime import datetime, timezone
from hashlib import sha256

import pandas as pd
import pytest

from fund_research.nav_snapshot_csv import PARSER_ID, parse_nav_snapshot_csv

NOW = datetime(2026, 11, 19, 12, tzinfo=timezone.utc)
HEADER = b"fund_code,nav_date,unit_nav,observed_at,source\n"


def _row(day, value, source):
    return f"000001,{day},{value},2026-11-19T10:00:00+00:00,{source}\n".encode()


def test_round_trip_precision_hash_and_literal_sources():
    payload = (
        HEADER
        + _row("2026-11-17", "0.12345678901234560", "NA")
        + _row("2026-11-18", "0.12345678901234568", "123")
    )
    result = parse_nav_snapshot_csv(payload, now=NOW)
    data = result["history"]
    assert result["snapshot_sha256"] == sha256(payload).hexdigest()
    assert result["parser_id"] == PARSER_ID
    assert result["pandas_version"] == pd.__version__
    assert result["numeric_precision"] == "pandas_integer_or_float64_not_decimal_exact"
    assert data.fund_code.tolist() == ["000001", "000001"]
    assert data.source.tolist() == ["NA", "123"]
    assert data.unit_nav.iloc[1] > data.unit_nav.iloc[0]
    assert (data.unit_nav.iloc[1] / data.unit_nav.iloc[0] - 1) > 0


def test_float64_limit_is_explicit():
    payload = HEADER + _row("2026-11-18", "1.0000000000000001", "fixture")
    result = parse_nav_snapshot_csv(payload, now=NOW)
    assert result["history"].unit_nav.iloc[0] == 1.0
    assert "not_decimal_exact" in result["numeric_precision"]


def test_valid_csv_quoting_and_utf8_bom():
    payload = b"\xef\xbb\xbf" + HEADER + _row("2026-11-18", "1.25", '"来源,第一行"')
    result = parse_nav_snapshot_csv(payload, now=NOW)
    assert result["history"].source.iloc[0] == "来源,第一行"
    assert result["snapshot_sha256"] == sha256(payload).hexdigest()


@pytest.mark.parametrize("source", ["", " "])
def test_empty_source_is_invalid(source):
    payload = HEADER + _row("2026-11-18", "1", source)
    with pytest.raises(ValueError, match="来源"):
        parse_nav_snapshot_csv(payload, now=NOW)


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        HEADER + b"000001,2026-11-18,1,2026-11-19T10:00:00+00:00,\xff\n",
        HEADER + b'000001,2026-11-18,1,2026-11-19T10:00:00+00:00,"unfinished\n',
        HEADER + b"000001,2026-11-18,1,2026-11-19T10:00:00+00:00,a\x00b\n",
        HEADER + b"000001,2026-11-18,1,2026-11-19T10:00:00+00:00,a,extra\n",
        b"fund_code,nav_date,unit_nav,observed_at,source,source\n",
    ],
)
def test_damaged_or_ambiguous_bytes_are_rejected(payload):
    with pytest.raises(ValueError):
        parse_nav_snapshot_csv(payload, now=NOW)


def test_input_and_observation_time_validation():
    payload = HEADER + _row("2026-11-18", "1", "fixture")
    with pytest.raises(ValueError, match="immutable bytes"):
        parse_nav_snapshot_csv(bytearray(payload), now=NOW)
    with pytest.raises(ValueError, match="timezone-aware"):
        parse_nav_snapshot_csv(payload, now=datetime(2026, 11, 19))
    future = HEADER + b"000001,2026-11-18,1,2026-11-19T13:00:00+00:00,fixture\n"
    with pytest.raises(ValueError, match="未来"):
        parse_nav_snapshot_csv(future, now=NOW)


@pytest.mark.parametrize(
    "day",
    [
        "0",
        "86400000000000",
        "01/02/2026",
        "20260201",
        "2026-1-02",
        "2026-02-30",
        "2025-02-29",
        "2026-02-01T00:00:00",
        " 2026-02-01",
    ],
)
def test_nav_date_requires_unambiguous_valid_iso_date(day):
    payload = HEADER + _row(day, "1", "fixture")
    with pytest.raises(ValueError, match="nav_date must be a valid YYYY-MM-DD date"):
        parse_nav_snapshot_csv(payload, now=NOW)


def test_valid_leap_day_and_naive_observation_rejected():
    valid = HEADER + _row("2024-02-29", "1", "fixture")
    assert (
        parse_nav_snapshot_csv(valid, now=NOW)["history"].nav_date.iloc[0].isoformat()
        == "2024-02-29"
    )
    naive = HEADER + b"000001,2024-02-29,1,2026-11-19T10:00:00,fixture\n"
    with pytest.raises(ValueError, match="时区"):
        parse_nav_snapshot_csv(naive, now=NOW)
