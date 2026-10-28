# 功能概述：用合成 ZIP 验证 gdelt.audit_gkg_archive 的离线结构审计，不访问真实归档、
# 净值、网络或模型。_record 构造 27 列记录，_archive 生成临时 ZIP 供各边界测试复用。
# 主要职责：检查固定字符串 schema、空字段/中文/重复保留、短长行拒绝定位与完整原文；
# 校验全量拒绝记录、编码失败、ZIP CRC/成员结构、压缩展开限额及临时文件清理。
# 代码库关系：直接调用 src/fund_research/gdelt.py，不依赖 CLI、账本或已下载的数据。
# 输入输出与副作用：只在 pytest tmp_path 写合成 ZIP；审计返回必须可严格序列化为 JSON。
# partial 不能写成 passed；不能通过补列、手工拼行、字符替换或跳过空行掩盖损坏。

import hashlib
import json
import struct
import zipfile
import zlib
from pathlib import Path

import pytest

from fund_research.gdelt import GKG_COLUMNS, audit_gkg_archive


def _record(**overrides):
    values = dict.fromkeys(GKG_COLUMNS, "")
    values.update(
        GKGRECORDID="20150701120000-T1",
        DATE="20150701120000",
        SourceCommonName="example.test",
        DocumentIdentifier="https://example.test/story",
        TranslationInfo="srclc:zho;eng:TEST",
    )
    values.update(overrides)
    return "\t".join(values.values())


def _archive(tmp_path, content, *, members=None, compression=zipfile.ZIP_DEFLATED):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w", compression=compression) as archive:
        for name, data in members if members is not None else [("fixture.gkg.csv", content)]:
            archive.writestr(name, data)
    return path


def test_valid_strings_duplicates_and_provenance(tmp_path):
    first = _record(Organizations='中文组织 "保留引号"', Themes="NA", Amounts="NULL")
    content = (first + "\n" + first).encode("utf-8")
    path = _archive(tmp_path, content)
    result = audit_gkg_archive(path)
    manifest = result["manifest"]
    assert manifest["status"] == "passed"
    assert manifest["valid_record_count"] == 2
    assert manifest["member"]["physical_line_count"] == 2
    assert manifest["duplicate_gkg_record_id_rows"] == 1
    assert manifest["duplicate_document_identifier_rows"] == 1
    assert manifest["archive"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["member"]["sha256"] == hashlib.sha256(content).hexdigest()
    assert manifest["member"]["uncompressed_bytes"] == len(content)
    assert result["rows"][0] == result["rows"][1]
    assert list(result["rows"][0]) == list(GKG_COLUMNS)
    assert result["rows"][0]["Organizations"] == '中文组织 "保留引号"'
    assert result["rows"][0]["Themes"] == "NA"
    assert result["rows"][0]["Amounts"] == "NULL"
    assert result["rows"][0]["Extras"] == ""
    assert result["reject_errors"] == []
    assert all(isinstance(value, str) for row in result["rows"] for value in row.values())
    assert all(not Path(path).exists() for path in manifest["connection_settings"]["allowed_paths"])
    json.dumps(result, allow_nan=False)


def test_short_long_and_trailing_bad_lines_are_explicitly_rejected(tmp_path):
    bad = ["\t".join([str(index)] * count) for index, count in enumerate([20, 1, 1, 1, 8, 28])]
    lines = [_record(), *bad, _record(GKGRECORDID="second"), "last-short"]
    result = audit_gkg_archive(_archive(tmp_path, "\n".join(lines)))
    manifest = result["manifest"]
    assert manifest["status"] == "partial"
    assert manifest["valid_record_count"] == 2
    assert manifest["rejected_physical_line_count"] == 7
    assert manifest["member"]["physical_line_count"] == 9
    errors = result["reject_errors"]
    assert {row["line"] for row in errors} == {2, 3, 4, 5, 6, 7, 9}
    assert {row["csv_line"] for row in errors} == {*bad, "last-short"}
    assert {row["error_type"] for row in errors} == {"MISSING COLUMNS", "TOO MANY COLUMNS"}
    for row in errors:
        assert row["line_byte_position"] > 0
        assert row["byte_position"] >= row["line_byte_position"]
        assert row["error_message"]
        assert any(
            scan["scan_id"] == row["scan_id"] and scan["file_id"] == row["file_id"]
            for scan in result["reject_scans"]
        )
    assert [row["GKGRECORDID"] for row in result["rows"]] == ["20150701120000-T1", "second"]


def test_long_reject_original_and_all_rejects_are_retained(tmp_path):
    long_line = "坏" * 12000
    lines = [long_line, *[f"bad-{index}" for index in range(2050)]]
    result = audit_gkg_archive(_archive(tmp_path, "\n".join(lines)))
    assert result["manifest"]["status"] == "partial"
    assert result["manifest"]["rejected_physical_line_count"] == 2051
    assert result["manifest"]["valid_record_count"] == 0
    assert result["reject_errors"][0]["csv_line"] == long_line
    assert {row["line"] for row in result["reject_errors"]} == set(range(1, 2052))
    json.dumps(result, allow_nan=False)


def test_twenty_seven_empty_fields_are_valid(tmp_path):
    result = audit_gkg_archive(_archive(tmp_path, "\t" * 26 + "\n"))
    assert result["manifest"]["status"] == "passed"
    assert result["rows"] == [dict.fromkeys(GKG_COLUMNS, "")]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_empty_physical_lines_cannot_be_silently_lost(tmp_path, position):
    lines = [_record(), _record(GKGRECORDID="second")]
    lines.insert(position, "")
    path = _archive(tmp_path, "\n".join(lines) + "\n")
    # DuckDB 忽略纯空行时必须触发行数核账失败；不能将剩余数据报告为 passed。
    with pytest.raises(ValueError, match="物理行数无法核账"):
        audit_gkg_archive(path)


@pytest.mark.parametrize("invalid", [b"\xff", b"\xe4\xb8", b"\x00"])
def test_invalid_encoding_and_nul_raise_without_replacement(tmp_path, invalid):
    path = _archive(tmp_path, _record().encode("utf-8") + invalid)
    with pytest.raises(ValueError, match="UnicodeDecodeError|NUL"):
        audit_gkg_archive(path)


def test_utf8_across_decompression_chunks_is_preserved(tmp_path):
    value = "a" * 65530 + "中文" * 10
    result = audit_gkg_archive(_archive(tmp_path, _record(Organizations=value)))
    assert result["rows"][0]["Organizations"] == value


def test_size_limits_include_exact_boundary(tmp_path):
    content = _record().encode("utf-8")
    path = _archive(tmp_path, content)
    size = path.stat().st_size
    assert (
        audit_gkg_archive(path, max_compressed_bytes=size, max_uncompressed_bytes=len(content))[
            "manifest"
        ]["status"]
        == "passed"
    )
    with pytest.raises(ValueError, match="压缩文件大小超出限制"):
        audit_gkg_archive(path, max_compressed_bytes=size - 1)
    with pytest.raises(ValueError, match="展开大小超出限制"):
        audit_gkg_archive(path, max_uncompressed_bytes=len(content) - 1)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
@pytest.mark.parametrize("name", ["max_compressed_bytes", "max_uncompressed_bytes"])
def test_invalid_limits_are_rejected(tmp_path, name, value):
    with pytest.raises(ValueError, match="必须为正整数"):
        audit_gkg_archive(tmp_path / "missing.zip", **{name: value})


@pytest.mark.parametrize(
    "members,message",
    [
        ([], "恰有一个"),
        ([("a.gkg.csv", ""), ("b.gkg.csv", "")], "恰有一个"),
        ([("other.csv", "x")], "必须以 gkg.csv"),
        ([("empty.gkg.csv", "")], "展开大小超出限制"),
    ],
)
def test_wrong_members_are_rejected(tmp_path, members, message):
    with pytest.raises(ValueError, match=message):
        audit_gkg_archive(_archive(tmp_path, "", members=members))


def test_member_paths_are_not_extracted_as_paths(tmp_path):
    result = audit_gkg_archive(
        _archive(tmp_path, "", members=[("ignored/", ""), ("../../outside.gkg.csv", _record())])
    )
    assert result["manifest"]["status"] == "passed"
    assert result["manifest"]["member"]["name"] == "../../outside.gkg.csv"
    assert not (tmp_path.parent / "outside.gkg.csv").exists()


@pytest.mark.parametrize("damage", ["not_zip", "truncate", "crc"])
def test_incomplete_or_corrupted_zip_is_rejected(tmp_path, damage):
    path = _archive(tmp_path, _record(), compression=zipfile.ZIP_STORED)
    raw = path.read_bytes()
    if damage == "not_zip":
        raw = b"this is not zip"
    elif damage == "truncate":
        raw = raw[:-30]
    else:
        offset = raw.index(b"20150701120000-T1")
        raw = raw[:offset] + b"X" + raw[offset + 1 :]
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="BadZipFile"):
        audit_gkg_archive(path)


def test_forged_member_size_and_crc_cannot_hide_trailing_data(tmp_path):
    first = (_record() + "\n").encode()
    content = first + _record(GKGRECORDID="must-not-disappear").encode()
    path = _archive(tmp_path, content)
    raw = bytearray(path.read_bytes())
    central = raw.index(b"PK\x01\x02")
    # 合成损坏 ZIP：局部头与中央目录的 CRC/展开大小都声称只有第一行。
    for crc_offset, size_offset in ((14, 22), (central + 16, central + 24)):
        struct.pack_into("<I", raw, crc_offset, zlib.crc32(first))
        struct.pack_into("<I", raw, size_offset, len(first))
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="BadZipFile|展开超过声明"):
        audit_gkg_archive(path)


@pytest.mark.parametrize("value", ["https://example.test/archive.zip", "s3://bucket/archive.zip"])
def test_remote_paths_are_rejected(value):
    with pytest.raises(ValueError, match="不支持 URL"):
        audit_gkg_archive(value)


def test_missing_local_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="已存在的本地 ZIP"):
        audit_gkg_archive(tmp_path / "missing.zip")
