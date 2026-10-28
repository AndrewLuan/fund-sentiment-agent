# 功能概述：离线审计单个本地 GDELT GKG ZIP，复用 DuckDB CSV 解析器和 rejects 表，
# 将结构有效的记录与坏行账本分开返回；不下载、修补、拼接或去重新闻，不接入预测。
# 主要职责：GKG_COLUMNS 固定官方 27 列；_archive_bytes 检查本地文件与压缩大小；
# _unpack_member 使用 zipfile 有界读取单成员、校验 CRC/UTF-8 并计算成员哈希和物理行数；
# _scan_member 完整物化全部字符串列，再导出有效行及完整拒绝表；audit_gkg_archive
# 组合来源、包版本、参数和行数审计，返回 manifest/rows/reject_errors/reject_scans。
# 代码库关系：本模块只依赖标准库和 duckdb；tests/test_gdelt.py 使用合成 ZIP 检查契约。
# 调用方负责保存返回结果，不能用归档批次时间回填 annotation 的 observed_at。
# 输入输出与副作用：默认接受最大 15 MiB 压缩、100 MiB 展开，另读至多 1 字节检测
# 伪造的展开大小，检测字节不写入结果；只产生并清理临时 TSV，
# DuckDB 使用独立内存连接，关闭扩展自动安装/加载和外部访问，仅放行该临时文件。
# 保留重复和空字符串；任何拒绝记录均标 partial，passed 仅表示结构审计通过。
# 限额、ZIP 完整性、编码和不能核账的解析错误抛 ValueError；不以补齐、替换字符、
# 忽略空行或截短坏行隐藏失败。所有字节定位指向解压成员，不能当成 ZIP 内偏移。

from __future__ import annotations

import codecs
import copy
import hashlib
import io
import os
import zipfile
import zlib
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

GKG_COLUMNS = (
    "GKGRECORDID",
    "DATE",
    "SourceCollectionIdentifier",
    "SourceCommonName",
    "DocumentIdentifier",
    "Counts",
    "V2Counts",
    "Themes",
    "V2Themes",
    "Locations",
    "V2Locations",
    "Persons",
    "V2Persons",
    "Organizations",
    "V2Organizations",
    "V2Tone",
    "Dates",
    "GCAM",
    "SharingImage",
    "RelatedImages",
    "SocialImageEmbeds",
    "SocialVideoEmbeds",
    "Quotations",
    "AllNames",
    "Amounts",
    "TranslationInfo",
    "Extras",
)


def _archive_bytes(path: Path, limit: int) -> bytes:
    if not path.is_file():
        raise ValueError("输入必须是已存在的本地 ZIP 文件")
    with path.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        if size <= 0 or size > limit:
            raise ValueError(f"压缩文件大小超出限制: {size}，上限 {limit}")
        raw = source.read(limit)
        if len(raw) != size or os.fstat(source.fileno()).st_size != size:
            raise ValueError("读取过程中 ZIP 大小变化，拒绝审计")
    return raw


def _unpack_member(raw: bytes, target: Path, limit: int) -> dict[str, Any]:
    member_hash = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    actual_size = 0
    line_breaks = 0
    last_byte = b""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        if len(members) != 1:
            raise ValueError("ZIP 必须恰有一个非目录 GKG 成员")
        member = members[0]
        if not member.filename.endswith("gkg.csv"):
            raise ValueError("ZIP 唯一文件成员必须以 gkg.csv 结尾")
        if member.flag_bits & 1:
            raise ValueError("不接受加密 ZIP 成员")
        if member.file_size <= 0 or member.file_size > limit:
            raise ValueError(f"展开大小超出限制: {member.file_size}，上限 {limit}")
        # zipfile 默认按声明大小截断，并只对截断结果验 CRC。公开 API 接受 ZipInfo；
        # 副本多留 1 字节检测空间，原 CRC 不变，防止伪造大小/CRC 隐藏后续数据。
        # 该检测字节不写入临时文件；最多展开声明大小加 1 字节，实际接受上限不变。
        checked_member = copy.copy(member)
        checked_member.file_size += 1
        with archive.open(checked_member) as source, target.open("xb") as output:
            while actual_size < member.file_size:
                chunk = source.read(min(65536, member.file_size - actual_size))
                if not chunk:
                    raise ValueError("ZIP 成员内容不足，实际大小与声明不一致")
                if b"\x00" in chunk:
                    raise ValueError("GKG 成员包含 NUL，拒绝可能改变字段边界的解析")
                decoder.decode(chunk, final=False)
                output.write(chunk)
                member_hash.update(chunk)
                actual_size += len(chunk)
                line_breaks += chunk.count(b"\n")
                last_byte = chunk[-1:]
            decoder.decode(b"", final=True)
            # 哨兵未出现才接受原声明大小；zipfile 仍负责解压和原始 CRC 验证。
            if source.read(1):
                raise ValueError("ZIP 成员展开超过声明大小")
    return {
        "name": member.filename,
        "sha256": member_hash.hexdigest(),
        "uncompressed_bytes": actual_size,
        "physical_line_count": line_breaks + int(last_byte != b"\n"),
    }


def _records(connection: duckdb.DuckDBPyConnection, table: str) -> list[dict[str, Any]]:
    result = connection.execute(f"SELECT * FROM {table}")
    names = [column[0] for column in result.description]
    return [dict(zip(names, row, strict=True)) for row in result.fetchall()]


def _scan_member(target: Path) -> dict[str, Any]:
    options = {
        "columns": dict.fromkeys(GKG_COLUMNS, "VARCHAR"),
        "auto_detect": False,
        "header": False,
        "delim": "\t",
        "quote": "",
        "escape": "",
        "new_line": "\\n",
        "skip": 0,
        "null_padding": False,
        "strict_mode": True,
        "encoding": "utf-8",
        "force_not_null": list(GKG_COLUMNS),
        "parallel": False,
        "max_line_size": 2_000_000,
        "store_rejects": True,
        "rejects_scan": "gkg_reject_scans",
        "rejects_table": "gkg_reject_errors",
        "rejects_limit": 0,
        "rejects_line_size_limit": 0,
    }
    config = {"autoinstall_known_extensions": False, "autoload_known_extensions": False}
    with duckdb.connect(":memory:", config=config) as connection:
        # allowed_paths 只能在连接启动后设置；随后关闭外部访问，不读其他路径或 URL。
        connection.execute("SET allowed_paths = ?", [[str(target)]])
        connection.execute("SET enable_external_access = false")
        arguments = ", ".join(f"{key} = ?" for key in options)
        connection.execute(
            f"CREATE TEMP TABLE gkg_valid AS SELECT * FROM read_csv(?, {arguments})",
            [str(target), *options.values()],
        )
        rows = _records(connection, "gkg_valid")
        rejects = _records(connection, "gkg_reject_errors")
        scans = _records(connection, "gkg_reject_scans")
    return {
        "rows": rows,
        "reject_errors": rejects,
        "reject_scans": scans,
        "parser_options": options,
        "connection_settings": {
            **config,
            "enable_external_access": False,
            "allowed_paths": [str(target)],
        },
    }


def audit_gkg_archive(
    path: str | Path,
    *,
    max_compressed_bytes: int = 15 * 1024 * 1024,
    max_uncompressed_bytes: int = 100 * 1024 * 1024,
) -> dict[str, Any]:
    """审计本地完整 ZIP；partial 保留所有坏行证据，passed 仅代表结构完整。"""
    for name, value in (
        ("max_compressed_bytes", max_compressed_bytes),
        ("max_uncompressed_bytes", max_uncompressed_bytes),
    ):
        if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} 必须为正整数")
    if not isinstance(path, (str, Path)) or "://" in str(path):
        raise ValueError("只接受本地路径，不支持 URL")
    path = Path(path).expanduser().resolve()
    try:
        raw = _archive_bytes(path, int(max_compressed_bytes))
        with TemporaryDirectory(prefix="fund-gkg-audit-") as temporary:
            target = Path(temporary) / "member.gkg.csv"
            member = _unpack_member(raw, target, int(max_uncompressed_bytes))
            result = _scan_member(target)
    except (
        OSError,
        zipfile.BadZipFile,
        RuntimeError,
        EOFError,
        UnicodeError,
        zlib.error,
        NotImplementedError,
        duckdb.Error,
    ) as error:
        raise ValueError(f"GKG 归档审计失败: {type(error).__name__}: {error}") from error
    rows = result["rows"]
    rejects = result["reject_errors"]
    rejected_lines = {(row["scan_id"], row["file_id"], row["line"]) for row in rejects}
    if len(rows) + len(rejected_lines) != member["physical_line_count"]:
        raise ValueError(
            "物理行数无法核账，拒绝静默跳过空行或解析边界变化: "
            f"{member['physical_line_count']} != {len(rows)} + {len(rejected_lines)}"
        )
    manifest = {
        "status": "partial" if rejects else "passed",
        "purpose": "offline_gkg_structural_audit",
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "archive": {
            "path": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "compressed_bytes": len(raw),
        },
        "member": member,
        "duckdb_version": duckdb.__version__,
        "parser_options": result["parser_options"],
        "connection_settings": result["connection_settings"],
        "limits": {
            "max_compressed_bytes": int(max_compressed_bytes),
            "max_uncompressed_bytes": int(max_uncompressed_bytes),
            "uncompressed_overflow_probe_bytes": 1,
        },
        "valid_record_count": len(rows),
        "rejected_physical_line_count": len(rejected_lines),
        "reject_error_count": len(rejects),
        "duplicate_gkg_record_id_rows": len(rows) - len({row["GKGRECORDID"] for row in rows}),
        "duplicate_document_identifier_rows": len(rows)
        - len({row["DocumentIdentifier"] for row in rows}),
        "limitations": [
            "passed 只表示固定格式通过，partial 表示仍有拒绝行；均不证明新闻或历史覆盖完整。",
            "有效行只接受结构，不修复坏行、不恢复被拆开的新闻、不去重。",
            "归档批次时间不是本项目 observed_at；audited_at 仅为本次本地审计时间。",
            "拒绝表字节位置针对解压成员；临时 TSV 和内存数据库在返回前已清理。",
            "本模块不读取净值、不训练、不计算预测效果。",
        ],
    }
    return {
        "manifest": manifest,
        "rows": rows,
        "reject_errors": rejects,
        "reject_scans": result["reject_scans"],
    }
