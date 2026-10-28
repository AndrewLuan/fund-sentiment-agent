# 功能概述：按独立冻结协议取得固定 Zenodo 44 文件集合，再以独立命令做离线 CSV 来源审计。
# 主要职责：load_contract 核对协议、官方元数据、文件清单和固定配额；acquire 串行下载
# 43 文件并核验复用文件；download_one 用 requests 原始流、精确长度及 MD5/SHA256 留证。
# hard_deadline 用 monotonic 与 POSIX 定时信号中断阻塞读取，不把 socket 空闲超时当总时限。
# audit/audit_file 复用标准 csv/date/statistics，保留重复与固定数量原行，仅报告结构及日期线索。
# 代码库关系：独立 ignored 研究脚本，不导入产品代码、不读取净值、不调用 LLM 或训练器。
# 输入输出与副作用：validate 不读 CSV；acquire/audit 须提供已冻结协议及其 SHA256，分别
# 写新取数目录和新 audit 子目录。失败保留 .part、逐文件清单与集合状态，不重试/跳转/覆盖。
# 原始下载不复制为“清洗”数据；复用文件只读。完整性通过仍为 temporal_integrity=unverified，
# 未来年份提及不当作日期错误；先前 GubaSenti 判断与其他研究文件完全不在本脚本范围内。
# main 先打印完整结果，仅对应子命令的完成状态返回 0，partial/其他状态返回 1。

import argparse
import csv
import hashlib
import json
import os
import re
import signal
import statistics
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests
from requests.adapters import HTTPAdapter

RECORD_ID = 17769344
REUSE_NAME = "601225_陕西煤业_complete.csv"
DATE_START, DATE_END = date(2019, 1, 1), date(2023, 12, 31)
YEAR_PATTERN = r"(?<![0-9])((?:19|20)[0-9]{2})年"
MAX_TOTAL_BYTES = 408049823
SAFE_HEADERS = {
    "content-length",
    "content-type",
    "content-encoding",
    "transfer-encoding",
    "etag",
    "last-modified",
    "date",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def fingerprint(path):
    md5, sha, size = hashlib.md5(), hashlib.sha256(), 0
    with Path(path).open("rb") as stream:
        while chunk := stream.read(65536):
            md5.update(chunk)
            sha.update(chunk)
            size += len(chunk)
    return {"bytes": size, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def checked_json(path, expected_sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"pinned JSON hash mismatch: {Path(path).name}")
    return json.loads(raw)


def core(item):
    return {
        key: item[key] for key in ("filename", "file_id", "url", "declared_bytes", "declared_md5")
    }


def check_file(item):
    name, size = item["filename"], item["declared_bytes"]
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[0-9]{6}_[^/\\]+_complete\.csv", name)
        or any(ord(c) < 32 or ord(c) == 127 for c in name)
    ):
        raise ValueError("unsafe or unsupported filename")
    if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= MAX_TOTAL_BYTES:
        raise ValueError("invalid declared byte size")
    if not isinstance(item["declared_md5"], str) or not re.fullmatch(
        r"[0-9a-f]{32}", item["declared_md5"]
    ):
        raise ValueError("invalid publisher MD5")
    parsed = urlparse(item["url"])
    if (
        parsed.scheme != "https"
        or parsed.netloc != "zenodo.org"
        or parsed.query
        or parsed.fragment
        or parsed.params
        or unquote(parsed.path) != f"/api/records/{RECORD_ID}/files/{name}/content"
    ):
        raise ValueError("URL must be the exact fixed-record official file URL")


def load_contract(protocol_path, expected_sha, *, require_frozen):
    protocol = checked_json(protocol_path, expected_sha)
    if (
        protocol.get("kind") != "zenodo-fixed-collection-acquisition-audit"
        or protocol.get("record_id") != RECORD_ID
    ):
        raise ValueError("wrong protocol kind or record")
    if require_frozen:
        if protocol.get("status") != "frozen":
            raise ValueError("execution requires an actually frozen protocol")
        frozen = datetime.fromisoformat(protocol["frozen_at"])
        if frozen.tzinfo is None or frozen > datetime.now(timezone.utc):
            raise ValueError("execution requires a past aware frozen_at")
    elif protocol.get("status") not in {"ready_for_review", "frozen"}:
        raise ValueError("protocol is not ready for review")
    if fingerprint(__file__)["sha256"] != protocol["driver_sha256"]:
        raise ValueError("driver hash differs from protocol")
    metadata = checked_json(protocol["metadata_path"], protocol["metadata_sha256"])
    inventory = checked_json(protocol["file_inventory_path"], protocol["file_inventory_sha256"])
    if (
        metadata.get("id") != RECORD_ID
        or metadata.get("revision") != protocol["record_revision"]
        or metadata.get("doi") != f"10.5281/zenodo.{RECORD_ID}"
        or inventory.get("record_id") != RECORD_ID
        or inventory.get("raw_metadata_sha256") != protocol["metadata_sha256"]
    ):
        raise ValueError("record metadata identity mismatch")
    official = [
        {
            "filename": item["key"],
            "file_id": item["id"],
            "url": item["links"]["self"],
            "declared_bytes": item["size"],
            "declared_md5": item["checksum"].removeprefix("md5:"),
        }
        for item in metadata["files"]
    ]
    if any(not item["checksum"].startswith("md5:") for item in metadata["files"]):
        raise ValueError("unsupported official checksum")
    for item in official:
        check_file(item)
    if (
        len(official) != 44
        or len({item["filename"].casefold() for item in official}) != 44
        or len({item["filename"][:6] for item in official}) != 44
        or len({item["url"] for item in official}) != 44
    ):
        raise ValueError("fixed collection must contain 44 unique files and symbols")
    if [core(item) for item in inventory["files"]] != official:
        raise ValueError("inventory differs from pinned official metadata")
    ordered = sorted(official, key=lambda item: item["filename"])
    reuse = protocol["reuse_existing"]
    matching = [item for item in official if item["filename"] == REUSE_NAME]
    if (
        len(matching) != 1
        or reuse["filename"] != REUSE_NAME
        or reuse["expected_bytes"] != matching[0]["declared_bytes"]
        or reuse["expected_md5"] != matching[0]["declared_md5"]
        or not re.fullmatch(r"[0-9a-f]{64}", reuse["expected_sha256"])
    ):
        raise ValueError("reuse entry does not match the fixed source")
    downloads = [item for item in ordered if item["filename"] != REUSE_NAME]
    if protocol["downloads"] != downloads or len(downloads) != 43:
        raise ValueError("download list must be the fixed sorted remaining 43 files")
    total = sum(item["declared_bytes"] for item in official)
    limits = protocol["limits"]
    if (
        total != protocol["declared_total_bytes"]
        or total > MAX_TOTAL_BYTES
        or limits
        != {
            "requests": 43,
            "network_body_bytes": total - reuse["expected_bytes"],
            "per_file_seconds": 120,
            "collection_seconds": 1800,
            "retries": 0,
            "redirects": 0,
            "resume": False,
            "overwrite": False,
        }
    ):
        raise ValueError("fixed download quota mismatch")
    if protocol["audit"] != {
        "schema": ["Date", "Text"],
        "start_date": "2019-01-01",
        "end_date": "2023-12-31",
        "first_rows": 3,
        "last_rows": 3,
        "first_invalid_rows": 20,
        "first_future_year_rows": 20,
        "future_year_pattern": YEAR_PATTERN,
        "csv_field_size_limit": max(item["declared_bytes"] for item in official),
    }:
        raise ValueError("fixed audit contract mismatch")
    destination = Path(protocol["destination"])
    if (
        not destination.is_absolute()
        or not Path(reuse["path"]).is_absolute()
        or destination == Path(reuse["path"]).parent
    ):
        raise ValueError("output and reuse paths must be distinct absolute paths")
    return protocol, ordered


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("acquisition monotonic deadline reached")


@contextmanager
def hard_deadline(deadline):
    """Standalone POSIX main-thread guard; interrupt even a stalled blocking raw.read."""
    check_time(deadline)
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "setitimer"
    ):
        raise RuntimeError("hard deadline requires POSIX main thread; no request allowed")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("refuse to replace an existing process alarm")
    old_handler = signal.getsignal(signal.SIGALRM)

    def expired(_signum, _frame):
        raise TimeoutError("acquisition hard deadline reached")

    signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(0.000001, deadline - time.monotonic()))
        yield
        check_time(deadline)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def download_one(session, item, destination, collection_deadline, remaining_budget):
    part = destination / (item["filename"] + ".part")
    final = destination / item["filename"]
    record = {
        **item,
        "schema_version": 1,
        "started_at": utc(),
        "status": "failed",
        "request_attempted": False,
        "path": str(part),
        "response_headers": {},
        "bytes": 0,
        "received_body_bytes": 0,
    }
    response = None
    try:
        if part.exists() or final.exists() or item["declared_bytes"] > remaining_budget:
            raise ValueError("existing output or insufficient collection byte budget")
        deadline = min(collection_deadline, time.monotonic() + 120)
        with hard_deadline(deadline), part.open("xb") as stream:
            record["request_attempted"] = True
            response = session.get(
                item["url"],
                headers={"Accept-Encoding": "identity"},
                stream=True,
                allow_redirects=False,
                timeout=(
                    min(15, deadline - time.monotonic()),
                    min(15, deadline - time.monotonic()),
                ),
            )
            check_time(deadline)
            record["http_status"] = response.status_code
            headers = {key.lower(): value for key, value in response.headers.items()}
            record["response_headers"] = {
                key: value for key, value in headers.items() if key in SAFE_HEADERS
            }
            if response.status_code != 200 or headers.get(
                "content-encoding", "identity"
            ).lower() not in {"identity", ""}:
                raise ValueError("HTTP status or encoding mismatch; no redirects")
            if headers.get("transfer-encoding"):
                raise ValueError("require Content-Length framing, not chunked transfer")
            length = headers.get("content-length", "")
            if not re.fullmatch(r"[0-9]+", length) or int(length) != item["declared_bytes"]:
                raise ValueError("Content-Length must equal the exact frozen file size")
            while record["bytes"] < item["declared_bytes"]:
                check_time(deadline)
                requested = min(65536, item["declared_bytes"] - record["bytes"])
                block = response.raw.read(requested, decode_content=False)
                if not block:
                    raise ValueError("HTTP body ended before the exact declared length")
                record["received_body_bytes"] += len(block)
                if len(block) > requested:
                    raise ValueError("raw reader exceeded requested byte cap")
                stream.write(block)
                record["bytes"] += len(block)
                check_time(deadline)
            stream.flush()
            hashes = fingerprint(part)
            record.update(hashes)
            if hashes["bytes"] != item["declared_bytes"] or hashes["md5"] != item["declared_md5"]:
                raise ValueError("full byte count or publisher MD5 mismatch")
            check_time(deadline)
            # Exclusive promotion prevents replacing a concurrently created final file.
            os.link(part, final)
            record["path"] = str(final)
            part.unlink()
            check_time(deadline)
        record.update(status="downloaded_unparsed", retrieved_at=utc())
    except Exception as exc:
        record.update(
            status="partial" if record["bytes"] else "failed",
            error={"type": type(exc).__name__, "message": str(exc)},
        )
    finally:
        if response is not None:
            try:
                response.close()
            except Exception as exc:
                record.update(
                    status="failed", close_error={"type": type(exc).__name__, "message": str(exc)}
                )
        retained = Path(record["path"])
        try:
            if retained.exists():
                record.update(fingerprint(retained))
        except Exception as exc:
            record.update(
                status="failed",
                fingerprint_error={"type": type(exc).__name__, "message": str(exc)},
            )
        record["completed_at"] = utc()
    return record


def acquire(protocol_path, expected_sha):
    protocol, files = load_contract(protocol_path, expected_sha, require_frozen=True)
    destination = Path(protocol["destination"])
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "source-records").mkdir()
    (destination / "protocol.json").write_bytes(Path(protocol_path).read_bytes())
    (destination / "driver.py").write_bytes(Path(__file__).read_bytes())
    started = time.monotonic()
    deadline = started + protocol["limits"]["collection_seconds"]
    result = {
        "kind": "zenodo-fixed-collection-acquisition",
        "schema_version": 1,
        "status": "partial",
        "started_at": utc(),
        "protocol_sha256": expected_sha,
        "driver_sha256": fingerprint(__file__)["sha256"],
        "records": [],
        "request_attempts": 0,
        "network_body_bytes": 0,
        "errors": [],
        "temporal_integrity": {"status": "unverified"},
        "predictive_source_accepted": False,
    }
    save(
        destination / "execution-started.json",
        {"started_at": result["started_at"], "protocol_sha256": expected_sha},
    )
    try:
        reuse = protocol["reuse_existing"]
        reused = {
            **next(item for item in files if item["filename"] == REUSE_NAME),
            "schema_version": 1,
            "path": reuse["path"],
            "status": "failed",
            "request_attempted": False,
            "expected_sha256": reuse["expected_sha256"],
        }
        result["records"].append(reused)
        with hard_deadline(deadline):
            hashes = fingerprint(reuse["path"])
        reused.update(hashes)
        if hashes != {
            "bytes": reuse["expected_bytes"],
            "md5": reuse["expected_md5"],
            "sha256": reuse["expected_sha256"],
        }:
            raise ValueError("existing reusable CSV fingerprint mismatch; do not redownload")
        reused.update(status="reused_unparsed", verified_at=utc())
        save(destination / "source-records" / (REUSE_NAME + ".json"), reused)
        with requests.Session() as session:
            session.trust_env = False
            session.mount("https://", HTTPAdapter(max_retries=0))
            for item in protocol["downloads"]:
                check_time(deadline)
                record = download_one(
                    session,
                    item,
                    destination,
                    deadline,
                    protocol["limits"]["network_body_bytes"] - result["network_body_bytes"],
                )
                result["records"].append(record)
                result["request_attempts"] += int(record["request_attempted"])
                result["network_body_bytes"] += record["received_body_bytes"]
                save(destination / "source-records" / (item["filename"] + ".json"), record)
                print(
                    json.dumps(
                        {
                            "filename": item["filename"],
                            "status": record["status"],
                            "bytes": record["bytes"],
                            "requests": result["request_attempts"],
                        }
                    ),
                    flush=True,
                )
                if record["status"] != "downloaded_unparsed":
                    raise ValueError("file acquisition failed; collection stopped")
        check_time(deadline)
        if (
            result["request_attempts"] != 43
            or result["network_body_bytes"] != protocol["limits"]["network_body_bytes"]
        ):
            raise ValueError("final acquisition count or byte total mismatch")
        result["status"] = "downloaded_unparsed"
    except Exception as exc:
        result["errors"].append({"type": type(exc).__name__, "message": str(exc)})
    for record in result["records"]:
        record_path = destination / "source-records" / (record["filename"] + ".json")
        if not record_path.exists():
            save(record_path, record)
    result["completed_at"] = utc()
    result["elapsed_seconds"] = time.monotonic() - started
    save(destination / "source-manifest.json", result)
    return result


def audit_file(record, *, field_limit):
    path = Path(record["path"])
    report = {
        "kind": "zenodo-daily-text-file-audit",
        "schema_version": 1,
        "filename": record["filename"],
        "path": str(path),
        "started_at": utc(),
        "status": "partial",
        "scan_complete": False,
        "expected_date_range": [DATE_START.isoformat(), DATE_END.isoformat()],
        "csv_field_size_limit": field_limit,
        "data_records": 0,
        "two_field_records": 0,
        "valid_in_range_date_records": 0,
        "invalid_record_count": 0,
        "invalid_reasons": Counter(),
        "invalid_examples": [],
        "first_rows": [],
        "last_rows": [],
        "future_year_candidate_count": 0,
        "future_year_examples": [],
        "exact_empty_text": 0,
        "whitespace_only_text": 0,
        "errors": [],
        "temporal_integrity": {"status": "unverified"},
        "predictive_source_accepted": False,
        "interpretation": "Future-year mentions are review candidates, not date-error labels; nonmatches do not verify correctness. Daily text has no verified post boundaries.",
    }
    reader, last_physical = None, 0
    dates, lengths, last_rows = Counter(), [], deque(maxlen=3)
    years = re.compile(YEAR_PATTERN)
    old_limit = csv.field_size_limit()
    try:
        before = fingerprint(path)
        report["source_before"] = before
        if any(before[key] != record[key] for key in ("bytes", "md5", "sha256")):
            raise ValueError("CSV differs from its completed acquisition record")
        csv.field_size_limit(field_limit)
        with path.open(encoding="utf-8-sig", errors="strict", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader)
            report["header"] = header
            last_physical = reader.line_num
            if header != ["Date", "Text"]:
                raise ValueError("unexpected CSV header")
            for logical, fields in enumerate(reader, start=2):
                item = {
                    "logical_record_1based": logical,
                    "physical_start_1based": last_physical + 1,
                    "physical_end_1based": reader.line_num,
                    "fields": fields,
                }
                last_physical = reader.line_num
                report["data_records"] += 1
                if len(report["first_rows"]) < 3:
                    report["first_rows"].append(item)
                last_rows.append(item)
                reasons, day = [], None
                if len(fields) != 2:
                    reasons.append("row_width")
                else:
                    report["two_field_records"] += 1
                    text = fields[1]
                    lengths.append(len(text))
                    if text == "":
                        report["exact_empty_text"] += 1
                        reasons.append("exact_empty_text")
                    elif text.isspace():
                        report["whitespace_only_text"] += 1
                        reasons.append("whitespace_only_text")
                    try:
                        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", fields[0]):
                            raise ValueError("date shape")
                        day = date.fromisoformat(fields[0])
                    except ValueError:
                        reasons.append("invalid_date")
                    if day is not None:
                        dates[day] += 1
                        if not DATE_START <= day <= DATE_END:
                            reasons.append("out_of_range_date")
                        else:
                            report["valid_in_range_date_records"] += 1
                            later = [
                                int(value) for value in years.findall(text) if int(value) > day.year
                            ]
                            if later:
                                report["future_year_candidate_count"] += 1
                                if len(report["future_year_examples"]) < 20:
                                    report["future_year_examples"].append(
                                        {**item, "literal_later_years": later}
                                    )
                        if dates[day] > 1:
                            reasons.append("duplicate_date_excess")
                if reasons:
                    report["invalid_record_count"] += 1
                    report["invalid_reasons"].update(reasons)
                    if len(report["invalid_examples"]) < 20:
                        report["invalid_examples"].append({**item, "reasons": reasons})
        report["scan_complete"] = True
    except Exception as exc:
        report["errors"].append(
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "physical_line": reader.line_num if reader else None,
                "last_complete_physical_line": last_physical,
            }
        )
    finally:
        csv.field_size_limit(old_limit)
    report["last_rows"] = list(last_rows)
    try:
        report["source_after"] = fingerprint(path) if path.exists() else None
    except Exception as exc:
        report["source_after"] = None
        report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
    report["source_unchanged"] = (
        report.get("source_before") is not None
        and report["source_before"] == report["source_after"]
    )
    report["date_min"] = min(dates).isoformat() if dates else None
    report["date_max"] = max(dates).isoformat() if dates else None
    report["date_summary_scope"] = "all calendar-valid parsed dates, including out-of-range rows"
    report["duplicate_date_rows"] = sum(count for count in dates.values() if count > 1)
    report["duplicate_date_excess"] = sum(count - 1 for count in dates.values() if count > 1)
    report["missing_dates"] = [
        (DATE_START + timedelta(days=offset)).isoformat()
        for offset in range((DATE_END - DATE_START).days + 1)
        if DATE_START + timedelta(days=offset) not in dates
    ]
    report["text_length_summary"] = {
        "scope": "all two-field records",
        "count": len(lengths),
        "min": min(lengths) if lengths else None,
        "max": max(lengths) if lengths else None,
        "mean": statistics.mean(lengths) if lengths else None,
        "median": statistics.median(lengths) if lengths else None,
    }
    if (
        report["scan_complete"]
        and not report["errors"]
        and not report["invalid_record_count"]
        and not report["missing_dates"]
        and report["source_unchanged"]
    ):
        report["status"] = "completed_structural_audit_only"
    report["completed_at"] = utc()
    return report


def audit(protocol_path, expected_sha):
    protocol, files = load_contract(protocol_path, expected_sha, require_frozen=True)
    destination = Path(protocol["destination"])
    source_path = destination / "source-manifest.json"
    source_hash = fingerprint(source_path)["sha256"]
    source = json.loads(source_path.read_bytes())
    if (
        source["status"] != "downloaded_unparsed"
        or source["protocol_sha256"] != expected_sha
        or len(source["records"]) != 44
    ):
        raise ValueError("offline collection audit requires the completed frozen acquisition")
    records = {record["filename"]: record for record in source["records"]}
    if len(records) != 44 or set(records) != {item["filename"] for item in files}:
        raise ValueError("source manifest is not the complete fixed collection")
    for item in files:
        record = records[item["filename"]]
        expected_path = (
            protocol["reuse_existing"]["path"]
            if item["filename"] == REUSE_NAME
            else str(destination / item["filename"])
        )
        expected_status = (
            "reused_unparsed" if item["filename"] == REUSE_NAME else "downloaded_unparsed"
        )
        if (
            core(record) != item
            or record["path"] != expected_path
            or record["status"] != expected_status
            or record["bytes"] != item["declared_bytes"]
            or record["md5"] != item["declared_md5"]
        ):
            raise ValueError("source record path, status or frozen metadata mismatch")
    out = destination / "audit"
    out.mkdir(exist_ok=False)
    result = {
        "kind": "zenodo-fixed-collection-structural-audit",
        "schema_version": 1,
        "status": "partial",
        "started_at": utc(),
        "protocol_sha256": expected_sha,
        "driver_sha256": fingerprint(__file__)["sha256"],
        "source_manifest_sha256": source_hash,
        "files": [],
        "temporal_integrity": {"status": "unverified"},
        "predictive_source_accepted": False,
    }
    for item in files:
        report = audit_file(
            records[item["filename"]], field_limit=protocol["audit"]["csv_field_size_limit"]
        )
        report_path = out / (item["filename"] + ".json")
        save(report_path, report)
        result["files"].append(
            {
                "filename": item["filename"],
                "status": report["status"],
                "source_path": report["path"],
                "source_sha256": records[item["filename"]]["sha256"],
                "audit_path": str(report_path),
                "audit_sha256": fingerprint(report_path)["sha256"],
            }
        )
    result["source_manifest_unchanged"] = fingerprint(source_path)["sha256"] == source_hash
    if (
        all(item["status"] == "completed_structural_audit_only" for item in result["files"])
        and result["source_manifest_unchanged"]
    ):
        result["status"] = "completed_structural_audit_only"
    result["completed_at"] = utc()
    save(out / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("validate", "acquire", "audit"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if args.command == "validate":
        _, files = load_contract(args.protocol, args.protocol_sha256, require_frozen=False)
        result = {
            "status": "contract_validated_only",
            "files": len(files),
            "network_requests": 0,
            "csv_reads": 0,
        }
    else:
        result = (acquire if args.command == "acquire" else audit)(
            args.protocol, args.protocol_sha256
        )
    print(json.dumps(result, ensure_ascii=False))
    success_status = {
        "validate": "contract_validated_only",
        "acquire": "downloaded_unparsed",
        "audit": "completed_structural_audit_only",
    }[args.command]
    raise SystemExit(0 if result.get("status") == success_status else 1)


if __name__ == "__main__":
    main()
