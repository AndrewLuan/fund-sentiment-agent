# 功能：固定探查 000001 的 2018 年持仓和定期报告首页，只补 AKShare 缺少的原响应留证。
# run_probe 创建独占输出目录，以 Python 子进程隔离包模块的 requests 替换，并施加 180 秒总限。
# _worker 核对包版本/源码后各调用一次；CaptureGet 只允许约定 GET，保留有界原始实体字节。
# _save_table 以 pandas 保存包返回表、列类型与缺失说明，不删重复、不筛季度、不认定历史可用。
# 依赖同目录 protocol.json、已装 AKShare/requests/pandas；不调用 NAV、报告正文或任何模型。
# 错误/超时保留响应前缀和清单；CLI 只在两项均下载且包解析成功时退出 0。内部 --worker
# 仅由父进程使用；父进程超时会 kill 并等待该 worker，无子孙进程或重试调度。

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"
MAX_BYTES = 4 * 1024 * 1024
TOTAL_SECONDS = 180
OPERATIONS = (
    {
        "name": "holdings_2018",
        "module": "akshare.fund.fund_portfolio_em",
        "function": "fund_portfolio_hold_em",
        "kwargs": {"symbol": "000001", "date": "2018"},
        "original_url": "https://fundf10.eastmoney.com/FundArchivesDatas.aspx",
        "effective_url": "https://fundf10.eastmoney.com/FundArchivesDatas.aspx",
        "fixed_params": {
            "type": "jjcc",
            "code": "000001",
            "topline": "100",
            "year": "2018",
            "month": "",
        },
        "dynamic_param": "rt",
    },
    {
        "name": "report_index",
        "module": "akshare.fund.fund_announcement_em",
        "function": "fund_announcement_report_em",
        "kwargs": {"symbol": "000001"},
        "original_url": "http://api.fund.eastmoney.com/f10/JJGG",
        "effective_url": "https://api.fund.eastmoney.com/f10/JJGG",
        "fixed_params": {"fundcode": "000001", "pageIndex": "1", "pageSize": "1000", "type": "3"},
        "dynamic_param": "_",
    },
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _verify_installation():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["operations"] != list(OPERATIONS) or protocol["limits"] != {
        "max_response_bytes": MAX_BYTES,
        "total_seconds": TOTAL_SECONDS,
        "connect_timeout_seconds": 10,
        "read_timeout_seconds": 20,
    }:
        raise ValueError("protocol scope or limits differ from the fixed probe")
    if (
        importlib.metadata.version("akshare") != protocol["akshare_version"]
        or protocol["akshare_version"] != "1.20.2"
    ):
        raise ValueError("AKShare version differs from protocol")
    modules, sources = {}, {}
    for operation in OPERATIONS:
        name = operation["module"]
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        digest = _hash(path)
        if digest != protocol["package_source_sha256"][name]:
            raise ValueError(f"AKShare source hash differs: {name}")
        modules[name] = module
        sources[name] = {"path": str(path), "sha256": digest}
    return modules, sources


class CaptureGet:
    """只实现 get 的模块局部代理；先保存原响应，再交给包的现有解析器。"""

    def __init__(self, operation, directory, deadline):
        self.operation, self.directory, self.deadline = operation, directory, deadline
        self.calls = 0

    def _time(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("probe elapsed budget exceeded")

    def get(self, url, *, params=None, headers=None):
        self.calls += 1
        op = self.operation
        if self.calls != 1:
            raise ValueError("additional request refused")
        self._time()
        if url != op["original_url"] or not isinstance(params, dict):
            raise ValueError("request URL or parameters differ from fixed operation")
        if set(params) != set(op["fixed_params"]) | {op["dynamic_param"]}:
            raise ValueError("unexpected request parameter keys")
        if any(params[key] != value for key, value in op["fixed_params"].items()):
            raise ValueError("request parameter value differs from protocol")
        dynamic = params[op["dynamic_param"]]
        if (op["dynamic_param"] == "rt" and not isinstance(dynamic, str)) or (
            op["dynamic_param"] == "_" and type(dynamic) is not int
        ):
            raise ValueError("unexpected cache-buster type")
        sent_headers = {**(headers or {}), "Accept-Encoding": "identity"}
        raw_path = self.directory / "response.bin"
        record = {
            "status": "started",
            "started_at": _now(),
            "completed_at": None,
            "original_url": url,
            "effective_url": op["effective_url"],
            "params": params,
            "request_headers": sent_headers,
            "response_headers": None,
            "http_status": None,
            "path": str(raw_path),
            "bytes": 0,
            "sha256": None,
            "body_complete": False,
            "byte_semantics": "HTTP entity body after transfer decoding; content encoding is not decoded",
        }
        _write(self.directory / "response.json", record)
        started = time.monotonic()
        try:
            with raw_path.open("xb") as raw, requests.Session() as session:
                session.mount("https://", requests.adapters.HTTPAdapter(max_retries=0))
                with session.get(
                    op["effective_url"],
                    params=params,
                    headers=sent_headers,
                    stream=True,
                    timeout=(10, 20),
                    allow_redirects=False,
                ) as response:
                    record.update(
                        http_status=response.status_code, response_headers=dict(response.headers)
                    )
                    _write(self.directory / "response.json", record)
                    length = response.headers.get("Content-Length")
                    if length is not None and (
                        re.fullmatch(r"[0-9]+", length) is None or int(length) > MAX_BYTES
                    ):
                        raise ValueError("invalid or excessive declared Content-Length")
                    for chunk in response.raw.stream(64 * 1024, decode_content=False):
                        self._time()
                        if not chunk:
                            continue
                        remaining = MAX_BYTES - raw.tell()
                        raw.write(chunk[:remaining])
                        raw.flush()
                        if len(chunk) > remaining:
                            raise ValueError("response exceeds 4 MiB; only bounded prefix retained")
                    if length is not None and raw.tell() != int(length):
                        raise ValueError("response length differs from Content-Length")
                    record["body_complete"] = True
                    if response.status_code != 200:
                        raise ValueError(f"HTTP 200 required, got {response.status_code}")
                    if response.headers.get("Content-Encoding", "").strip().lower() not in (
                        "",
                        "identity",
                    ):
                        raise ValueError("non-identity Content-Encoding refused")
                    if raw.tell() == 0:
                        raise ValueError("empty response refused")
                    self._time()
                    body = raw_path.read_bytes()
                    packaged = requests.Response()
                    packaged.status_code = response.status_code
                    packaged.headers = response.headers.copy()
                    packaged.encoding = response.encoding
                    packaged.url = op["effective_url"]
                    packaged._content = body
                    record["status"] = "downloaded"
                    return packaged
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            record.update(
                completed_at=_now(),
                elapsed_seconds=time.monotonic() - started,
                bytes=raw_path.stat().st_size if raw_path.exists() else 0,
                sha256=_hash(raw_path) if raw_path.exists() else None,
            )
            _write(self.directory / "response.json", record)


def _save_table(frame, directory):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("AKShare did not return a pandas DataFrame")
    table_json, table_csv = directory / "table.json", directory / "table.csv"
    table_json.write_text(
        frame.to_json(orient="split", date_format="iso", force_ascii=False, double_precision=15)
        + "\n",
        encoding="utf-8",
    )
    frame.to_csv(table_csv, index=False, lineterminator="\n")
    return {
        "rows": len(frame),
        "columns": list(frame.columns),
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "missing_counts": [int(value) for value in frame.isna().sum()],
        "duplicate_rows_retained": int(frame.duplicated().sum()),
        "json": {"path": str(table_json), "sha256": _hash(table_json), "orient": "split"},
        "csv": {"path": str(table_csv), "sha256": _hash(table_csv)},
        "serialization": "pandas native export; JSON double_precision=15, NaN/NaT -> null; CSV native float/date strings and empty missing fields; dtypes/missing counts retained, never fill with zero",
        "selection": "all package-returned rows in package order; no quarter filtering or deduplication",
    }


def _worker(directory):
    modules, sources = _verify_installation()
    _write(
        directory / "installation.json",
        {"akshare_version": "1.20.2", "sources": sources, "protocol_sha256": _hash(PROTOCOL)},
    )
    deadline = time.monotonic() + TOTAL_SECONDS
    outcomes = []
    for op in OPERATIONS:
        item_dir = directory / op["name"]
        item_dir.mkdir()
        module = modules[op["module"]]
        proxy = CaptureGet(op, item_dir, deadline)
        original = module.requests
        result = {"operation": op["name"], "status": "failed", "started_at": _now()}
        try:
            module.requests = proxy
            frame = getattr(module, op["function"])(**op["kwargs"])
            if proxy.calls != 1:
                raise ValueError("expected exactly one package GET")
            result["table"] = _save_table(frame, item_dir)
            result["status"] = "downloaded_and_package_parsed"
        except Exception as exc:
            result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            module.requests = original
            result.update(completed_at=_now(), package_get_calls=proxy.calls)
            _write(item_dir / "result.json", result)
        outcomes.append(result)
    return all(item["status"] == "downloaded_and_package_parsed" for item in outcomes)


def run_probe(output):
    output = Path(output).resolve()
    output.mkdir(parents=False, exist_ok=False)
    manifest = {
        "status": "failed",
        "started_at": _now(),
        "protocol_sha256": _hash(PROTOCOL),
        "probe_sha256": _hash(Path(__file__)),
        "records": [],
        "point_in_time_status": "unverified",
        "scope_note": "000001/year2018 holdings plus announcement page1/1000; target 2018Q1 is for later manual review only",
        "limitations": "No assertion of 2018Q1 match, complete holdings, full announcement coverage, original report version, or historical availability",
    }
    _write(output / "manifest.json", manifest)
    try:
        with (output / "worker.log").open("xb") as log:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--output",
                    str(output),
                    "--worker",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=TOTAL_SECONDS,
                check=False,
            )
        manifest["worker_exit_code"] = completed.returncode
    except Exception as exc:
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
    worker_error = output / "worker-error.json"
    if worker_error.exists():
        manifest["worker_error"] = json.loads(worker_error.read_text(encoding="utf-8"))
    for op in OPERATIONS:
        item_dir = output / op["name"]
        result_path, response_path = item_dir / "result.json", item_dir / "response.json"
        result = (
            json.loads(result_path.read_text())
            if result_path.exists()
            else {
                "operation": op["name"],
                "status": "failed",
                "error": {
                    "type": "IncompleteWorker",
                    "message": "worker did not finish this operation",
                },
            }
        )
        if response_path.exists():
            response = json.loads(response_path.read_text())
            if response["completed_at"] is None:
                raw = item_dir / "response.bin"
                response.update(
                    status="failed",
                    completed_at=_now(),
                    body_complete=False,
                    bytes=raw.stat().st_size if raw.exists() else 0,
                    sha256=_hash(raw) if raw.exists() else None,
                    error={
                        "type": "InterruptedCapture",
                        "message": "worker ended before capture finalization",
                    },
                )
                _write(response_path, response)
            result["response"] = response
        manifest["records"].append(result)
    if manifest.get("worker_exit_code") == 0 and all(
        row["status"] == "downloaded_and_package_parsed" for row in manifest["records"]
    ):
        manifest["status"] = "downloaded_and_package_parsed"
    elif any(
        row.get("response", {}).get("bytes", 0) > 0 or "table" in row for row in manifest["records"]
    ):
        manifest["status"] = "partial"
    manifest["completed_at"] = _now()
    _write(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Fixed, isolated AKShare source feasibility probe")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            return 0 if _worker(args.output) else 1
        except Exception as exc:
            _write(
                args.output / "worker-error.json",
                {"type": type(exc).__name__, "message": str(exc), "at": _now()},
            )
            return 1
    result = run_probe(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["status"] == "downloaded_and_package_parsed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
