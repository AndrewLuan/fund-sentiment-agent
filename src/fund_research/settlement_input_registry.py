"""登记和核验未来结算可使用的净值输入字节，不修改历史 Outcome。

register_settlement_input 接收不可变 CSV bytes，在 Ledger 锁内复用净值解析器、内容寻址、
目录同步与账本追加；同时保存解析器及其行情校验依赖源码，记录运行环境和字节持久化
完成时点。同内容与同环境重试复用登记；损坏、时钟回退和不完整 JSONL 均拒绝。
read_settlement_input 复核登记和全部内容寻址文件，返回原始 CSV 与源码 bytes。
登记只证明本地候选输入曾被保存；后续结算须显式绑定登记，才可说明实际采用的输入。
上游真实性、来源发布时间及磁盘源码与已加载函数是否等价均未知；目录及祖先由调用方控制。
返回前重新核验登记、文件和目录；绕过共享锁的并发写入仍不能原子排除。
"""

import hashlib
import os
import platform
import re
import stat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import experiment, nav_snapshot_csv, trusted_model_bytes
from . import ledger as ledger_module
from . import paired_portfolio_protocol as directories
from .paper import _instant

_EVENTS = "settlement_input_registrations"
_ARTIFACTS = "settlement-input-artifacts"
_SOURCE_MODULES = {
    "nav_snapshot_csv.py": nav_snapshot_csv,
    "ledger.py": ledger_module,
    "experiment.py": experiment,
}
_HASH = re.compile(r"[0-9a-f]{64}\Z")


def _source_material():
    """保存磁盘源码和运行环境；源码与被加载代码的对应关系保持未知。"""
    if (
        nav_snapshot_csv.validate_history is not ledger_module.validate_history
        or ledger_module._date_column is not experiment._date_column
    ):
        raise ValueError("parser dependency binding changed")
    sources = {name: Path(module.__file__).read_bytes() for name, module in _SOURCE_MODULES.items()}
    identity = dict(
        parser_id=nav_snapshot_csv.PARSER_ID,
        source_sha256={name: hashlib.sha256(raw).hexdigest() for name, raw in sources.items()},
        pandas_version=pd.__version__,
        numpy_version=np.__version__,
        python_version=platform.python_version(),
        runtime_source_equivalence="unknown",
    )
    return sources, identity


def _artifact_root(ledger, *, create):
    path = ledger.root / _ARTIFACTS
    if create:
        path.mkdir(exist_ok=True)
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("settlement artifact directory must be a real directory")
    return SimpleNamespace(root=path)


def _sync_records(ledger, check_root):
    """重新同步可见登记，禁止无换行尾行及文件替换。"""
    path = ledger.root / f"{_EVENTS}.jsonl"
    try:
        before_path = os.lstat(path)
    except FileNotFoundError:
        directories._sync_ledger_directory(ledger)
        check_root()
        return
    if not stat.S_ISREG(before_path.st_mode):
        raise ValueError("settlement registry must be a regular file")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        before = os.fstat(fd)
        os.fsync(fd)
        if before.st_size:
            os.lseek(fd, -1, os.SEEK_END)
            if os.read(fd, 1) != b"\n":
                raise ValueError("incomplete settlement registry line")
        after, current = os.fstat(fd), os.lstat(path)

        def identity(item):
            return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns

        if not identity(before_path) == identity(before) == identity(after) == identity(current):
            raise ValueError("settlement registry file changed")
    finally:
        os.close(fd)
    directories._sync_ledger_directory(ledger)
    check_root()


def _events(ledger, now, *, prospective=None):
    """核对事件结构、身份、完整哈希和时间顺序。"""
    events = ledger._read(_EVENTS)
    if prospective is not None:
        events.append(prospective)
    seen, last = set(), None
    names = set(_SOURCE_MODULES)
    for event in events:
        try:
            if not isinstance(event, dict) or set(event) != {
                "registration_id",
                "identity",
                "input_persisted_at",
                "event_sha256",
            }:
                raise ValueError("invalid settlement input event")
            identity = event["identity"]
            if not isinstance(identity, dict) or set(identity) != {
                "snapshot_sha256",
                "parser_id",
                "source_sha256",
                "pandas_version",
                "numpy_version",
                "python_version",
                "runtime_source_equivalence",
                "fund_codes",
                "source_authentication",
                "usage_status",
                "numeric_precision",
            }:
                raise ValueError("invalid settlement input identity")
            for field in ("snapshot_sha256",):
                if not isinstance(identity[field], str) or _HASH.fullmatch(identity[field]) is None:
                    raise ValueError("invalid settlement input hash")
            for field in ("source_sha256",):
                values = identity[field]
                if (
                    not isinstance(values, dict)
                    or set(values) != names
                    or any(
                        not isinstance(value, str) or _HASH.fullmatch(value) is None
                        for value in values.values()
                    )
                ):
                    raise ValueError("invalid parser source identities")
            for field in ("parser_id", "pandas_version", "numpy_version", "python_version"):
                if not isinstance(identity[field], str) or not identity[field].strip():
                    raise ValueError("invalid parser environment")
            funds = identity["fund_codes"]
            if (
                not isinstance(funds, list)
                or not funds
                or any(
                    not isinstance(code, str) or re.fullmatch(r"[0-9]{6}", code) is None
                    for code in funds
                )
                or sorted(set(funds)) != funds
                or identity["runtime_source_equivalence"] != "unknown"
                or identity["source_authentication"] != "unknown"
                or identity["usage_status"] != "candidate_not_bound_to_outcome"
                or identity["numeric_precision"] != "pandas_integer_or_float64_not_decimal_exact"
            ):
                raise ValueError("invalid settlement input scope")
            registration_id = event["registration_id"]
            moment = _instant(event["input_persisted_at"])
            if (
                registration_id != directories._digest(identity)
                or registration_id in seen
                or event["event_sha256"]
                != directories._digest(
                    {key: value for key, value in event.items() if key != "event_sha256"}
                )
                or moment > now
                or (last is not None and moment < last)
            ):
                raise ValueError("invalid settlement input registration")
            seen.add(registration_id)
            last = moment
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid settlement input event") from exc
    return events


def _sync_artifact(artifacts, digest):
    """同步并读取当前内容寻址文件；读取值与名称哈希一致才返回。"""
    path = artifacts.root / f"{digest}.bin"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("settlement artifact must be a regular file")
        os.fsync(fd)
        raw = bytearray()
        while chunk := os.read(fd, 1024 * 1024):
            raw.extend(chunk)
        after, current = os.fstat(fd), os.lstat(path)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
            current.st_dev,
            current.st_ino,
            current.st_size,
            current.st_mtime_ns,
        ):
            raise ValueError("settlement artifact changed")
    finally:
        os.close(fd)
    data = bytes(raw)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("settlement artifact sha256 mismatch")
    return data


def _read_artifacts(artifacts, identity):
    raw = _sync_artifact(artifacts, identity["snapshot_sha256"])
    sources = {
        name: _sync_artifact(artifacts, digest)
        for name, digest in identity["source_sha256"].items()
    }
    directories._sync_ledger_directory(artifacts)
    return raw, sources


def register_settlement_input(ledger, payload):
    """登记同一 CSV 字节和当前解析依赖；失败后可在同步核验下幂等重试。"""
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("nonempty immutable CSV bytes required")
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe file opening unavailable")
    with ledger.lock, directories._pinned_root(ledger) as check_ledger:
        _sync_records(ledger, check_ledger)
        started = _instant(ledger.clock())
        existing = _events(ledger, started)
        sources, environment = _source_material()
        parsed = nav_snapshot_csv.parse_nav_snapshot_csv(payload, now=started)
        if parsed["history"].empty:
            raise ValueError("nonempty settlement history required")
        funds = sorted(set(parsed["history"].fund_code))
        if any(re.fullmatch(r"[0-9]{6}", code) is None for code in funds):
            raise ValueError("six-digit ASCII funds required")
        if (
            parsed["parser_id"] != environment["parser_id"]
            or parsed["pandas_version"] != environment["pandas_version"]
        ):
            raise ValueError("parser environment changed during parsing")
        identity = dict(
            snapshot_sha256=parsed["snapshot_sha256"],
            **environment,
            fund_codes=funds,
            source_authentication="unknown",
            usage_status="candidate_not_bound_to_outcome",
            numeric_precision=parsed["numeric_precision"],
        )
        registration_id = directories._digest(identity)
        artifacts = _artifact_root(ledger, create=True)
        with directories._pinned_root(artifacts) as check_artifacts:
            prior = next(
                (event for event in existing if event["registration_id"] == registration_id), None
            )
            if prior is None:
                for raw in (payload, *sources.values()):
                    trusted_model_bytes.put_bytes(artifacts.root, raw)
            restored, restored_sources = _read_artifacts(artifacts, identity)
            if restored != payload or restored_sources != sources:
                raise ValueError("settlement artifact content mismatch")
            check_ledger()
            check_artifacts()
            finished = _instant(ledger.clock())
            if finished < started:
                raise ValueError("clock moved backwards during settlement input registration")
            if _source_material() != (sources, environment):
                raise ValueError("parser dependencies changed during registration")
            if prior is None:
                event = dict(
                    registration_id=registration_id,
                    identity=identity,
                    input_persisted_at=finished.isoformat(),
                )
                event["event_sha256"] = directories._digest(event)
                _events(ledger, finished, prospective=event)
                ledger._append(_EVENTS, event)
            else:
                event = prior
            _sync_records(ledger, check_ledger)
            check_artifacts()
            after = _instant(ledger.clock())
            if after < finished:
                raise ValueError("clock moved backwards after settlement input registration")
            events = _events(ledger, after)
            observed = next(
                (item for item in events if item["registration_id"] == registration_id), None
            )
            if observed != event or (prior is None and events[-1] != event):
                raise ValueError("settlement input registration changed")
            restored, restored_sources = _read_artifacts(artifacts, identity)
            if restored != payload or restored_sources != sources:
                raise ValueError("settlement artifact content mismatch")
            check_ledger()
            check_artifacts()
            if _source_material() != (sources, environment):
                raise ValueError("parser dependencies changed during registration")
            if _instant(ledger.clock()) < after:
                raise ValueError("clock moved backwards after settlement input verification")
            return dict(registration=event, created=prior is None)


def read_settlement_input(ledger, registration_id):
    """返回已登记的原始 CSV 与源码字节；不重新解释历史解析结果。"""
    if not isinstance(registration_id, str) or _HASH.fullmatch(registration_id) is None:
        raise ValueError("invalid settlement input registration identity")
    with ledger.lock, directories._pinned_root(ledger) as check_ledger:
        _sync_records(ledger, check_ledger)
        now = _instant(ledger.clock())
        events = _events(ledger, now)
        event = next((item for item in events if item["registration_id"] == registration_id), None)
        if event is None:
            raise ValueError("settlement input registration not found")
        artifacts = _artifact_root(ledger, create=False)
        with directories._pinned_root(artifacts) as check_artifacts:
            raw, sources = _read_artifacts(artifacts, event["identity"])
            check_ledger()
            check_artifacts()
            if _instant(ledger.clock()) < now:
                raise ValueError("clock moved backwards during settlement input read")
            return dict(registration=event, snapshot_bytes=raw, parser_source_bytes=sources)
