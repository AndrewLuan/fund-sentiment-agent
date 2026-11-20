"""原子初始化两个独立的暂定前向比较模拟账户。

initialize 接收 ProvisionalComparisonPolicy、调用方声明的协议事件身份和时钟；
复用 paired_store 的账户布局及 PaperStore 的 SQLite 表结构，按配置基金的预算之和
分别创建 baseline 与 candidate，账户策略使用 kind=paired，与主策略账户分离。
完整数据库镜像先在内存事务中创建，再写入同目录临时文件并以原子链接发布；已有
同身份文件可重复使用，不同身份、非专库及符号链接报错。写后观察在文件和目录
同步后独立记录，跨开始时间的恢复使用实际观察时间并标记迟到。

inspect 只读核对数据库标记、完整协议、账户静态身份和写后观察，不创建数据库；
它使用不跟随符号链接的文件描述符，并在读取前后核对路径的设备号与 inode；
initialize 在同步、事务和最终读取之间继续核对同一文件身份。
账户和请求表复用前向周期的结构、主键、触发器及请求与订单双向一致性检查。
初始化记录和协议事件身份由调用方声明，账本关联及未来订单执行由后续入口核验。
按协议 schema 分派原 v1 身份或无旧模型依赖的通用 v2 载体；两者使用不同的库标记，
原 v1 策略序列化、身份哈希及账户 ID 保持不变。
通用 v3 使用独立库标记，并以冻结本金初始化两臂，保留现金余数。
paired_valuation_batches 预留按基金记录净值日期、观察时间、版本与哈希及共同可用
掩码；后续刷新入口验证与写入，两臂完整行情一致后才生成可比较权益。
该模块不获取行情、下单、使用真实资金或修改主账户；调用方控制存储路径及其祖先。
"""

import json
import os
import sqlite3
import stat
import tempfile
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from . import paired_portfolio_protocol as directories
from . import paired_store
from .bosera_discovery import _invalid_constant, _unique_object
from .forward_cycle_registry import _validate_requests_orders
from .paired_portfolio_protocol import _digest
from .paper import PaperStore, _instant
from .provisional_comparison_policy import ProvisionalComparisonPolicy
from .sentiment_timing_score import _account_state, _validate_accounts_schema

_KIND = "provisional-paired-portfolio-v1"
_KIND_V2 = "generic-paired-portfolio-v2"
_KIND_V3 = "generic-paired-portfolio-v3"


def _read_json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def _identity(protocol, protocol_event_id, protocol_event_sha256):
    version = (
        protocol.get("schema_version")
        if isinstance(protocol, dict)
        else getattr(protocol, "schema_version", None)
    )
    if version in ("generic_paired_carrier_v2", "generic_paired_carrier_v3"):
        from .generic_paired_carrier_policy import parse_generic_policy

        content = parse_generic_policy(protocol).model_dump(mode="json")
    else:
        content = ProvisionalComparisonPolicy.model_validate(protocol).model_dump(mode="json")
    if (
        not isinstance(protocol_event_id, str)
        or not protocol_event_id.strip()
        or protocol_event_id != protocol_event_id.strip()
    ):
        raise ValueError("protocol event identity required")
    if (
        not isinstance(protocol_event_sha256, str)
        or len(protocol_event_sha256) != 64
        or any(c not in "0123456789abcdef" for c in protocol_event_sha256)
    ):
        raise ValueError("invalid protocol event sha256")
    return {
        "protocol": content,
        "protocol_event_id": protocol_event_id,
        "protocol_event_sha256": protocol_event_sha256,
    }


def _kind(identity):
    """根据规范协议版本选择独立库标记。"""
    version = identity["protocol"].get("schema_version")
    return {"generic_paired_carrier_v2": _KIND_V2, "generic_paired_carrier_v3": _KIND_V3}.get(
        version, _KIND
    )


def _inspect_db(db, *, expected=None, now=None):
    """核验专库标记、账户身份、开始时间与最多一条实际观察记录。"""
    try:
        rows = db.execute("SELECT key, value FROM paired_meta").fetchall()
        marker = dict(rows)
        if len(rows) != 3 or set(marker) != {"kind", "identity", "identity_sha256"}:
            raise ValueError("dedicated provisional paired database required")
        identity = _read_json(marker["identity"])
        if _identity(**identity) != identity or marker["kind"] != _kind(identity):
            raise ValueError("provisional paired identity invalid")
        if marker["identity_sha256"] != _digest(identity):
            raise ValueError("provisional paired identity invalid")
        if expected is not None and identity != expected:
            raise ValueError("provisional paired identity conflict")
        expected_states = paired_store._states(identity)
        _validate_accounts_schema(db)
        account_rows = db.execute("SELECT id, state FROM accounts ORDER BY id").fetchall()
        if len(account_rows) != 2:
            raise ValueError("provisional paired accounts invalid")
        accounts = {key: _account_state(value) for key, value in account_rows}
        for initial in expected_states:
            state = accounts.get(initial["account_id"])
            if not isinstance(state, dict) or any(
                state.get(key) != initial[key]
                for key in ("account_id", "name", "initial_cash", "policy")
            ):
                raise ValueError("provisional paired account identity invalid")
        _validate_requests_orders(db, PaperStore, sorted(accounts))
        db.execute("SELECT batch_id, payload FROM paired_valuation_batches LIMIT 0")
        initial = db.execute("SELECT nonce, started_at FROM paired_initialization").fetchall()
        if len(initial) != 1 or uuid.UUID(initial[0][0]).hex != initial[0][0]:
            raise ValueError("provisional initialization identity invalid")
        nonce, started = initial[0]
        started_at = _instant(started)
        if started_at >= _instant(identity["protocol"]["start_at"]):
            raise ValueError("provisional initialization began after start")
        observations = db.execute(
            "SELECT payload FROM paired_initialization_observations"
        ).fetchall()
        if len(observations) > 1:
            raise ValueError("duplicate provisional initialization observation")
        observation = _read_json(observations[0][0]) if observations else None
        if observation is not None:
            if set(observation) != {
                "nonce",
                "identity_sha256",
                "started_at",
                "observed_at",
                "sha256",
            }:
                raise ValueError("provisional initialization observation invalid")
            observed_at = _instant(observation["observed_at"])
            if (
                observation["nonce"] != nonce
                or observation["identity_sha256"] != marker["identity_sha256"]
                or _instant(observation["started_at"]) != started_at
                or observation["sha256"]
                != _digest({key: value for key, value in observation.items() if key != "sha256"})
                or observed_at < started_at
                or (now is not None and observed_at > now)
            ):
                raise ValueError("provisional initialization observation invalid")
        if now is not None and started_at > now:
            raise ValueError("provisional initialization time is in the future")
        return {
            "identity": identity,
            "identity_sha256": marker["identity_sha256"],
            "accounts": accounts,
            "initialization_id": nonce,
            "started_at": started_at.isoformat(),
            "observation": observation,
            "timing_status": "unknown"
            if observation is None
            else "before_start"
            if _instant(observation["observed_at"]) < _instant(identity["protocol"]["start_at"])
            else "after_start",
            "identity_authentication": "caller_declared",
            "account_scope": "provisional_paired_simulation",
            "formal_model_authorization": False,
        }
    except (sqlite3.Error, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid provisional paired database") from exc


def _image(identity, started_at):
    """在内存中的单一事务内构造完整双账户数据库镜像。"""
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        if not hasattr(db, "serialize"):
            raise ValueError("SQLite serialization unavailable")
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE paired_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE accounts (id TEXT PRIMARY KEY, state TEXT NOT NULL)")
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT, "
            "PRIMARY KEY(account, request))"
        )
        db.execute(
            "CREATE TABLE paired_initialization (nonce TEXT PRIMARY KEY, started_at TEXT NOT NULL)"
        )
        db.execute("CREATE TABLE paired_initialization_observations (payload TEXT NOT NULL)")
        db.execute(
            "CREATE TABLE paired_valuation_batches (batch_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        db.executemany(
            "INSERT INTO paired_meta VALUES (?, ?)",
            [
                ("kind", _kind(identity)),
                ("identity", json.dumps(identity, sort_keys=True)),
                ("identity_sha256", _digest(identity)),
            ],
        )
        db.executemany(
            "INSERT INTO accounts VALUES (?, ?)",
            [(state["account_id"], json.dumps(state)) for state in paired_store._states(identity)],
        )
        db.execute(
            "INSERT INTO paired_initialization VALUES (?, ?)", (uuid.uuid4().hex, started_at)
        )
        _inspect_db(db, expected=identity)
        db.commit()
        return db.serialize()


def _sync_file_and_directory(path):
    """同步现有数据库与父目录，并核对文件身份。"""
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe file opening unavailable")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        before = os.fstat(fd)
        os.fsync(fd)
        after = os.fstat(fd)
        current = os.lstat(path)
        if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino) or (
            after.st_dev,
            after.st_ino,
        ) != (current.st_dev, current.st_ino):
            raise ValueError("provisional paired file identity changed")
        directories._sync_ledger_directory(SimpleNamespace(root=path.parent))
        final = os.lstat(path)
        if (after.st_dev, after.st_ino) != (final.st_dev, final.st_ino):
            raise ValueError("provisional paired file identity changed")
        return after.st_dev, after.st_ino
    finally:
        os.close(fd)


def inspect(path, *, clock=None):
    """只读读取已有专库；时序状态基于已保存的本机观察。"""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("provisional paired path cannot be a symlink")
    now = _instant((clock or (lambda: datetime.now(timezone.utc)))())
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe file opening unavailable")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            initial = os.fstat(fd)
            if not stat.S_ISREG(initial.st_mode):
                raise ValueError("provisional paired path must be a regular file")
            identity = (initial.st_dev, initial.st_ino)

            def check_identity():
                descriptor, current = os.fstat(fd), os.lstat(path)
                if (
                    not stat.S_ISREG(current.st_mode)
                    or (descriptor.st_dev, descriptor.st_ino) != identity
                    or (current.st_dev, current.st_ino) != identity
                ):
                    raise ValueError("provisional paired file identity changed")

            check_identity()
            uri = path.resolve(strict=True).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
                db.execute("BEGIN")
                check_identity()
                result = _inspect_db(db, now=now)
                check_identity()
                db.commit()
            check_identity()
            return result
        finally:
            os.close(fd)
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("existing provisional paired database required") from exc


def initialize(path, *, protocol, protocol_event_id, protocol_event_sha256, clock=None):
    """原子建立或恢复双账户；写后观察记录实际恢复时钟。"""
    clock = clock or (lambda: datetime.now(timezone.utc))
    identity = _identity(protocol, protocol_event_id, protocol_event_sha256)
    path = Path(path)
    if path.is_symlink():
        raise ValueError("provisional paired path cannot be a symlink")
    parent = path.parent.resolve(strict=True)
    original_parent = path.parent.stat()

    def check_parent():
        current = path.parent.stat()
        if path.parent.resolve(strict=True) != parent or (
            current.st_dev,
            current.st_ino,
        ) != (original_parent.st_dev, original_parent.st_ino):
            raise ValueError("provisional paired directory identity changed")

    created = False
    if not path.exists():
        started = _instant(clock())
        if started >= _instant(identity["protocol"]["start_at"]):
            raise ValueError("provisional comparison window already started")
        image = _image(identity, started.isoformat())
        fd, temporary = tempfile.mkstemp(prefix=".provisional-paired-", dir=parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(image)
                handle.flush()
                os.fsync(handle.fileno())
            check_parent()
            if _instant(clock()) >= _instant(identity["protocol"]["start_at"]):
                raise ValueError("provisional comparison window already started")
            try:
                os.link(temporary, path, follow_symlinks=False)
                created = True
            except FileExistsError:
                pass
            check_parent()
        finally:
            os.unlink(temporary)
    if path.is_symlink():
        raise ValueError("provisional paired path cannot be a symlink")
    identity_on_disk = _sync_file_and_directory(path)

    def check_file():
        current = os.lstat(path)
        if path.is_symlink() or (current.st_dev, current.st_ino) != identity_on_disk:
            raise ValueError("provisional paired file identity changed")
        check_parent()

    try:
        check_file()
        uri = path.resolve(strict=True).as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None, timeout=10)) as db:
            db.execute("BEGIN IMMEDIATE")
            check_file()
            now = _instant(clock())
            result = _inspect_db(db, expected=identity, now=now)
            if result["observation"] is None:
                expected_accounts = {
                    state["account_id"]: state for state in paired_store._states(identity)
                }
                if (
                    result["accounts"] != expected_accounts
                    or db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] != 0
                    or db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0]
                    != 0
                ):
                    raise ValueError("paired account changed before initialization observation")
                observed = {
                    "nonce": result["initialization_id"],
                    "identity_sha256": result["identity_sha256"],
                    "started_at": result["started_at"],
                    "observed_at": now.isoformat(),
                }
                observed["sha256"] = _digest(observed)
                db.execute(
                    "INSERT INTO paired_initialization_observations VALUES (?)",
                    (json.dumps(observed, sort_keys=True),),
                )
            check_file()
            db.commit()
        check_file()
        if _sync_file_and_directory(path) != identity_on_disk:
            raise ValueError("provisional paired file identity changed")
        check_file()
        inspected = inspect(path, clock=clock)
        check_file()
        if inspected["initialization_id"] != result["initialization_id"]:
            raise ValueError("provisional paired initialization identity changed")
        return {**inspected, "created": created}
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("provisional paired initialization unavailable") from exc
