# 功能概述：为连续配对模拟研究创建专属 SQLite，冻结两臂初始资金和协议声明。
# 主要职责：initialize 在一个事务内建立标记、PaperStore 兼容表和两个账户；inspect
# 以只读一致视图核对数据库标记、冻结身份、账户策略及两臂初始资金。
# 代码库关系：复用 PairedProtocol 和 PaperStore 账户状态格式；本阶段不创建订单。
# 输入输出与副作用：initialize 仅独占创建新文件或核验已存在的专库；事务失败保留
# 未初始化文件以供调查。文件会 fsync，目录项的断电持久性尚未验证。
# 路径祖先须由调用方控制，外部替换仅尽力检测；
# 协议身份为调用者声明，execution_authorized 始终为 false。
# 通用载体 v3 的两臂本金取自冻结 initial_cash，其他协议使用基金预算之和。

import json
import os
import sqlite3
from contextlib import closing
from decimal import Decimal, localcontext
from pathlib import Path

from .paired_portfolio_protocol import PairedProtocol, _digest

_KIND = "paired-portfolio-v1"
_ARMS = ("candidate", "baseline")


class PairedStoreUnavailable(ValueError):
    """已有文件尚不可核验；并发创建结束后可重试或检查未知文件。"""


def _identity(protocol, protocol_event_id, protocol_event_sha256):
    content = PairedProtocol.model_validate(protocol).model_dump(mode="json")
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
    return dict(
        protocol=content,
        protocol_event_id=protocol_event_id,
        protocol_event_sha256=protocol_event_sha256,
    )


def _states(identity):
    budgets = [Decimal(f["initial_budget"]) for f in identity["protocol"]["funds"].values()]
    precision = max(
        28, sum(len(x.as_tuple().digits) + abs(x.as_tuple().exponent) for x in budgets) + 5
    )
    with localcontext() as context:
        context.prec = precision
        total = (
            str(Decimal(identity["protocol"]["initial_cash"]))
            if identity["protocol"].get("schema_version") == "generic_paired_carrier_v3"
            else str(sum(budgets, Decimal(0)))
        )
    ident = _digest(identity)
    result = []
    for arm in _ARMS:
        account_id = f"paired-{ident}-{arm}"
        policy = dict(
            kind="paired",
            arm=arm,
            identity_sha256=ident,
            protocol_event_id=identity["protocol_event_id"],
            protocol_event_sha256=identity["protocol_event_sha256"],
            funds=identity["protocol"]["funds"],
        )
        result.append(
            dict(
                account_id=account_id,
                name=account_id,
                initial_cash=total,
                cash=total,
                policy=policy,
                orders=[],
                lots=[],
                fees_paid="0",
                equity_curve=[],
            )
        )
    return result


def _inspect(db, expected=None):
    try:
        marker = dict(db.execute("SELECT key,value FROM paired_meta").fetchall())
        if marker.get("kind") != _KIND or set(marker) != {"kind", "identity", "identity_sha256"}:
            raise ValueError("dedicated paired database required")
        identity = json.loads(marker["identity"])
        if _identity(**identity) != identity:
            raise ValueError("paired identity invalid")
        if marker["identity_sha256"] != _digest(identity):
            raise ValueError("paired identity invalid")
        if expected is not None and identity != expected:
            raise ValueError("paired identity conflict")
        expected_states = _states(identity)
        rows = db.execute("SELECT id,state FROM accounts ORDER BY id").fetchall()
        if len(rows) != 2:
            raise ValueError("paired accounts invalid")
        actual = {key: json.loads(value) for key, value in rows}
        for initial in expected_states:
            state = actual.get(initial["account_id"])
            if not isinstance(state, dict) or any(
                state.get(k) != initial[k] for k in ("account_id", "name", "initial_cash", "policy")
            ):
                raise ValueError("paired account identity invalid")
        db.execute("SELECT account,request,payload,order_id FROM requests LIMIT 0")
        return dict(
            identity=identity,
            identity_sha256=marker["identity_sha256"],
            accounts=actual,
            identity_status="caller_declared_unverified",
            execution_authorized=False,
        )
    except (sqlite3.Error, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid paired database") from exc


def inspect(path):
    """只读核对专库的标记、冻结身份与账户，不创建文件。"""
    try:
        uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            db.execute("BEGIN")
            result = _inspect(db)
            db.commit()
            return result
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("existing paired database required") from exc


def _build_image(identity, initialization_id=None):
    """在内存中构造完整专库镜像，可附带初始化标识。"""
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        if not hasattr(db, "serialize"):
            raise ValueError("SQLite serialization unavailable")
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE paired_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE accounts (id TEXT PRIMARY KEY, state TEXT NOT NULL)")
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT, PRIMARY KEY(account, request))"
        )
        if initialization_id is not None:
            db.execute("CREATE TABLE paired_initialization (id TEXT PRIMARY KEY)")
            db.execute("INSERT INTO paired_initialization VALUES (?)", (initialization_id,))
        for state in _states(identity):
            db.execute(
                "INSERT INTO accounts VALUES (?, ?)", (state["account_id"], json.dumps(state))
            )
        db.executemany(
            "INSERT INTO paired_meta VALUES (?, ?)",
            [
                ("kind", _KIND),
                ("identity", json.dumps(identity, sort_keys=True)),
                ("identity_sha256", _digest(identity)),
            ],
        )
        result = _inspect(db, identity)
        db.commit()
        image = db.serialize()
    return image, result


def initialize(path, *, protocol, protocol_event_id, protocol_event_sha256):
    """独占创建专库并在一个事务内初始化；相同身份只读复用。"""
    identity = _identity(protocol, protocol_event_id, protocol_event_sha256)
    path = Path(path)
    if path.is_symlink():
        raise ValueError("paired path cannot be a symlink")
    if path.exists():
        try:
            uri = path.resolve(strict=True).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
                db.execute("BEGIN")
                try:
                    result = _inspect(db, identity)
                except ValueError as exc:
                    if str(exc) == "paired identity conflict":
                        raise
                    raise PairedStoreUnavailable(
                        "existing file unavailable or initialization incomplete; retry after completion or inspect"
                    ) from exc
                db.commit()
                return dict(result, created=False)
        except (OSError, sqlite3.Error) as exc:
            raise ValueError("existing paired database required") from exc
    image, result = _build_image(identity)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise PairedStoreUnavailable("paired path appeared during initialization; retry") from exc
    try:
        expected = os.fstat(fd)

        def check():
            current = os.lstat(path)
            if os.path.islink(path) or (current.st_dev, current.st_ino) != (
                expected.st_dev,
                expected.st_ino,
            ):
                raise ValueError("paired path identity changed")

        check()
        remaining = memoryview(image)
        while remaining:
            written = os.write(fd, remaining)
            if written <= 0:
                raise OSError("incomplete paired database write")
            remaining = remaining[written:]
        os.fsync(fd)
        check()
    finally:
        os.close(fd)
    return dict(result, created=True)
