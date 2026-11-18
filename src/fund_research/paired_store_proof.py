# 功能概述：为新建配对专库记录本地持久化观察及账本回执。
# 主要职责：在周期锁和账本锁内重验 preflight，固定目录并核验专库初始状态。
# 代码库关系：复用 paired_store、paired_preflight 与协议目录同步能力。
# 本地受控目录及可信时钟是证据前提；外部绕锁替换无法原子排除。
# 回执时间是初始化事件同步完成的观察上界；回执自身可在开始后同步。
# 历史库和中断缺回执的库保持未知；此模块始终不授权执行。

import hashlib
import os
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from . import paired_portfolio_protocol as protocol_store
from . import paired_preflight, paired_store
from .paired_portfolio_protocol import _digest
from .paper import _instant

_EVENTS = "paired_store_initializations"
_PROOFS = "paired_store_initialization_proofs"


def _preflight(session, event_id, policy, now):
    result = paired_preflight.replay(session, event_id=event_id, policy=policy)
    if result.get("status") != "verified_historical_preflight":
        raise ValueError("preflight unavailable")
    events = [
        x for x in session.ledger._read(paired_preflight._EVENTS) if x.get("event_id") == event_id
    ]
    proofs = [
        x
        for x in session.ledger._read(paired_preflight._PROOFS)
        if x.get("event_id_ref") == event_id
    ]
    if len(events) != 1 or len(proofs) != 1:
        raise ValueError("preflight identity unavailable")
    event, proof = events[0], proofs[0]
    if _instant(proof["observed_at"]) > now or _instant(result["checked_at"]) < now:
        raise ValueError("preflight time invalid")
    material = event["content"]["material"]["protocol"]
    _, latest = protocol_store._read(session.ledger, _instant(result["checked_at"]))
    current = latest.get(event["content"]["group"])
    if (
        current != material
        or current["timing_verification"] != "prepare_fsync_observed_before_start"
    ):
        raise ValueError("preflight protocol changed")
    return event, proof, current


def _file_snapshot(path, identity):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe file opening unavailable")
    fd = os.open(path, flags)
    try:
        import stat

        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular paired file required")
        raw = bytearray()
        while chunk := os.read(fd, 1024 * 1024):
            raw.extend(chunk)
        after = os.fstat(fd)
        current = os.lstat(path)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) or (after.st_dev, after.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError("paired file changed")
        for suffix in ("-journal", "-wal", "-shm"):
            if Path(str(path) + suffix).exists():
                raise ValueError("paired database sidecar present")
        uri = path.resolve(strict=True).as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            db.execute("BEGIN")
            state = paired_store._inspect(db, identity)
            initialization = db.execute("SELECT id FROM paired_initialization").fetchall()
            if len(initialization) != 1 or len(initialization[0]) != 1:
                raise ValueError("initialization identity invalid")
            nonce = initialization[0][0]
            if not isinstance(nonce, str) or uuid.UUID(nonce).hex != nonce:
                raise ValueError("initialization identity invalid")
            if state["accounts"] != {s["account_id"]: s for s in paired_store._states(identity)}:
                raise ValueError("initial account state changed")
            if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] != 0:
                raise ValueError("initial requests changed")
            db.commit()
        final = os.lstat(path)
        if (final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("paired file changed during inspection")
        return dict(
            initialization_id=nonce,
            device=after.st_dev,
            inode=after.st_ino,
            file_sha256=hashlib.sha256(raw).hexdigest(),
            initial_state_sha256=_digest(state["accounts"]),
        )
    finally:
        os.close(fd)


def _sync_receipt_file(session):
    """同步已有回执文件并固定文件身份，供目录同步后复核。"""
    import stat

    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe file opening unavailable")
    path = session.ledger.root / f"{_PROOFS}.jsonl"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular receipt file required")
        os.fsync(fd)
        after = os.fstat(fd)
        current = os.lstat(path)

        def identity(st):
            return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

        if identity(before) != identity(after) or identity(after) != identity(current):
            raise ValueError("receipt file changed")
        return identity(after)
    finally:
        os.close(fd)


def _certified(session, path, preflight_id, event, proof, protocol, now, *, current=None):
    identity = paired_store._identity(
        protocol["protocol"], protocol["event_id"], protocol["event_sha256"]
    )
    snapshot = _file_snapshot(path, identity) if current is None else current
    directory = path.parent.stat()
    all_rows = session.ledger._read(_EVENTS)
    rows = [r for r in all_rows if r.get("initialization_id") == snapshot["initialization_id"]]
    receipts = session.ledger._read(_PROOFS)
    if len(rows) != 1:
        raise ValueError("initialization event unavailable")
    row = rows[0]
    matched = [r for r in receipts if r.get("event_id_ref") == row.get("event_id")]
    if len(matched) != 1:
        raise ValueError("initialization proof unavailable")
    receipt = matched[0]
    if (
        sum(r.get("event_id") == row.get("event_id") for r in all_rows) != 1
        or sum(r.get("proof_id") == receipt.get("proof_id") for r in receipts) != 1
        or not row.get("event_id")
        or not receipt.get("proof_id")
        or row.get("event_sha256") != _digest({k: v for k, v in row.items() if k != "event_sha256"})
        or receipt.get("proof_sha256")
        != _digest({k: v for k, v in receipt.items() if k != "proof_sha256"})
        or receipt.get("event_sha256_ref") != row["event_sha256"]
        or (
            row.get("snapshot") != snapshot
            if current is None
            else any(
                row.get("snapshot", {}).get(k) != snapshot[k]
                for k in ("device", "inode", "initialization_id")
            )
            or row.get("snapshot", {}).get("initial_state_sha256")
            != _digest({s["account_id"]: s for s in paired_store._states(identity)})
        )
        or row.get("path") != str(path.absolute())
        or row.get("directory_device") != directory.st_dev
        or row.get("directory_inode") != directory.st_ino
        or row.get("preflight_event_id") != preflight_id
        or row.get("preflight_event_sha256") != event["event_sha256"]
        or row.get("preflight_proof_sha256") != proof["proof_sha256"]
        or row.get("protocol_event_id") != protocol["event_id"]
        or row.get("protocol_event_sha256") != protocol["event_sha256"]
        or not _instant(proof["observed_at"])
        <= _instant(row["observed_at"])
        <= _instant(receipt["observed_at"])
        < _instant(protocol["protocol"]["start_at"])
        or _instant(receipt["observed_at"]) > now
    ):
        raise ValueError("initialization proof invalid")
    return row, receipt, snapshot


def _current_snapshot(path, identity):
    """读取一致的当前账户及请求；固定文件与路径身份。"""
    import stat

    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("safe file opening unavailable")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular paired file required")
        if any(Path(str(path) + suffix).exists() for suffix in ("-journal", "-wal", "-shm")):
            raise ValueError("paired database sidecar present")
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        ) as db:
            db.execute("BEGIN")
            state = paired_store._inspect(db, identity)
            rows = db.execute("SELECT id FROM paired_initialization").fetchall()
            if (
                len(rows) != 1
                or not isinstance(rows[0][0], str)
                or uuid.UUID(rows[0][0]).hex != rows[0][0]
            ):
                raise ValueError("initialization identity invalid")
            requests = db.execute(
                "SELECT account, request, payload, order_id FROM requests ORDER BY account, request"
            ).fetchall()
            db.commit()
        after = os.fstat(fd)
        current = os.lstat(path)

        def key(st):
            return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

        if key(before) != key(after) or key(after) != key(current):
            raise ValueError("paired file changed")
        if any(Path(str(path) + suffix).exists() for suffix in ("-journal", "-wal", "-shm")):
            raise ValueError("paired database sidecar present")
        view = dict(accounts=state["accounts"], requests=requests)
        return dict(
            device=after.st_dev,
            inode=after.st_ino,
            initialization_id=rows[0][0],
            view=view,
            view_sha256=_digest(view),
        )
    finally:
        os.close(fd)


def replay_verified(session, path, *, preflight_event_id, policy):
    """只读重放初始化事件和账户身份；视图哈希只描述内容一致性，操作正确性与来源认证需独立核验。"""
    path = Path(path).absolute()
    parent = SimpleNamespace(root=path.parent)
    with (
        session.lock,
        session.ledger.lock,
        protocol_store._pinned_root(session.ledger) as check_ledger,
        protocol_store._pinned_root(parent) as check_parent,
    ):
        started = _instant(session.clock())
        event, proof, protocol = _preflight(session, preflight_event_id, policy, started)
        identity = paired_store._identity(
            protocol["protocol"], protocol["event_id"], protocol["event_sha256"]
        )
        current = _current_snapshot(path, identity)
        row, receipt, _ = _certified(
            session, path, preflight_event_id, event, proof, protocol, started, current=current
        )
        again = _current_snapshot(path, identity)
        final = _instant(session.clock())
        if (
            final < started
            or current != again
            or _preflight(session, preflight_event_id, policy, final) != (event, proof, protocol)
        ):
            raise ValueError("replay dependencies changed")
        if _certified(
            session, path, preflight_event_id, event, proof, protocol, final, current=again
        )[:2] != (row, receipt):
            raise ValueError("initialization proof changed")
        check_ledger()
        check_parent()
        return dict(
            initialization_status="unknown",
            initialization_event_time_status="receipt_recorded",
            receipt_durability_status="unknown",
            current_identity_status="matched_declared_protocol_identity",
            current_view=current["view"],
            current_view_sha256=current["view_sha256"],
            observed_at=final.isoformat(),
            execution_authorized=False,
        )


def initialize_verified(session, path, *, preflight_event_id, policy):
    """证明新库在本机受控目录中的持久化观察；恢复仅接受完整既有证明。"""
    path = Path(path).absolute()
    parent = SimpleNamespace(root=path.parent)
    with (
        session.lock,
        session.ledger.lock,
        protocol_store._pinned_root(session.ledger) as check_ledger,
        protocol_store._pinned_root(parent) as check_parent,
    ):
        start = _instant(session.clock())
        event, preproof, protocol = _preflight(session, preflight_event_id, policy, start)
        checked = _instant(session.clock())
        if checked < start:
            raise ValueError("clock moved backwards")
        check_ledger()
        check_parent()
        if path.exists() or path.is_symlink():
            _certified(session, path, preflight_event_id, event, preproof, protocol, checked)
            receipt_path = session.ledger.root / f"{_PROOFS}.jsonl"
            receipt_identity = _sync_receipt_file(session)
            protocol_store._sync_ledger_directory(session.ledger)
            receipt_stat = os.lstat(receipt_path)
            if (
                receipt_stat.st_dev,
                receipt_stat.st_ino,
                receipt_stat.st_size,
                receipt_stat.st_mtime_ns,
            ) != receipt_identity:
                raise ValueError("receipt file changed")
            check_ledger()
            check_parent()
            row, receipt, snapshot = _certified(
                session, path, preflight_event_id, event, preproof, protocol, checked
            )
            again = _preflight(session, preflight_event_id, policy, checked)
            final = _instant(session.clock())
            check_ledger()
            check_parent()
            if (
                again != (event, preproof, protocol)
                or final < checked
                or _file_snapshot(
                    path,
                    paired_store._identity(
                        protocol["protocol"], protocol["event_id"], protocol["event_sha256"]
                    ),
                )
                != snapshot
            ):
                raise ValueError("initialization dependencies changed")
            if _certified(session, path, preflight_event_id, event, preproof, protocol, final) != (
                row,
                receipt,
                snapshot,
            ):
                raise ValueError("initialization proof changed")
            check_ledger()
            check_parent()
            return dict(
                created=False,
                status="verified_local_observation",
                execution_authorized=False,
                event=row,
                proof=receipt,
            )
        if checked >= _instant(protocol["protocol"]["start_at"]):
            raise ValueError("initialization must precede start")
        identity = paired_store._identity(
            protocol["protocol"], protocol["event_id"], protocol["event_sha256"]
        )
        image, _ = paired_store._build_image(identity, uuid.uuid4().hex)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        try:
            initial = os.fstat(fd)
            pending = memoryview(image)
            while pending:
                written = os.write(fd, pending)
                if written <= 0:
                    raise OSError("incomplete paired database write")
                pending = pending[written:]
            os.fsync(fd)
            current = os.lstat(path)
            if (current.st_dev, current.st_ino) != (initial.st_dev, initial.st_ino):
                raise ValueError("paired file identity changed")
        finally:
            os.close(fd)
        protocol_store._sync_ledger_directory(parent)
        check_ledger()
        check_parent()
        identity = paired_store._identity(
            protocol["protocol"], protocol["event_id"], protocol["event_sha256"]
        )
        snapshot = _file_snapshot(path, identity)
        if (snapshot["device"], snapshot["inode"]) != (initial.st_dev, initial.st_ino):
            raise ValueError("paired file identity changed")
        observed = _instant(session.clock())
        if not checked <= observed < _instant(protocol["protocol"]["start_at"]):
            raise ValueError("database observation time invalid")
        if _preflight(session, preflight_event_id, policy, observed) != (event, preproof, protocol):
            raise ValueError("preflight changed")
        directory = path.parent.stat()
        row = dict(
            directory_device=directory.st_dev,
            directory_inode=directory.st_ino,
            event_id=uuid.uuid4().hex,
            initialization_id=snapshot["initialization_id"],
            snapshot=snapshot,
            path=str(path),
            preflight_event_id=preflight_event_id,
            preflight_event_sha256=event["event_sha256"],
            preflight_proof_sha256=preproof["proof_sha256"],
            protocol_event_id=protocol["event_id"],
            protocol_event_sha256=protocol["event_sha256"],
            observed_at=observed.isoformat(),
        )
        row["event_sha256"] = _digest(row)
        check_ledger()
        check_parent()
        session.ledger._append(_EVENTS, row)
        protocol_store._sync_ledger_directory(session.ledger)
        check_ledger()
        check_parent()
        proof_time = _instant(session.clock())
        if not observed <= proof_time < _instant(protocol["protocol"]["start_at"]):
            raise ValueError("event observation time invalid")
        receipt = dict(
            proof_id=uuid.uuid4().hex,
            event_id_ref=row["event_id"],
            event_sha256_ref=row["event_sha256"],
            observed_at=proof_time.isoformat(),
        )
        receipt["proof_sha256"] = _digest(receipt)
        session.ledger._append(_PROOFS, receipt)
        protocol_store._sync_ledger_directory(session.ledger)
        check_ledger()
        check_parent()
        final = _instant(session.clock())
        if final < proof_time or _preflight(session, preflight_event_id, policy, final) != (
            event,
            preproof,
            protocol,
        ):
            raise ValueError("initialization dependencies changed")
        _certified(session, path, preflight_event_id, event, preproof, protocol, final)
        check_ledger()
        check_parent()
        return dict(
            created=True,
            status="verified_local_observation",
            execution_authorized=False,
            event=row,
            proof=receipt,
        )
