# 功能概述：为已取得的净值快照追加版本与本地持久化观察。
# 主要职责：record_snapshot 固定快照并登记版本；recover_incomplete_snapshot
# 在持锁同步后，为唯一无回执的尾部事件追加弃用终态，不回写原事件。
# 代码库关系：复用 Ledger、行情校验与目录同步能力；由逐基金交接调用，不调用行情接口。
# 账本完整行、时钟和受控目录是本地观察前提；来源真实性与原始 HTTP 内容未知。

import hashlib
import os
import stat
import uuid
from datetime import datetime
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from . import paired_portfolio_protocol as directories
from .ledger import validate_history
from .paper import _instant

_EVENTS = "versioned_nav_observations"
_RECEIPTS = "versioned_nav_receipts"
_ABORTS = "versioned_nav_aborts"


def _hash(value):
    return directories._digest(value)


def _sync_ledgers(ledger, check_ledger):
    """同步所有文件和目录，拒绝半截行或文件身份变化。调用者持锁。"""
    for name in (_EVENTS, _RECEIPTS, _ABORTS):
        path = ledger.root / f"{name}.jsonl"
        try:
            os.lstat(path)
        except FileNotFoundError:
            continue
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            original = os.fstat(fd)
            if not stat.S_ISREG(original.st_mode):
                raise ValueError("regular ledger file required")
            os.fsync(fd)
            if original.st_size:
                os.lseek(fd, -1, os.SEEK_END)
                if os.read(fd, 1) != b"\n":
                    raise ValueError("incomplete ledger line")
            current, after = os.lstat(path), os.fstat(fd)

            def identity(s):
                return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

            if identity(original) != identity(after) or identity(after) != identity(current):
                raise ValueError("ledger file changed")
        finally:
            os.close(fd)
    directories._sync_ledger_directory(ledger)
    check_ledger()


def _validate_chain(ledger, *, allow_pending=False):
    events, receipts, aborts = (ledger._read(name) for name in (_EVENTS, _RECEIPTS, _ABORTS))
    for name, records in ((_EVENTS, events), (_RECEIPTS, receipts), (_ABORTS, aborts)):
        if any(not isinstance(record, dict) for record in records):
            raise ValueError(f"invalid {name} record type")

    def timestamp(value):
        if not isinstance(value, str):
            raise ValueError("invalid ledger timestamp")
        return _instant(value)

    by_event, receipt_ids = {}, set()
    for receipt in receipts:
        if (
            receipt.get("receipt_sha256")
            != _hash({k: v for k, v in receipt.items() if k != "receipt_sha256"})
            or receipt.get("event_id") in by_event
        ):
            raise ValueError("invalid or duplicate receipt")
        if not receipt.get("receipt_id") or receipt["receipt_id"] in receipt_ids:
            raise ValueError("duplicate receipt identity")
        receipt_ids.add(receipt["receipt_id"])
        by_event[receipt["event_id"]] = receipt
    by_abort, abort_ids = {}, set()
    for abort in aborts:
        if (
            abort.get("abort_sha256")
            != _hash({k: v for k, v in abort.items() if k != "abort_sha256"})
            or abort.get("event_id") in by_abort
            or not abort.get("abort_id")
            or abort["abort_id"] in abort_ids
            or abort.get("reason") != "receipt_missing_at_recovery"
        ):
            raise ValueError("invalid or duplicate abort")
        abort_ids.add(abort["abort_id"])
        by_abort[abort["event_id"]] = abort
    latest, seen_events, seen_versions, committed = {}, set(), set(), []
    pending, last_terminal = None, None
    for index, event in enumerate(events):
        event_id = event.get("event_id")
        receipt = by_event.get(event_id)
        abort = by_abort.get(event_id)
        if (
            not event_id
            or event_id in seen_events
            or event.get("event_sha256")
            != _hash({k: v for k, v in event.items() if k != "event_sha256"})
            or (receipt and abort)
        ):
            raise ValueError("observation incomplete or invalid")
        completed = timestamp(event["snapshot_completed_at"])
        if last_terminal is not None and completed < last_terminal:
            raise ValueError("clock moved backwards across batches")
        terminal = receipt or abort
        if terminal:
            terminal_time = terminal["observed_at"] if receipt else terminal["recovery_observed_at"]
            terminal_time = timestamp(terminal_time)
            if terminal.get("event_sha256") != event["event_sha256"] or terminal_time < completed:
                raise ValueError("observation incomplete or invalid")
            last_terminal = terminal_time
        elif not allow_pending or index != len(events) - 1 or pending is not None:
            raise ValueError("observation incomplete or invalid")
        else:
            pending = event
        if receipt:
            if (
                hashlib.sha256(Path(event["snapshot_path"]).read_bytes()).hexdigest()
                != event["snapshot_sha256"]
            ):
                raise ValueError("snapshot content changed")
            committed.append(event)
        seen_events.add(event_id)
        if not isinstance(event["rows"], list) or any(
            not isinstance(row, dict) for row in event["rows"]
        ):
            raise ValueError("invalid observation rows")
        row_keys = set()
        for row in event["rows"]:
            key = (row["fund_code"], row["nav_date"])
            if not all(isinstance(value, str) and value for value in key):
                raise ValueError("invalid observation key")
            if key in row_keys:
                raise ValueError("duplicate observation row")
            row_keys.add(key)
            previous = latest.get(key)
            if row["previous_version_id"] != (previous["version_id"] if previous else None):
                raise ValueError("invalid version chain")
            if row["kind"] == "same_value":
                if (
                    not previous
                    or row["version_id"] != previous["version_id"]
                    or row["unit_nav"] != previous["unit_nav"]
                ):
                    raise ValueError("invalid repeated observation")
            elif row["kind"] == "new_version":
                if row["version_id"] in seen_versions or (
                    previous and row["unit_nav"] == previous["unit_nav"]
                ):
                    raise ValueError("invalid new version")
                seen_versions.add(row["version_id"])
                if receipt:
                    latest[key] = row
            else:
                raise ValueError("invalid observation kind")
    if not set(by_event).issubset(seen_events) or not set(by_abort).issubset(seen_events):
        raise ValueError("orphan terminal record")
    return committed, latest, pending


def _replay(ledger):
    committed, latest, _ = _validate_chain(ledger)
    return committed, latest


def recover_incomplete_snapshot(ledger, *, with_status=False):
    """弃用无终态尾事件；详细模式返回本次写入状态及尾事件所涉基金。"""
    with ledger.lock, directories._pinned_root(ledger) as check_ledger:
        if not hasattr(os, "O_NOFOLLOW"):
            raise ValueError("safe file opening unavailable")
        _sync_ledgers(ledger, check_ledger)
        _, _, pending = _validate_chain(ledger, allow_pending=True)

        def result(abort, created, event):
            if not with_status:
                return abort
            return dict(
                abort=abort,
                created=created,
                event_id=event["event_id"] if event else None,
                event_fund_codes=(
                    sorted({row["fund_code"] for row in event["rows"]})
                    if event and event["rows"]
                    else None
                ),
                event_fund_codes_authentication="unknown",
            )

        if pending is None:
            events = ledger._read(_EVENTS)
            if events:
                abort = next(
                    (a for a in ledger._read(_ABORTS) if a["event_id"] == events[-1]["event_id"]),
                    None,
                )
                if abort is not None:
                    return result(abort, False, events[-1])
            return result(None, False, None)
        observed = _instant(ledger.clock())
        terminal_times = [_instant(r["observed_at"]) for r in ledger._read(_RECEIPTS)] + [
            _instant(a["recovery_observed_at"]) for a in ledger._read(_ABORTS)
        ]
        if observed < _instant(pending["snapshot_completed_at"]) or any(
            observed < time for time in terminal_times
        ):
            raise ValueError("clock moved backwards across batches")
        abort = dict(
            abort_id=uuid.uuid4().hex,
            event_id=pending["event_id"],
            event_sha256=pending["event_sha256"],
            recovery_observed_at=observed.isoformat(),
            reason="receipt_missing_at_recovery",
        )
        abort["abort_sha256"] = _hash(abort)
        ledger._append(_ABORTS, abort)
        directories._sync_ledger_directory(ledger)
        check_ledger()
        _replay(ledger)
        return result(abort, True, pending)


def record_snapshot(
    ledger, path, *, observed_at, source, deadline=None, expected_sha256=None, expected_fund=None
):
    """同步已存在快照并记录观察；已有不完整记录保持不可认证。"""
    path = Path(path).absolute()
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source declaration required")
    if not isinstance(observed_at, (str, datetime)):
        raise ValueError("invalid observation timestamp")
    if deadline is not None and not isinstance(deadline, (str, datetime)):
        raise ValueError("invalid deadline timestamp")
    observed = _instant(observed_at)
    deadline = _instant(deadline) if deadline is not None else None
    parent = SimpleNamespace(root=path.parent)
    with (
        ledger.lock,
        directories._pinned_root(ledger) as check_ledger,
        directories._pinned_root(parent) as check_parent,
    ):
        start = _instant(ledger.clock())
        if observed > start:
            raise ValueError("observation in future")
        if not hasattr(os, "O_NOFOLLOW"):
            raise ValueError("safe file opening unavailable")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("regular snapshot required")
            raw = bytearray()
            while chunk := os.read(fd, 1024 * 1024):
                raw.extend(chunk)
            os.fsync(fd)
            after, current = os.fstat(fd), os.lstat(path)

            def identity(st):
                return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

            if identity(before) != identity(after) or identity(after) != identity(current):
                raise ValueError("snapshot changed")
            directories._sync_ledger_directory(parent)
            check_ledger()
            check_parent()
            completed = _instant(ledger.clock())
            if completed < start:
                raise ValueError("snapshot completion time invalid")
            declared = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
            if "source" not in declared or not declared["source"].eq(source).all():
                raise ValueError("snapshot source mismatch")
            exact_values = {}
            try:
                for row in declared.itertuples(index=False):
                    amount = Decimal(row.unit_nav)
                    if not amount.is_finite() or amount <= 0:
                        raise ValueError("invalid exact unit nav")
                    value = format(amount, "f")
                    if "." in value:
                        value = value.rstrip("0").rstrip(".")
                    exact_values[(row.fund_code, row.nav_date)] = value
            except (InvalidOperation, AttributeError) as exc:
                raise ValueError("invalid exact unit nav") from exc
            history = validate_history(declared, completed)
            if any(_instant(value) != observed for value in history.observed_at):
                raise ValueError("snapshot observation time mismatch")
            digest = hashlib.sha256(raw).hexdigest()
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError("snapshot sha256 mismatch")
            if expected_fund is not None and set(history.fund_code) != {expected_fund}:
                raise ValueError("snapshot fund mismatch")

            def verify_snapshot():
                check_ledger()
                check_parent()
                if identity(after) != identity(os.fstat(fd)) or identity(after) != identity(
                    os.lstat(path)
                ):
                    raise ValueError("snapshot changed")
                os.lseek(fd, 0, os.SEEK_SET)
                hasher = hashlib.sha256()
                while chunk := os.read(fd, 1024 * 1024):
                    hasher.update(chunk)
                if (
                    hasher.hexdigest() != digest
                    or identity(after) != identity(os.fstat(fd))
                    or identity(after) != identity(os.lstat(path))
                ):
                    raise ValueError("snapshot changed")
                check_ledger()
                check_parent()

            # 在受控恢复中先同步可见账本文件，再检查完整链；缺回执不会被补造。
            _sync_ledgers(ledger, check_ledger)
            check_ledger()
            check_parent()
            if identity(after) != identity(os.lstat(path)):
                raise ValueError("snapshot changed")
            events, latest = _replay(ledger)
            existing_receipts = ledger._read(_RECEIPTS)
            aborts = ledger._read(_ABORTS)
            if any(_instant(r["observed_at"]) > start for r in existing_receipts) or any(
                _instant(a["recovery_observed_at"]) > start for a in aborts
            ):
                raise ValueError("clock moved backwards across batches")
            matches = [
                e
                for e in events
                if e["snapshot_sha256"] == digest
                and e["observed_at"] == observed.isoformat()
                and e["source"] == source
            ]
            if matches:
                if len(matches) != 1 or matches[0]["snapshot_path"] != str(path):
                    raise ValueError("observation identity conflict")
                receipt = next(
                    r for r in ledger._read(_RECEIPTS) if r["event_id"] == matches[0]["event_id"]
                )
                if deadline is not None and _instant(receipt["observed_at"]) > deadline:
                    raise ValueError("original observation was late")
                verify_snapshot()
                _replay(ledger)
                verify_snapshot()
                if _instant(ledger.clock()) < start:
                    raise ValueError("clock moved backwards")
                return dict(
                    event=matches[0],
                    receipt=receipt,
                    created=False,
                    source_authentication="unknown",
                    raw_http="unknown",
                )
            if deadline is not None and completed > deadline:
                raise ValueError("snapshot completion time invalid or late")
            rows = []
            for item in history.itertuples(index=False):
                key = (item.fund_code, item.nav_date.isoformat())
                previous = latest.get(key)
                value = exact_values[key]
                same = previous is not None and previous["unit_nav"] == value
                rows.append(
                    dict(
                        fund_code=key[0],
                        nav_date=key[1],
                        unit_nav=value,
                        kind="same_value" if same else "new_version",
                        version_id=previous["version_id"] if same else uuid.uuid4().hex,
                        previous_version_id=previous["version_id"] if previous else None,
                    )
                )
            event = dict(
                event_id=uuid.uuid4().hex,
                snapshot_path=str(path),
                snapshot_sha256=digest,
                observed_at=observed.isoformat(),
                source=source,
                snapshot_completed_at=completed.isoformat(),
                rows=rows,
            )
            event["event_sha256"] = _hash(event)
            check_ledger()
            check_parent()
            ledger._append(_EVENTS, event)
            directories._sync_ledger_directory(ledger)
            check_ledger()
            check_parent()
            event_completed = _instant(ledger.clock())
            if event_completed < completed:
                raise ValueError("event completion time invalid")
            if deadline is not None and event_completed > deadline:
                raise ValueError("event completed late")
            receipt = dict(
                receipt_id=uuid.uuid4().hex,
                event_id=event["event_id"],
                event_sha256=event["event_sha256"],
                observed_at=event_completed.isoformat(),
            )
            receipt["receipt_sha256"] = _hash(receipt)
            ledger._append(_RECEIPTS, receipt)
            directories._sync_ledger_directory(ledger)
            check_ledger()
            check_parent()
            if _instant(ledger.clock()) < event_completed:
                raise ValueError("clock moved backwards")
            verify_snapshot()
            final_events, _ = _replay(ledger)
            if not final_events or final_events[-1] != event:
                raise ValueError("observation changed")
            verify_snapshot()
            return dict(
                event=event,
                receipt=receipt,
                created=True,
                source_authentication="unknown",
                raw_http="unknown",
            )
        finally:
            os.close(fd)
