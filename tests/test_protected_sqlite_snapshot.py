# 功能概述：用临时 SQLite 数据库检验受保护快照的锁、逻辑内容和文件身份。
# 主要职责：覆盖 WAL 提交、文件替换、外部改写、路径别名和异常退出。
# 代码库关系：直接测试 protected_sqlite_snapshot，全部数据由临时 fixture 创建。
# 输入输出与副作用：仅写入 pytest 临时目录，锁竞争使用有限超时。

import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from fund_research.protected_sqlite_snapshot import protected_databases


def make_db(path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE records (id INTEGER, data BLOB)")
    db.execute("INSERT INTO records VALUES (1, ?)", (b"initial",))
    db.commit()
    db.close()


def test_nonempty_wal_is_read_under_lock_without_changing_rows(tmp_path):
    path = tmp_path / "wal.sqlite"
    make_db(path)
    writer = sqlite3.connect(path, timeout=0.01)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("INSERT INTO records VALUES (2, ?)", (b"wal",))
    writer.commit()
    with protected_databases([path]) as locked:
        snapshot = locked.capture()
        assert snapshot["databases"][0]["wal"]["size"] > 0
        assert locked.connections[0].execute("SELECT count(*) FROM records").fetchone() == (2,)
        with pytest.raises(sqlite3.OperationalError):
            writer.execute("INSERT INTO records VALUES (3, X'01')")
        assert locked.verify(snapshot)
    writer.close()


def test_crash_left_wal_preserves_committed_rows(tmp_path):
    path = tmp_path / "crash.sqlite"
    code = """import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute('PRAGMA journal_mode=WAL')
db.execute('CREATE TABLE records (id INTEGER)')
db.execute('INSERT INTO records VALUES (1)')
db.commit()
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", code, str(path)], check=True, timeout=5)
    wal_path = Path(str(path) + "-wal")
    assert wal_path.exists() and wal_path.stat().st_size > 0
    with protected_databases([path]) as locked:
        assert locked.connections[0].execute("SELECT id FROM records").fetchall() == [(1,)]
        snapshot = locked.capture()
        assert snapshot["boundaries"]["sqlite_physical_layout_may_change"] is True
    with sqlite3.connect(path) as checkpoint:
        assert checkpoint.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
    with protected_databases([path]) as locked:
        with pytest.raises(ValueError, match="snapshot changed"):
            locked.verify(snapshot)
        assert locked.verify(snapshot, allow_checkpoint=True)
        with pytest.raises(ValueError, match="must be boolean"):
            locked.verify(snapshot, allow_checkpoint="false")
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id FROM records").fetchall() == [(1,)]
        db.execute("INSERT INTO records VALUES (2)")
    with protected_databases([path]) as locked:
        with pytest.raises(ValueError, match="logical snapshot changed"):
            locked.verify(snapshot, allow_checkpoint=True)


@pytest.mark.parametrize(
    ("columns", "alias"),
    [
        ("", "rowid"),
        ('"rowid" TEXT, ', "_rowid_"),
        ('"rowid" TEXT, "_rowid_" TEXT, ', "oid"),
        ('"ROWID" TEXT, "_ROWID_" TEXT, ', "oid"),
    ],
)
def test_logical_comparison_detects_rowid_order_change(tmp_path, columns, alias):
    path = tmp_path / "rowids.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(f"CREATE TABLE records ({columns}value TEXT)")
        db.executemany("INSERT INTO records(value) VALUES (?)", [("first",), ("second",)])
        assert db.execute("SELECT value FROM records").fetchall() == [("first",), ("second",)]
    with protected_databases([path]) as locked:
        snapshot = locked.capture()
    with sqlite3.connect(path) as db:
        db.execute(f'UPDATE records SET "{alias}" = 3 WHERE value = ?', ("first",))
        assert db.execute("SELECT value FROM records").fetchall() == [("second",), ("first",)]
    with protected_databases([path]) as locked:
        with pytest.raises(ValueError, match="logical snapshot changed"):
            locked.verify(snapshot, allow_checkpoint=True)


def test_without_rowid_with_shadowed_names_is_verifiable(tmp_path):
    path = tmp_path / "without.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            'CREATE TABLE records (key TEXT PRIMARY KEY, "rowid" TEXT, "_rowid_" TEXT, "oid" TEXT) WITHOUT ROWID'
        )
        db.execute("INSERT INTO records VALUES ('a', 'b', 'c', 'd')")
    with protected_databases([path]) as locked:
        snapshot = locked.capture()
    with protected_databases([path]) as locked:
        assert locked.verify(snapshot, allow_checkpoint=True)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE records SET oid = 'changed'")
    with protected_databases([path]) as locked:
        with pytest.raises(ValueError, match="logical snapshot changed"):
            locked.verify(snapshot, allow_checkpoint=True)


def test_rowid_table_with_all_aliases_shadowed_fails_closed(tmp_path):
    path = tmp_path / "shadowed.sqlite"
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE records ("rowid" TEXT, "_rowid_" TEXT, "oid" TEXT, value TEXT)')
        db.execute("INSERT INTO records(value) VALUES ('first')")
    with protected_databases([path]) as locked:
        with pytest.raises(ValueError, match="rowid unavailable"):
            locked.capture()


def test_connection_query_semantics_cannot_be_reconfigured(tmp_path):
    path = tmp_path / "main.sqlite"
    make_db(path)
    with protected_databases([path]) as locked:
        db = locked.connections[0]
        snapshot = locked.capture()
        before = db.execute("SELECT id FROM records").fetchall()
        max_before = db.execute("SELECT max(id) FROM records").fetchone()
        for sql in (
            "PRAGMA reverse_unordered_selects=ON",
            "PRAGMA case_sensitive_like=ON",
            "PRAGMA foreign_keys=OFF",
            "PRAGMA optimize",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                db.execute(sql)
        with pytest.raises(sqlite3.DatabaseError):
            db.create_function("length", 1, lambda _: 100)
        with pytest.raises(sqlite3.DatabaseError):
            db.create_collation("BINARY", lambda _a, _b: 0)
        with pytest.raises(sqlite3.DatabaseError):
            db.create_aggregate("max", 1, object)
        with pytest.raises(sqlite3.DatabaseError):
            db.create_window_function("max", 1, object)
        assert db.execute("SELECT id FROM records").fetchall() == before
        assert db.execute("SELECT max(id) FROM records").fetchone() == max_before
        assert locked.verify(snapshot)
        assert snapshot["boundaries"]["udf_collation_authentication"] == "unknown"
        assert (
            snapshot["boundaries"]["unordered_query_result_contract"] == "explicit_order_required"
        )


def test_connection_setconfig_cannot_change_double_quoted_string_semantics(tmp_path):
    option = getattr(sqlite3, "SQLITE_DBCONFIG_DQS_DML", None)
    if option is None or not hasattr(sqlite3.Connection, "getconfig"):
        pytest.skip("SQLite DQS configuration is unavailable")
    path = tmp_path / "main.sqlite"
    make_db(path)
    with protected_databases([path]) as locked:
        db = locked.connections[0]
        snapshot = locked.capture()
        initial = db.getconfig(option)
        if initial:
            assert db.execute('SELECT "snapshot_dqs_probe"').fetchone() == ("snapshot_dqs_probe",)
        else:
            with pytest.raises(sqlite3.OperationalError):
                db.execute('SELECT "snapshot_dqs_probe"')
        with pytest.raises(sqlite3.OperationalError, match="configuration"):
            db.setconfig(option, not initial)
        assert db.getconfig(option) is initial
        if initial:
            assert db.execute('SELECT "snapshot_dqs_probe"').fetchone() == ("snapshot_dqs_probe",)
        else:
            with pytest.raises(sqlite3.OperationalError):
                db.execute('SELECT "snapshot_dqs_probe"')
        assert locked.verify(snapshot)
        assert snapshot["boundaries"]["connection_runtime_state_authentication"] == "unknown"


def test_existing_rollback_journal_preserves_logical_rows(tmp_path):
    path = tmp_path / "main.sqlite"
    make_db(path)
    journal = Path(str(path) + "-journal")
    journal.write_bytes(b"synthetic incomplete journal")
    with protected_databases([path]) as locked:
        assert locked.connections[0].execute("SELECT id FROM records").fetchall() == [(1,)]
        assert locked.verify(locked.capture())
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id FROM records").fetchall() == [(1,)]


def test_replacement_and_physical_modification_detected(tmp_path):
    path = tmp_path / "db.sqlite"
    make_db(path)
    with protected_databases([path]) as locked:
        snapshot = locked.capture()
        replacement = tmp_path / "replacement"
        make_db(replacement)
        os.replace(replacement, path)
        with pytest.raises(ValueError, match="identity changed"):
            locked.verify(snapshot)
    with protected_databases([path]) as locked:
        snapshot = locked.capture()
        with path.open("r+b") as stream:
            stream.seek(100)
            old = stream.read(1)
            stream.seek(100)
            stream.write(bytes([old[0] ^ 1]))
        with pytest.raises((ValueError, sqlite3.DatabaseError)):
            locked.verify(snapshot)


def test_aliases_symlinks_and_missing_rejected(tmp_path):
    path = tmp_path / "db.sqlite"
    make_db(path)
    hard = tmp_path / "hard.sqlite"
    os.link(path, hard)
    link = tmp_path / "link.sqlite"
    link.symlink_to(path)
    for paths in ([path, hard], [path, path], [link]):
        with pytest.raises(ValueError):
            with protected_databases(paths):
                pass
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        with protected_databases([missing]):
            pass
    assert not missing.exists()
    hard.unlink()
    with protected_databases([path]):
        pass


def test_failure_and_interruption_release_earlier_locks(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    make_db(first)
    make_db(second)
    blocker = sqlite3.connect(second, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError):
        with protected_databases([first, second], timeout=0.01):
            pass
    with protected_databases([first], timeout=0.01):
        pass
    blocker.rollback()
    blocker.close()
    with pytest.raises(KeyboardInterrupt):
        with protected_databases([first, second]):
            raise KeyboardInterrupt
    with protected_databases([first, second], timeout=0.01) as locked:
        assert len(locked.connections) == 2
        with pytest.raises(sqlite3.OperationalError):
            locked.connections[0].execute("INSERT INTO records VALUES (4, X'00')")


def test_transaction_cannot_be_released_through_exposed_connection(tmp_path):
    path = tmp_path / "main.sqlite"
    make_db(path)
    with protected_databases([path]) as locked:
        snapshot = locked.capture()
        db = locked.connections[0]
        for operation in (
            db.commit,
            db.rollback,
            db.close,
            lambda: db.execute("COMMIT"),
            lambda: db.cursor().execute("ROLLBACK"),
            lambda: db.executescript("SELECT 1;"),
            lambda: db.execute("PRAGMA query_only = OFF"),
            lambda: db.set_authorizer(None),
        ):
            with pytest.raises(sqlite3.DatabaseError):
                operation()
        assert db.in_transaction
        contender = sqlite3.connect(path, timeout=0.01)
        try:
            with pytest.raises(sqlite3.OperationalError):
                contender.execute("INSERT INTO records VALUES (2, X'01')")
        finally:
            contender.close()
        assert locked.verify(snapshot)


def test_forcibly_released_transaction_fails_closed(tmp_path):
    path = tmp_path / "main.sqlite"
    make_db(path)
    with protected_databases([path]) as locked:
        snapshot = locked.capture()
        db = locked.connections[0]
        # 模拟绕过公开保护的非协作调用；不可恢复为本次已验证状态。
        sqlite3.Connection.set_authorizer(db, None)
        sqlite3.Connection.commit(db)
        with pytest.raises(ValueError, match="transaction was released"):
            locked.verify(snapshot)


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_independent_writer_remains_blocked_after_capture_and_verify(tmp_path, journal):
    path = tmp_path / "main.sqlite"
    make_db(path)
    keeper = sqlite3.connect(path)
    keeper.execute(f"PRAGMA journal_mode={journal}")
    program = """import sqlite3, sys
db = sqlite3.connect(sys.argv[1], timeout=0.01)
try:
    db.execute("INSERT INTO records VALUES (9, X'00')")
    db.commit()
except sqlite3.OperationalError as exc:
    assert "locked" in str(exc), str(exc)
    sys.exit(0)
sys.exit(1)
"""

    def assert_writer_blocked():
        result = subprocess.run(
            [sys.executable, "-c", program, str(path)], capture_output=True, text=True, timeout=5
        )
        assert result.returncode == 0, result.stdout + result.stderr

    with protected_databases([path]) as locked:
        assert_writer_blocked()
        snapshot = locked.capture()
        assert_writer_blocked()
        assert locked.verify(snapshot)
        assert_writer_blocked()
    keeper.close()


def test_fifo_database_rejected_without_blocking(tmp_path):
    path = tmp_path / "fifo"
    os.mkfifo(path)
    with pytest.raises(ValueError, match="regular"):
        with protected_databases([path]):
            pass


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_nested_and_concurrent_reservations_do_not_release_outer_lock(tmp_path, journal):
    path = tmp_path / "main.sqlite"
    make_db(path)
    alias = tmp_path / "alias.sqlite"
    keeper = sqlite3.connect(path)
    keeper.execute(f"PRAGMA journal_mode={journal}")
    errors = []
    entered = threading.Event()

    def competing_reservation():
        entered.set()
        try:
            with protected_databases([alias], timeout=0.01):
                pass
        except Exception as exc:
            errors.append(exc)

    program = """import sqlite3, sys
db = sqlite3.connect(sys.argv[1], timeout=0.01)
try:
    db.execute("INSERT INTO records VALUES (9, X'00')")
    db.commit()
except sqlite3.OperationalError as exc:
    assert "locked" in str(exc), str(exc)
    sys.exit(0)
sys.exit(1)
"""
    with protected_databases([path]) as outer:
        snapshot = outer.capture()
        with pytest.raises(ValueError, match="already reserved"):
            with protected_databases([path], timeout=0.01):
                pass
        os.link(path, alias)
        worker = threading.Thread(target=competing_reservation)
        worker.start()
        assert entered.wait(timeout=2)
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], ValueError)
        assert "unaliased" in str(errors[0])
        with pytest.raises(ValueError, match="identity changed"):
            outer.verify(snapshot)
        alias.unlink()
        assert outer.verify(snapshot)
        result = subprocess.run(
            [sys.executable, "-c", program, str(path)], capture_output=True, text=True, timeout=5
        )
        assert result.returncode == 0, result.stdout + result.stderr
    keeper.close()


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_unrelated_auxiliary_hard_link_is_rejected_without_mutation(tmp_path, suffix):
    path = tmp_path / "main.sqlite"
    target = tmp_path / "unrelated"
    make_db(path)
    original_database = path.read_bytes()
    original_target = b"unrelated data must remain unchanged"
    target.write_bytes(original_target)
    os.link(target, str(path) + suffix)

    with pytest.raises(ValueError, match="unaliased"):
        with protected_databases([path]):
            pass

    assert target.read_bytes() == original_target
    assert path.read_bytes() == original_database


def test_wal_database_with_existing_hard_link_is_rejected(tmp_path):
    path = tmp_path / "main.sqlite"
    make_db(path)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
    alias = tmp_path / "alias.sqlite"
    os.link(path, alias)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="unaliased"):
        with protected_databases([path]):
            pass
    assert path.read_bytes() == before == alias.read_bytes()


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
def test_auxiliary_alias_rejected_before_sqlite_opens_it(tmp_path, suffix):
    outer_path, inner_path = tmp_path / "outer.sqlite", tmp_path / "inner.sqlite"
    make_db(outer_path)
    make_db(inner_path)
    program = """import sqlite3, sys
db = sqlite3.connect(sys.argv[1], timeout=0.01)
try:
    db.execute("INSERT INTO records VALUES (9, X'00')")
    db.commit()
except sqlite3.OperationalError as exc:
    assert "locked" in str(exc), str(exc)
    sys.exit(0)
sys.exit(1)
"""
    with protected_databases([outer_path]) as outer:
        snapshot = outer.capture()
        os.link(outer_path, str(inner_path) + suffix)
        with pytest.raises(ValueError, match="already reserved|unaliased"):
            with protected_databases([inner_path]):
                pass
        Path(str(inner_path) + suffix).unlink()
        assert outer.verify(snapshot)
        result = subprocess.run(
            [sys.executable, "-c", program, str(outer_path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert result.returncode == 0, result.stdout + result.stderr
