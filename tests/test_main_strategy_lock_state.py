"""检查临时项目真实 CLI 会话与普通会话的持锁状态。"""

import socket
from concurrent.futures import ThreadPoolExecutor

import pytest
import test_live
from filelock import FileLock

from fund_research import cli
from fund_research.main_strategy_lock_state import require_session_locks


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic lock inspection attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.mark.parametrize("cli_session", [False, True])
def test_actual_session_locks_and_current_thread(tmp_path, cli_session):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    manager = (
        cli._existing_research_session(tmp_path, config, ["sentiment"], paper_write_lock=True)
        if cli_session
        else None
    )

    def check(session):
        with pytest.raises(ValueError, match="session lock"):
            require_session_locks(session)
        with session.lock:
            with pytest.raises(ValueError, match="ledger lock"):
                require_session_locks(session)
            with session.ledger.lock:
                assert require_session_locks(session) is None
                with ThreadPoolExecutor(max_workers=1) as executor:
                    error = executor.submit(require_session_locks, session).exception(timeout=5)
                assert isinstance(error, ValueError)
        with pytest.raises(ValueError, match="session lock"):
            require_session_locks(session)

    if manager is None:
        check(live)
    else:
        with manager as session:
            check(session)


def test_wrong_ledger_lock_file_fails_closed(tmp_path, monkeypatch):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    other = FileLock(str(tmp_path / "wrong.lock"))
    monkeypatch.setattr(live.ledger, "lock", other)
    with live.lock, other:
        with pytest.raises(ValueError, match="ledger lock"):
            require_session_locks(live)
