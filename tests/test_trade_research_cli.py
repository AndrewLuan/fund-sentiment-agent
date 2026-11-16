"""使用临时前向账户核对本地开发评价 CLI。"""

import json
import sqlite3

import pytest
import test_live
from typer.testing import CliRunner

from fund_research.cli import app

rig = test_live.rig


def test_trade_research_cli_local_and_retry(rig, tmp_path, monkeypatch):
    import fund_research.live as live_module

    live, _, _ = rig
    live.cycle()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    monkeypatch.setattr(
        live_module,
        "fetch_nav_history",
        lambda *args: (_ for _ in ()).throw(AssertionError("network forbidden")),
    )
    runner = CliRunner()
    args = [
        "forward-trade-research",
        "--live-config",
        str(config),
        "--account",
        "frequency",
        "--n-splits",
        "2",
        "--min-train-samples",
        "4",
    ]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    result = json.loads(first.stdout)
    assert (
        result["status"] == "insufficient_data"
        and result["identity"]["protocol"]["evaluation_mode"] == "development_only"
    )
    second = runner.invoke(app, args)
    assert second.exit_code == 0 and not json.loads(second.stdout)["created"]
    with sqlite3.connect(live.paper.path) as db:
        assert before == list(db.iterdump())
    assert (
        runner.invoke(
            app, ["forward-trade-research", "--live-config", str(config), "--account", "buy_hold"]
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(app, ["forward-trade-research", "--live-config", str(config)]).exit_code != 0
    )


def test_trade_research_cli_missing_no_creation(rig, tmp_path):
    live, _, _ = rig
    root = tmp_path / "missing"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(root)}).model_dump_json())
    result = CliRunner().invoke(
        app, ["forward-trade-research", "--live-config", str(config), "--account", "frequency"]
    )
    assert result.exit_code != 0 and not root.exists()


def test_trade_research_cli_reports_partial_as_failure(rig, tmp_path, monkeypatch):
    import fund_research.trade_research as research

    live, _, _ = rig
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    monkeypatch.setattr(
        research,
        "research_live_trade_cases",
        lambda *args, **kwargs: {
            "status": "partial",
            "result": {"reason": "synthetic candidate failure"},
        },
    )
    response = CliRunner().invoke(
        app, ["forward-trade-research", "--live-config", str(config), "--account", "frequency"]
    )
    assert response.exit_code == 1
    assert json.loads(response.stdout)["result"]["reason"] == "synthetic candidate failure"


@pytest.mark.parametrize("replacement", [False, True])
def test_research_cli_does_not_recreate_database_after_precheck(
    rig, tmp_path, monkeypatch, replacement
):
    import threading
    from pathlib import Path

    import fund_research.live as live_module

    live, _, _ = rig
    live.cycle()
    database = Path(live.paper.path)
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    entered, removed = threading.Event(), threading.Event()
    failures = []
    original_init = live_module.LiveSession.__init__

    def intercept(self, *args, **kwargs):
        entered.set()
        assert removed.wait(5)
        return original_init(self, *args, **kwargs)

    def remover():
        try:
            assert entered.wait(5)
            database.unlink()
            if replacement:
                with sqlite3.connect(database):
                    pass
        except BaseException as exc:
            failures.append(exc)
        finally:
            removed.set()

    monkeypatch.setattr(live_module.LiveSession, "__init__", intercept)
    worker = threading.Thread(target=remover)
    worker.start()
    try:
        result = CliRunner().invoke(
            app, ["forward-trade-research", "--live-config", str(config), "--account", "frequency"]
        )
    finally:
        worker.join(5)
    assert not worker.is_alive() and not failures
    assert result.exit_code != 0
    if replacement:
        with sqlite3.connect(database) as db:
            assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == []
    else:
        assert not database.exists()


@pytest.mark.parametrize("stage", ["before_constructor", "before_ledger_lock"])
def test_research_cli_rejects_removed_ledger_after_precheck(rig, tmp_path, monkeypatch, stage):
    import os
    import shutil
    import threading
    from pathlib import Path

    import fund_research.live as live_module
    import fund_research.trade_research as research

    live, _, _ = rig
    live.cycle()
    ledger_root = live.root / "ledger"
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    with sqlite3.connect(live.paper.path) as db:
        before = list(db.iterdump())
    entered, removed = threading.Event(), threading.Event()
    failures = []
    original_init = live_module.LiveSession.__init__
    original_research = research.research_live_trade_cases
    original_open = os.open
    anchor = []

    def tracked_open(path, flags, mode=0o777, *, dir_fd=None):
        fd = original_open(path, flags, mode, dir_fd=dir_fd)
        if threading.current_thread() is threading.main_thread() and str(path) == str(ledger_root):
            anchor.append(fd)
        return fd

    monkeypatch.setattr(os, "open", tracked_open)

    def pause():
        entered.set()
        assert removed.wait(5)

    def intercepted_init(self, *args, **kwargs):
        if stage == "before_constructor":
            pause()
        return original_init(self, *args, **kwargs)

    def intercepted_research(*args, **kwargs):
        if stage == "before_ledger_lock":
            pause()
        return original_research(*args, **kwargs)

    def remover():
        try:
            assert entered.wait(5)
            assert len(anchor) == 1
            pinned = os.fstat(anchor[0])
            shutil.rmtree(ledger_root)
            if stage == "before_ledger_lock":
                ledger_root.mkdir()
                replacement = ledger_root.stat()
                assert (pinned.st_dev, pinned.st_ino) != (replacement.st_dev, replacement.st_ino)
                assert os.fstat(anchor[0]).st_ino == pinned.st_ino
        except BaseException as exc:
            failures.append(exc)
        finally:
            removed.set()

    monkeypatch.setattr(live_module.LiveSession, "__init__", intercepted_init)
    monkeypatch.setattr(research, "research_live_trade_cases", intercepted_research)
    worker = threading.Thread(target=remover)
    worker.start()
    try:
        result = CliRunner().invoke(
            app, ["forward-trade-research", "--live-config", str(config), "--account", "frequency"]
        )
    finally:
        worker.join(5)
    assert not worker.is_alive() and not failures
    assert result.exit_code != 0
    if stage == "before_constructor":
        assert not ledger_root.exists()
    assert not list(Path(ledger_root).glob("*.jsonl"))
    with sqlite3.connect(live.paper.path) as db:
        assert list(db.iterdump()) == before
