"""用临时 CLI 会话验证新版计划和资格对既有目录锁的适配。"""

import socket
from contextlib import closing

import pytest
import test_live

from fund_research import cli
from fund_research import main_strategy_eligibility_v3 as eligibility
from fund_research import main_strategy_policy_v3 as plans
from fund_research import paired_portfolio_protocol as directories
from fund_research.paper import _instant


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic CLI lock test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def test_held_readers_support_actual_existing_cli_session(tmp_path):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    config = tmp_path / "forward.json"
    config.write_text(live.settings.model_copy(update={"root": str(live.root)}).model_dump_json())
    with cli._existing_research_session(
        tmp_path, config, ["sentiment"], paper_write_lock=True
    ) as session:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            with closing(session.paper._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                now = _instant(session.clock())
                with pytest.raises(ValueError, match="v3 plan unavailable"):
                    plans.verify_plan_locked(session, db, "0" * 64, now, check)
                with pytest.raises(ValueError, match="eligibility event unavailable"):
                    eligibility.inspect_eligibility_locked(session, db, "0" * 64, now, check)
                db.rollback()
