"""离线验证 LiveSession 现金分红入口与账户配置边界。

复用 test_live 的合成时钟和临时目录；选择及登记只操作三份模拟账户，
禁止隐式初始化、取数或产生订单，并检查配置漂移及 cycle.lock 的拒绝行为。
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
import test_live
from filelock import FileLock, Timeout

from fund_research.live import ACCOUNT_NAMES

rig = test_live.rig


def request(live):
    accounts = live.distribution_status()["accounts"]
    return dict(
        election_id="live-fixture",
        distribution_mode="cash",
        effective_from="2025-03-04",
        reason="synthetic",
        expected_initial_policy_sha256={k: v["initial_policy_sha256"] for k, v in accounts.items()},
    )


def event(clock, fund="000001"):
    return dict(
        event_id="fixture-dividend",
        fund_code=fund,
        source_url="https://example.org/a",
        source_sha256="a" * 64,
        observed_at=clock.isoformat(),
        record_date="2025-03-04",
        ex_date="2025-03-05",
        payment_date="2025-03-06",
        amount_per_unit="0.1",
        entitlement_basis="confirmation_date_no_share_conversions",
        payment_basis="simulated_payment_date_close",
        rounding_basis="exact_decimal_no_channel_rounding",
    )


def test_status_requires_initialized_accounts_and_has_no_fetch(rig):
    live, _, state = rig
    state["fail"] = True
    with pytest.raises(ValueError):
        live.distribution_status()
    assert live.paper.accounts() == []
    live.initialize()
    status = live.distribution_status()
    assert set(status["accounts"]) == set(ACCOUNT_NAMES)
    assert all(x["election"] is None for x in status["accounts"].values())
    before = {k: live.paper.report(k, []) for k in ACCOUNT_NAMES}
    saved = live.elect_cash_distribution(request(live))
    assert set(saved) == set(ACCOUNT_NAMES)
    assert {k: live.paper.report(k, [])["equity_curve"] for k in ACCOUNT_NAMES} == {
        k: before[k]["equity_curve"] for k in ACCOUNT_NAMES
    }
    assert all(not live.paper.report(k, [])["orders"] for k in ACCOUNT_NAMES)
    live.initialize()


def test_live_rejects_configuration_drift_and_unknown_fund(rig):
    live, clock, state = rig
    live.initialize()
    req = request(live)
    old = live.settings
    live.settings = old.model_copy(update={"buy_threshold": old.buy_threshold + 0.01})
    with pytest.raises(ValueError):
        live.elect_cash_distribution(req)
    live.settings = old
    live.elect_cash_distribution(req)
    clock[0] = datetime(2025, 3, 4, 16, tzinfo=ZoneInfo("Asia/Shanghai"))
    state["fail"] = True
    with pytest.raises(ValueError):
        live.register_cash_dividend(event(clock[0], fund="999999"))
    saved = live.register_cash_dividend(event(clock[0]))
    assert set(saved) == set(ACCOUNT_NAMES)
    assert all(float(v["amount_exact"]) == 0 for v in saved.values())
    assert live.register_cash_dividend(event(clock[0])) == saved
    assert all(not live.paper.report(k, [])["orders"] for k in ACCOUNT_NAMES)


def test_selection_and_event_obey_cycle_lock(rig):
    live, clock, _ = rig
    live.initialize()
    req = request(live)
    with FileLock(str(live.root / "cycle.lock"), timeout=0):
        with pytest.raises(Timeout):
            live.elect_cash_distribution(req)
    live.elect_cash_distribution(req)
    clock[0] = datetime(2025, 3, 4, 16, tzinfo=ZoneInfo("Asia/Shanghai"))
    with FileLock(str(live.root / "cycle.lock"), timeout=0):
        with pytest.raises(Timeout):
            live.register_cash_dividend(event(clock[0]))


def test_live_requires_exact_account_set(rig):
    live, _, _ = rig
    live.initialize()
    req = request(live)
    before = live.distribution_status()
    hashes = req["expected_initial_policy_sha256"]
    for bad in (dict(list(hashes.items())[:-1]), {**hashes, "extra": "0" * 64}):
        with pytest.raises(ValueError):
            live.elect_cash_distribution(dict(req, expected_initial_policy_sha256=bad))
        assert live.distribution_status() == before


def test_cli_json_status_selection_and_event_are_offline(rig, tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from fund_research import cli

    live, clock, state = rig
    live.initialize()
    state["fail"] = True

    def session(ctx, path, *, require_existing=False):
        assert require_existing is True
        return live

    monkeypatch.setattr(cli, "_live_session", session)
    runner = CliRunner()
    before = live.distribution_status()
    status = runner.invoke(
        cli.app, ["forward-distribution-status", "--live-config", "fixture.json"]
    )
    assert status.exit_code == 0, status.output
    assert json.loads(status.output) == before
    reqfile = tmp_path / "election.json"
    reqfile.write_text(json.dumps(request(live)))
    chosen = runner.invoke(cli.app, ["forward-elect-cash", str(reqfile)])
    assert chosen.exit_code == 0, chosen.output
    assert set(json.loads(chosen.output)) == set(ACCOUNT_NAMES)
    clock[0] = datetime(2025, 3, 4, 16, tzinfo=ZoneInfo("Asia/Shanghai"))
    eventfile = tmp_path / "event.json"
    eventfile.write_text(json.dumps(event(clock[0])))
    result = runner.invoke(
        cli.app, ["forward-register-dividend", str(eventfile), "--live-config", "fixture.json"]
    )
    assert result.exit_code == 0, result.output
    assert set(json.loads(result.output)) == set(ACCOUNT_NAMES)
    snapshot = live.distribution_status()
    reports = {k: live.paper.report(k, []) for k in ACCOUNT_NAMES}
    eventfile.write_text(json.dumps(event(clock[0], fund="999999")))
    bad = runner.invoke(cli.app, ["forward-register-dividend", str(eventfile)])
    assert bad.exit_code != 0
    assert live.distribution_status() == snapshot
    assert {k: live.paper.report(k, []) for k in ACCOUNT_NAMES} == reports
    assert all(not report["orders"] for report in reports.values())


def test_live_existing_holding_refresh_conserves_dividend(rig, tmp_path):
    import pandas as pd

    from fund_research.live import LiveSession

    live, clock, _ = rig
    clock[0] = datetime(2025, 2, 28, 10, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.initialize()
    live.paper.submit_order(
        "buy_hold",
        "buy-dividend",
        "000001",
        "buy",
        "2025-03-03",
        live.funds["000001"].rules,
        amount=100,
    )

    def fetch(code):
        days = pd.bdate_range(end=clock[0].date(), periods=25)
        navs = [
            0.9 if code == "000001" and d.date() >= datetime(2025, 3, 5).date() else 1.0
            for d in days
        ]
        return pd.DataFrame(
            {
                "fund_code": code,
                "nav_date": days,
                "unit_nav": navs,
                "observed_at": clock[0].isoformat(),
                "source": "synthetic",
            }
        )

    live.fetcher = fetch
    clock[0] = datetime(2025, 3, 3, 20, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.refresh()
    chosen = live.elect_cash_distribution(request(live))
    clock[0] = datetime(2025, 3, 4, 20, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.refresh()
    registered = live.register_cash_dividend(event(clock[0]))
    assert registered["buy_hold"]["entitlement"]["units_exact"] == "100"
    reopened = LiveSession(
        live.settings,
        tmp_path,
        clock=lambda: clock[0],
        fetcher=fetch,
    )
    assert reopened.distribution_status()["accounts"]["buy_hold"]["election"] == chosen["buy_hold"]
    clock[0] = datetime(2025, 3, 5, 20, tzinfo=ZoneInfo("Asia/Shanghai"))
    report = live.refresh()
    holding = next(a for a in report["accounts"] if a["account_id"] == "buy_hold")
    assert holding["dividend_receivable"] == 10
    assert holding["equity"] == 100000
    assert holding["distribution_policy"]["election"] == chosen["buy_hold"]
    clock[0] = datetime(2025, 3, 6, 20, tzinfo=ZoneInfo("Asia/Shanghai"))
    holding = next(a for a in live.refresh()["accounts"] if a["account_id"] == "buy_hold")
    assert holding["dividend_receivable"] == 0
    assert holding["equity"] == 100000
    assert holding["cash_dividends"][0]["status"] == "paid"


def test_real_cli_rejects_missing_or_incomplete_store_without_creating(rig, tmp_path):
    import hashlib
    import json

    from typer.testing import CliRunner

    from fund_research import cli
    from fund_research.paper import PaperStore

    live, clock, _ = rig
    target = tmp_path / "not-created"
    config = tmp_path / "live.json"
    config.write_text(live.settings.model_copy(update={"root": str(target)}).model_dump_json())
    reqfile = tmp_path / "request.json"
    reqfile.write_text(
        json.dumps(
            {
                "election_id": "e",
                "distribution_mode": "cash",
                "effective_from": "2025-03-04",
                "reason": "fixture",
                "expected_initial_policy_sha256": {k: "a" * 64 for k in ACCOUNT_NAMES},
            }
        )
    )
    eventfile = tmp_path / "event.json"
    eventfile.write_text(json.dumps(event(clock[0])))
    runner = CliRunner()
    commands = [
        ["forward-distribution-status"],
        ["forward-elect-cash", str(reqfile)],
        ["forward-register-dividend", str(eventfile)],
    ]
    for args in commands:
        result = runner.invoke(cli.app, [*args, "--live-config", str(config)])
        assert result.exit_code != 0
        assert not target.exists()
    target.mkdir()
    store = PaperStore(target / "paper.sqlite3")
    store.create_account("frequency", "frequency", 100)
    before = hashlib.sha256((target / "paper.sqlite3").read_bytes()).hexdigest()
    for args in commands:
        result = runner.invoke(cli.app, [*args, "--live-config", str(config)])
        assert result.exit_code != 0
        assert hashlib.sha256((target / "paper.sqlite3").read_bytes()).hexdigest() == before
    assert store.accounts() == ["frequency"]


def test_readonly_account_check_and_schema(rig):
    import hashlib
    import json
    from pathlib import Path

    from typer.testing import CliRunner

    from fund_research import cli
    from fund_research.paper import PaperStore

    live, _, _ = rig
    live.initialize()
    path = Path(live.paper.path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    PaperStore.require_existing_accounts(path, list(ACCOUNT_NAMES))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    for kind, field in [("cash-election", "effective_from"), ("cash-dividend", "record_date")]:
        result = CliRunner().invoke(cli.app, ["schema", kind])
        assert result.exit_code == 0, result.output
        assert field in json.loads(result.output)["properties"]
