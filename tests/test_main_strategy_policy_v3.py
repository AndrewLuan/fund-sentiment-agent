"""离线检查未来主计划的保守准备和跨版本身份。"""

import socket
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from threading import Event

import pandas as pd
import pytest
import test_main_strategy_policy_v2 as fixtures
from filelock import Timeout
from pydantic import ValidationError

from fund_research import local_event_proofs as proofs
from fund_research import main_strategy_policy as legacy
from fund_research import main_strategy_policy_v2 as v2
from fund_research import main_strategy_policy_v3 as plans
from fund_research import paired_portfolio_protocol as directories

prepared = fixtures.prepared


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic main strategy attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def request_v3(request):
    return {
        **deepcopy(request),
        "evaluation_binding_id": "2" * 64,
        "minimum_buy_amount": "1.00",
        "signal_rule": {"mode": "disabled_baseline"},
    }


@pytest.fixture
def synthetic_ready(monkeypatch):
    # 仅在临时账本测试登记互斥；真实执行器和旧交易互斥仍需单独完成。
    monkeypatch.setattr(plans, "_source", lambda: "f" * 64)
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", True)
    monkeypatch.setattr(plans, "implementation_identity", lambda: {"fixture": "implementation"})
    monkeypatch.setattr(plans, "adapter_identity", lambda: {"fixture": "adapter"})


@pytest.mark.parametrize("old_version", ["v1", "v2"])
@pytest.mark.parametrize("first_version", ["old", "v3"])
def test_v3_and_older_registrations_block_overlapping_windows(
    prepared, synthetic_ready, old_version, first_version
):
    session, _, request = prepared

    def old(payload):
        if old_version == "v1":
            return legacy.register_main_strategy_plan(session, payload)
        return v2.register_main_strategy_plan(session, fixtures.request_v2(payload))

    def new(payload):
        return plans.register_main_strategy_plan(session, request_v3(payload))

    first, second = (old, new) if first_version == "old" else (new, old)
    assert first(request)["registration_status"] == "observed"
    with pytest.raises(ValueError, match="overlapping"):
        second(request)
    later = {
        **request,
        "start_at": request["end_at"],
        "end_at": (legacy._instant(request["end_at"]) + timedelta(days=10)).isoformat(),
    }
    assert second(later)["registration_status"] == "observed"


@pytest.mark.parametrize("old_version", ["v1", "v2"])
@pytest.mark.parametrize("first_version", ["old", "v3"])
def test_concurrent_v3_and_older_registrations_share_lock(
    prepared, synthetic_ready, old_version, first_version
):
    session, _, request = prepared
    entered, release = Event(), Event()

    def attempt(version):
        if version == "v3":
            return plans.register_main_strategy_plan(session, request_v3(request))
        if old_version == "v1":
            return legacy.register_main_strategy_plan(session, request)
        return v2.register_main_strategy_plan(session, fixtures.request_v2(request))

    def held_registration():
        with session.lock:
            entered.set()
            if not release.wait(timeout=10):
                raise AssertionError("registration barrier was not released")
            return attempt(first_version)

    other = "old" if first_version == "v3" else "v3"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(held_registration)
        try:
            assert entered.wait(timeout=10)
            with pytest.raises(Timeout):
                attempt(other)
        finally:
            release.set()
        assert future.result(timeout=15)["registration_status"] == "observed"
    with pytest.raises(ValueError, match="overlapping"):
        attempt(other)


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("side", ["buy", "sell"])
def test_historical_source_change_preserves_order_settlement(prepared, monkeypatch, version, side):
    session, clock, request = prepared
    register = (
        legacy.register_main_strategy_plan if version == "v1" else v2.register_main_strategy_plan
    )
    read = legacy.read_main_strategy_plan if version == "v1" else v2.read_main_strategy_plan
    payload = request if version == "v1" else fixtures.request_v2(request)
    plan = register(session, payload)["event"]
    events_before = deepcopy(
        session.ledger._read(legacy._EVENTS if version == "v1" else v2._EVENTS)
    )
    code = next(iter(session.funds))
    execution_day = (clock[0] + timedelta(days=1)).date()
    order = session.paper.submit_order(
        "sentiment",
        "historical-order",
        code,
        "buy",
        execution_day,
        session.funds[code].rules,
        amount="100",
    )
    if side == "sell":
        clock[0] += timedelta(days=1)
        first_history = [
            {
                "fund_code": code,
                "nav_date": execution_day.isoformat(),
                "nav": "1.0",
                "observed_at": clock[0].isoformat(),
            }
        ]
        session.paper.advance(first_history)
        clock[0] += timedelta(days=1)
        session.paper.advance(first_history)
        with closing(session.paper._connect()) as db:
            state = session.paper._load(db, "sentiment")
        lot = next(row for row in state["lots"] if row["buy_order_id"] == order["order_id"])
        execution_day = (clock[0] + timedelta(days=1)).date()
        order = session.paper.submit_order(
            "sentiment",
            "historical-sale",
            code,
            "sell",
            execution_day,
            session.funds[code].rules,
            units=lot["units"],
        )
    account = legacy._account

    def changed_account(*args):
        result = deepcopy(account(*args))
        result["historical_implementation_changed"] = True
        return result

    monkeypatch.setattr(legacy, "_account", changed_account)
    with pytest.raises(ValueError, match="changed|source differs"):
        read(session, plan["record_id"])

    def synthetic_fetch(fund_code):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)
        return pd.DataFrame(
            {
                "fund_code": fund_code,
                "nav_date": dates,
                "unit_nav": [1.0] * len(dates),
                "observed_at": clock[0].isoformat(),
                "source": "synthetic",
            }
        )

    session.fetcher = synthetic_fetch
    clock[0] += timedelta(days=1)
    session.refresh()
    clock[0] += timedelta(days=1)
    session.refresh()
    if side == "sell":
        clock[0] += timedelta(days=3)
        session.refresh()
    with closing(session.paper._connect()) as db:
        state = session.paper._load(db, "sentiment")
    stored = [row for row in state["orders"] if row["order_id"] == order["order_id"]]
    assert len(stored) == 1 and stored[0]["status"] == ("confirmed" if side == "buy" else "paid")
    if side == "buy":
        assert len([lot for lot in state["lots"] if lot["buy_order_id"] == order["order_id"]]) == 1
        assert Decimal(state["cash"]) == Decimal(state["initial_cash"]) - Decimal("100")
    else:
        assert Decimal(stored[0]["proceeds"]) == Decimal("100")
        assert Decimal(state["cash"]) == Decimal(state["initial_cash"])
    assert session.ledger._read(legacy._EVENTS if version == "v1" else v2._EVENTS) == events_before


def test_unready_executor_never_registers_plan(prepared, monkeypatch):
    from fund_research import main_strategy_atomic_executor as executor

    monkeypatch.setattr(executor, "MAIN_STRATEGY_EXECUTOR_READY", False)
    session, _, request = prepared
    before = {path.name: path.read_bytes() for path in session.ledger.root.glob("*.jsonl")}
    result = plans.register_main_strategy_plan(session, request_v3(request))
    assert result["status"] == "waiting"
    assert result["reason"] == "main_execution_implementation_unavailable"
    assert result["execution_authorized"] is False
    assert session.ledger._read(plans._EVENTS) == []
    assert {path.name: path.read_bytes() for path in session.ledger.root.glob("*.jsonl")} == before
    assert plans.read_main_strategy_plan(session, "0" * 64)["status"] == "unknown"


@pytest.mark.parametrize("minimum", ["0", "-1", "NaN", "Infinity"])
def test_minimum_must_be_positive_and_finite(prepared, minimum):
    _, _, request = prepared
    with pytest.raises(ValidationError):
        plans._parse({**request_v3(request), "minimum_buy_amount": minimum})


def test_signal_rule_freezes_selection_and_baseline_fallback(prepared):
    _, _, request = prepared
    payload = request_v3(request)
    disabled = plans._parse(payload)
    assert disabled.signal_rule.mode == "disabled_baseline"
    assert disabled.signal_rule.unavailable == "nav_baseline"
    assert disabled.signal_rule.evidence_conflict == "unknown"
    assert disabled.signal_rule.existing_decision == "preserve_identity"
    rolling = deepcopy(payload)
    rolling["candidate"]["unavailable_signal"] = "nav_baseline"
    rolling["signal_rule"] = {"mode": "rolling_exact_model_v1", "shadow_plan_id": "a" * 64}
    fixed = plans._parse(rolling)
    assert fixed.signal_rule.selection == "earliest_sync_then_evaluation_plan_id"
    assert fixed.signal_rule.model_migration == "new_precommitted_plan_required"
    for invalid in (
        {"mode": "rolling_exact_model_v1"},
        {"mode": "disabled_baseline", "shadow_plan_id": "a" * 64},
        {"mode": "rolling_exact_model_v1", "shadow_plan_id": "a" * 64, "unavailable": "hold"},
        {"mode": "rolling_exact_model_v1", "shadow_plan_id": "a" * 64, "selection": "newest"},
    ):
        with pytest.raises(ValidationError):
            plans._parse({**rolling, "signal_rule": invalid})
    rolling["candidate"]["unavailable_signal"] = "hold"
    with pytest.raises(ValidationError, match="fallback"):
        plans._parse(rolling)


def test_incomplete_implementation_never_claims_ready(tmp_path):
    source = tmp_path / "executor.py"
    with pytest.raises(ValueError, match="unavailable"):
        plans._ready_source(source, "READY", "execute")
    source.write_text("READY = False\ndef execute():\n    pass\n")
    with pytest.raises(ValueError, match="unavailable"):
        plans._ready_source(source, "READY", "execute")
    source.write_text("READY = True\ndef execute():\n    pass\n")
    assert len(plans._ready_source(source, "READY", "execute")) == 64
    source.write_text("READY = True\nREADY = True\ndef execute():\n    pass\n")
    with pytest.raises(ValueError, match="unavailable"):
        plans._ready_source(source, "READY", "execute")


def test_execution_identity_binds_order_and_signal_dependencies(monkeypatch):
    from fund_research import cli
    from fund_research import main_strategy_atomic_executor as executor
    from fund_research import main_strategy_atomic_guard as guard
    from fund_research import main_strategy_auto_route as auto_route
    from fund_research import main_strategy_cli_interlock as cli_interlock
    from fund_research import main_strategy_order_identity as order_identity
    from fund_research import main_strategy_rolling_action as rolling
    from fund_research import shadow_counterfactual_evaluation_signal as signal

    # 只模拟尚未完成的就绪门禁，保留真实模块字节与函数身份读取。
    source_identity = plans._source()
    monkeypatch.setattr(plans, "_source", lambda: source_identity)
    monkeypatch.setattr(plans, "_ready_source", lambda *_: "a" * 64)
    monkeypatch.setattr(executor, "MAIN_STRATEGY_EXECUTOR_READY", True)
    monkeypatch.setattr(guard, "MAIN_STRATEGY_GUARD_READY", True)
    monkeypatch.setattr(rolling, "MAIN_STRATEGY_ROLLING_READY", True)
    identity = plans.implementation_identity()
    assert identity["modules"]["main_strategy_order_identity"]
    assert identity["functions"]["main_strategy_order_identity.request_matches_order"]
    assert identity["functions"]["main_strategy_rolling_action._eligible_plan"]
    assert identity["functions"]["main_strategy_auto_route.select_route"]
    assert identity["functions"]["main_strategy_cli_interlock.require_legacy_cli_clear"]
    assert identity["functions"]["cli.forward_apply"]
    assert identity["signal_dependency_identity"] == signal._LOADED_SOURCE

    original = Path.read_bytes
    for module in (order_identity, auto_route, cli_interlock):
        helper = Path(module.__file__)

        def changed_bytes(path):
            value = original(path)
            return value + b"\n# synthetic change" if path == helper else value

        monkeypatch.setattr(Path, "read_bytes", changed_bytes)
        changed = plans.implementation_identity()
        assert (
            changed["modules"][module.__name__.rsplit(".", 1)[-1]]
            != identity["modules"][module.__name__.rsplit(".", 1)[-1]]
        )
        monkeypatch.setattr(Path, "read_bytes", original)

    cli_file = Path(cli.__file__)
    original_text = Path.read_text
    addition = '\n@app.command("synthetic-unrelated")\ndef unrelated_cli_command():\n    pass\n'

    def unrelated_cli_change(path):
        value = original(path)
        return value + addition.encode() if path == cli_file else value

    def unrelated_cli_text(path, *args, **kwargs):
        value = original_text(path, *args, **kwargs)
        return value + addition if path == cli_file else value

    monkeypatch.setattr(Path, "read_bytes", unrelated_cli_change)
    monkeypatch.setattr(Path, "read_text", unrelated_cli_text)
    assert plans.implementation_identity() == identity
    monkeypatch.setattr(Path, "read_bytes", original)
    monkeypatch.setattr(Path, "read_text", original_text)

    monkeypatch.setattr(signal, "_source_identity", lambda: {"synthetic": "changed"})
    with pytest.raises(ValueError, match="signal dependency changed"):
        plans.implementation_identity()


def test_incomplete_v3_event_blocks_overlapping_window(prepared):
    session, clock, request = prepared
    spec = plans._parse(request_v3(request))
    payload = plans._dump(spec)
    paired = {"comparison_start_at": (legacy._instant(clock[0]) + timedelta(hours=2)).isoformat()}
    basis = {
        "schema": "main_strategy_identity_v3",
        "plan": payload,
        "account": {},
        "sizing_identity": {},
        "paired_identity": paired,
        "adapter_identity": {},
        "implementation_identity": {},
    }
    identity = {
        "schema": plans._SCHEMA,
        "policy_id": plans._SCOPE,
        "fund_code": "all",
        "target_date": spec.start_at.astimezone(legacy._ZONE).date().isoformat(),
        "decision": {
            "observed_at": legacy._instant(clock[0]).isoformat(),
            "deadline": paired["comparison_start_at"],
        },
        **{key: value for key, value in basis.items() if key != "schema"},
        "strategy_id": directories._digest(basis),
        "source_sha256": "f" * 64,
    }
    event = {
        "event_id": str(uuid.uuid4()),
        "record_id": directories._digest(identity),
        "identity": identity,
        "recorded_at": legacy._instant(clock[0]).isoformat(),
    }
    event["event_sha256"] = directories._digest(event)
    session.ledger._append(plans._EVENTS, event)
    with pytest.raises(ValueError, match="overlapping"):
        plans.assert_no_overlap(session.ledger, spec, legacy._instant(clock[0]))
    later = {
        **request,
        "start_at": request["end_at"],
        "end_at": (legacy._instant(request["end_at"]) + timedelta(days=10)).isoformat(),
    }
    plans.assert_no_overlap(session.ledger, legacy._parse_plan(later), legacy._instant(clock[0]))


def test_runtime_cannot_change_interlock_readiness(prepared, monkeypatch):
    session, _, request = prepared
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", False)
    with pytest.raises(ValueError, match="source changed"):
        plans.register_main_strategy_plan(session, request_v3(request))
    assert session.ledger._read(plans._EVENTS) == []


def test_held_db_plan_verification_uses_supplied_connection(prepared, monkeypatch):
    session, clock, request = prepared
    spec = plans._parse(request_v3(request))
    monkeypatch.setattr(plans, "_source", lambda: "f" * 64)
    monkeypatch.setattr(plans, "implementation_identity", lambda: {"fixture": "implementation"})
    monkeypatch.setattr(plans, "adapter_identity", lambda: {"fixture": "adapter"})
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            now = legacy._instant(clock[0])
            paired = v2._precommit(session, spec, now)
            basis = {
                "schema": "main_strategy_identity_v3",
                "plan": plans._dump(spec),
                "account": legacy._account(session, db),
                "sizing_identity": v2.sizing_identity(),
                "paired_identity": paired,
                "adapter_identity": {"fixture": "adapter"},
                "implementation_identity": {"fixture": "implementation"},
            }
            identity = {
                "schema": plans._SCHEMA,
                "policy_id": plans._SCOPE,
                "fund_code": "all",
                "target_date": spec.start_at.astimezone(legacy._ZONE).date().isoformat(),
                "decision": {
                    "observed_at": now.isoformat(),
                    "deadline": paired["comparison_start_at"],
                },
                **{key: value for key, value in basis.items() if key != "schema"},
                "strategy_id": directories._digest(basis),
                "source_sha256": "f" * 64,
            }
            saved = proofs._save(
                session,
                plans._EVENTS,
                plans._OBSERVATIONS,
                plans._FINALS,
                identity,
                paired["comparison_start_at"],
                check,
                lambda: None,
            )
            assert saved["status"] == "observed"

            def forbidden_connect():
                raise AssertionError("held-db verification opened another account connection")

            monkeypatch.setattr(session.paper, "_connect", forbidden_connect)
            observed = plans.verify_plan_locked(
                session, db, saved["event"]["record_id"], now, check
            )
            assert observed["event"] == saved["event"]
            assert observed["status"] == "waiting"
            assert observed["execution_authorized"] is False
            monkeypatch.setattr(plans, "implementation_identity", lambda: {"fixture": "changed"})
            with pytest.raises(ValueError, match="dependencies changed"):
                plans.verify_plan_locked(session, db, saved["event"]["record_id"], now, check)
            db.rollback()
