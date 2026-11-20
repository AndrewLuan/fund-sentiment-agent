"""真实 V3 计划记录和源码契约；配对输入为隔离合成替身。"""

import hashlib
import socket
import subprocess
import sys

import pytest
import test_main_strategy_policy_v2 as fixtures
from test_main_strategy_policy_v3 import request_v3

from fund_research import main_strategy_atomic_executor as executor
from fund_research import main_strategy_atomic_guard as guard
from fund_research import main_strategy_policy_v3 as plans
from fund_research import main_strategy_rolling_action as rolling
from fund_research import main_strategy_v3_history_contract as contract

prepared = fixtures.prepared


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic V3 plan attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def recorded_v3_plan(prepared, monkeypatch):
    live, clock, request = prepared
    source_identity = plans._source()
    monkeypatch.setattr(plans, "_LEGACY_INTERLOCK_READY", True)
    monkeypatch.setattr(plans, "_source", lambda: source_identity)
    monkeypatch.setattr(
        plans, "_ready_source", lambda path, *_: hashlib.sha256(path.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(executor, "MAIN_STRATEGY_EXECUTOR_READY", True)
    monkeypatch.setattr(guard, "MAIN_STRATEGY_GUARD_READY", True)
    monkeypatch.setattr(rolling, "MAIN_STRATEGY_ROLLING_READY", True)
    result = plans.register_main_strategy_plan(live, request_v3(request))
    assert result["registration_status"] == "observed", result
    return live, clock, result


def test_registered_plan_archives_actual_sources(recorded_v3_plan):
    live, _, result = recorded_v3_plan
    identity = result["event"]["identity"]
    implementation = identity["implementation_identity"]
    verified = contract.verify_contract(
        implementation["history_contract"], identity["source_sha256"], implementation["modules"]
    )
    assert verified["status"] == "supported"
    events, observations, finals = plans._records(live.ledger, live.clock())
    event_id = result["event"]["event_id"]
    assert events[event_id] == result["event"]
    assert event_id in observations and event_id in finals


@pytest.mark.parametrize("change", ["unrelated", "critical"])
def test_recorded_plan_reopens_after_source_change(recorded_v3_plan, change):
    live, clock, result = recorded_v3_plan
    script = r"""
import socket, sys
from datetime import datetime, timedelta
from pathlib import Path
from fund_research.ledger import Ledger
from fund_research import main_strategy_policy_v3 as plans
from fund_research import main_strategy_v3_history_contract as contract

def blocked(*args, **kwargs):
    raise AssertionError("network forbidden")
socket.socket.connect = blocked
socket.socket.connect_ex = blocked
original = Path.read_text
def changed(path, *args, **kwargs):
    value = original(path, *args, **kwargs)
    if path.name == "main_strategy_policy_v3.py":
        if sys.argv[4] == "unrelated":
            value += "\ndef unrelated_helper_added_after_plan():\n    return 42\n"
        else:
            old = "def _parse(value):\n    legacy._model_integrity()"
            assert old in value
            value = value.replace(old, "def _parse(value):\n    pass", 1)
    return value
Path.read_text = changed
events, observations, finals = plans._records(
    Ledger(Path(sys.argv[1])), datetime.fromisoformat(sys.argv[3]) + timedelta(days=3)
)
event = events[sys.argv[2]]
assert sys.argv[2] in observations and sys.argv[2] in finals
identity = event["identity"]
implementation = identity["implementation_identity"]
try:
    result = contract.verify_contract(
        implementation["history_contract"], identity["source_sha256"], implementation["modules"]
    )
except ValueError:
    assert sys.argv[4] == "critical"
else:
    assert sys.argv[4] == "unrelated" and result["status"] == "supported"
"""
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(live.ledger.root),
            result["event"]["event_id"],
            clock[0].isoformat(),
            change,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert process.returncode == 0, process.stderr
