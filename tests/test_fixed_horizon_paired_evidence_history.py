"""离线验证固定策略运行期只接受具有订单与现金证明的载体状态。"""

import json
import socket
import sqlite3

import pytest
from test_fixed_horizon_paired_evidence import fixed as fixed
from test_fixed_horizon_paired_executor import execution as execution
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared
from test_provisional_liquidation_terms import controlled as controlled
from test_provisional_paired_control import ticking_prepared as ticking_prepared

from fund_research import fixed_horizon_paired_evidence as evidence
from fund_research import fixed_horizon_paired_executor as executor
from fund_research import provisional_paired_daily as daily
from fund_research import provisional_trade_cases as cases


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic test attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


def test_only_proven_existing_orders_can_pass_running_carrier_check(execution, fixed):
    live, _, path = execution
    initialized, policy_data = fixed[2:]
    policy = evidence.mapping.FixedHorizonPairedPolicy.model_validate(policy_data)
    carrier_id = initialized["protocol"]["protocol_id"]
    first = executor.apply_fixed_action(live, path, policy_id="policy", action_id="action")
    assert first["observation_status"] == "observed"

    def carrier(history_policy_id):
        with (
            live.lock,
            live.ledger.lock,
            cases._reserve_account(live) as reserved,
            daily._paired_database(path, live.clock) as (db, view, _check),
        ):
            return evidence._carrier(
                live,
                path,
                carrier_id,
                reserved,
                db,
                view,
                policy,
                history_policy_id=history_policy_id,
            )

    with pytest.raises(ValueError, match="requests already exist"):
        carrier(None)
    assert carrier("policy")["protocol"]["protocol_id"] == carrier_id
    with pytest.raises(ValueError, match="carrier or policy mismatch"):
        carrier("other-policy")

    with sqlite3.connect(path) as db:
        account_id, raw = db.execute("SELECT id, state FROM accounts LIMIT 1").fetchone()
        state = json.loads(raw)
        state["cash"] = str(float(state["cash"]) + 1)
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account_id))
    with pytest.raises(ValueError, match="cash or accumulated fees mismatch"):
        carrier("policy")
