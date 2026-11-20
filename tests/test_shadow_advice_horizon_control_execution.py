"""离线验证卖出建议持有对照的固定期限赎回事务。"""

import sqlite3
from pathlib import Path

import pytest
from test_shadow_advice_horizon_control import sell_binding as sell_binding
from test_shadow_advice_horizon_control_check import _ready
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_control_execution as execution


def test_public_control_exit_submits_once(sell_binding):
    live, saved, created, batch = _ready(sell_binding)
    result = execution.submit_control_exit(live, saved["binding_id"], current_batch=batch)
    assert result["status"] == "submitted" and result["created"]
    assert result["order_state_observation"] == {"value": "pending", "authentication": "unverified"}
    repeated = execution.submit_control_exit(live, saved["binding_id"], current_batch=batch)
    assert repeated["status"] == "submitted" and not repeated["created"]
    assert repeated["order_id"] == result["order_id"]


@pytest.mark.parametrize("removed", ["current_nav", "control_proof", "binding_proof", "plan_proof"])
def test_control_exit_retains_order_and_unknown_when_write_evidence_disappears(
    sell_binding, monkeypatch, removed
):
    live, saved, created, batch = _ready(sell_binding)
    item = saved["event"]["identity"]["binding"]
    nav = Path(
        next(
            row["snapshot"]["path"]
            for row in batch["results"]
            if row["fund_code"] == item["fund_code"]
        )
    )
    append = live.ledger._append

    def remove(name, row):
        result = append(name, row)
        if name == execution._ORDERS:
            if removed == "current_nav":
                nav.unlink()
            elif removed == "control_proof":
                (live.ledger.root / "shadow_advice_holding_control_creations.jsonl").unlink()
            elif removed == "binding_proof":
                (live.ledger.root / "shadow_advice_horizon_bindings.jsonl").unlink()
            else:
                (live.ledger.root / "shadow_advice_horizon_protocols.jsonl").unlink()
        return result

    monkeypatch.setattr(live.ledger, "_append", remove)
    first = execution._submit_control_exit(live, saved["binding_id"], current_batch=batch)
    assert first["status"] == "unknown" and first["reason"] == "control_exit_observation_failed"
    monkeypatch.setattr(live.ledger, "_append", append)
    again = execution._submit_control_exit(live, saved["binding_id"], current_batch=batch)
    assert (
        again["status"] == "unknown"
        and again["reason"] == "in_process_control_exit_observation_uncertain"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        assert (
            db.execute(
                "SELECT count(*) FROM requests WHERE account=?", (created["control_id"],)
            ).fetchone()[0]
            == 1
        )
