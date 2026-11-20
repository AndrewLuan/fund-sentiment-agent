"""离线验证影子买入建议到账净利与原件、现金守恒。"""

import inspect
import json
import sqlite3
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_execution import _ready
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import provisional_paired_refresh as nav_batches
from fund_research import shadow_advice_horizon_audit as audit
from fund_research import shadow_advice_horizon_execution as execution
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research.paper import _offset
from fund_research.shadow import ShadowStore


def test_paid_buy_net_profit_requires_raw_nav_and_cash_conservation(bound, monkeypatch):
    live, saved, entry, current = _ready(bound)
    submitted = execution._submit_exit(
        live, saved["binding_id"], entry_batch=entry, current_batch=current
    )
    item = saved["event"]["identity"]["binding"]
    plan = protocols.read_historical_protocol(live, item["protocol_id"])
    policy = protocols._policy(plan["event"]["identity"]["policy"])
    rules = policy.funds[item["fund_code"]].rules
    target = datetime.fromisoformat(submitted["completion_event"]["identity"]["target_date"]).date()
    store = ShadowStore(live.root / "shadow.sqlite3", clock=live.clock).paper
    clock = bound[1]

    def capture(day):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        batch = live._capture_refresh_history()[3]
        store.advance(
            nav_batches._read_batch(live, batch, policy.funds, live.clock())[1], record_equity=False
        )
        return batch

    sale_batch = capture(target)
    assert (
        audit.audit_paid_buy(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "waiting"
    )
    capture(_offset(target, rules.redemption_payment_sessions, rules))
    result = audit.audit_paid_buy(live, saved["binding_id"], sale_batch=sale_batch)
    assert result["status"] == "observed" and result["label"]["outcome"] == "profit"
    assert result["included_in_main_account_win_rate"] is False
    assert result["training_eligible"] is False
    assert result["accounting"]["net_profit"] == result["label"]["net_profit_exact"]
    # 模拟账户未变、最终收益计算后订单完成观察被其他进程删除。
    proof_path = live.ledger.root / f"{execution._FINALS}_sync_observations.jsonl"
    original_proof = proof_path.read_bytes()
    real_clock = live.clock
    removed = []

    def clock_with_removed_proof():
        frame = inspect.currentframe().f_back
        if frame.f_code.co_name == "audit_paid_buy" and "amounts" in frame.f_locals and not removed:
            proof_path.unlink()
            removed.append(True)
        return real_clock()

    with monkeypatch.context() as patch:
        patch.setattr(live, "clock", clock_with_removed_proof)
        assert (
            audit.audit_paid_buy(live, saved["binding_id"], sale_batch=sale_batch)["status"]
            == "unknown"
        )
    assert removed
    proof_path.write_bytes(original_proof)
    with monkeypatch.context() as patch:
        patch.setattr(audit, "_implementation", lambda: "forged")
        patch.setattr(audit, "_nav", lambda *args, **kwargs: {})
        assert (
            audit.audit_paid_buy(live, saved["binding_id"], sale_batch=sale_batch)["status"]
            == "unknown"
        )
    uncertain = (str(live.ledger.root.absolute()), saved["binding_id"])
    execution._UNCERTAIN.add(uncertain)
    try:
        assert (
            audit.audit_paid_buy(live, saved["binding_id"], sale_batch=sale_batch)["status"]
            == "unknown"
        )
    finally:
        execution._UNCERTAIN.discard(uncertain)
    current_path = Path(
        next(
            row["snapshot"]["path"]
            for row in current["results"]
            if row["fund_code"] == item["fund_code"]
        )
    )
    original_snapshot = current_path.read_bytes()
    current_path.unlink()
    assert (
        audit.audit_paid_buy(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "unknown"
    )
    current_path.write_bytes(original_snapshot)
    scenario = item["scenario_id"]
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute("SELECT state FROM accounts WHERE id=?", (scenario,)).fetchone()[0]
        state = json.loads(raw)
        state["cash"] = "999999"
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), scenario))
    assert (
        audit.audit_paid_buy(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "unknown"
    )
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        db.execute("UPDATE accounts SET state=? WHERE id=?", (raw, scenario))
    path = Path(
        next(
            row["snapshot"]["path"]
            for row in sale_batch["results"]
            if row["fund_code"] == item["fund_code"]
        )
    )
    path.unlink()
    assert (
        audit.audit_paid_buy(live, saved["binding_id"], sale_batch=sale_batch)["status"]
        == "unknown"
    )
