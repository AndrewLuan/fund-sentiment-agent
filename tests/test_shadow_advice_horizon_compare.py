"""离线验证卖出建议与持有对照的到账收益差。"""

import inspect
import json
import sqlite3
from datetime import datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo

import pandas as pd
from test_shadow_advice_horizon_control import sell_binding as sell_binding
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import provisional_paired_refresh as nav_batches
from fund_research import shadow_advice_horizon_compare as comparison
from fund_research import shadow_advice_horizon_control as controls
from fund_research import shadow_advice_horizon_control_execution as control_exit
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research import shadow_advice_horizon_schedule as schedules
from fund_research.paper import _offset
from fund_research.shadow import ShadowStore


def test_paid_sell_and_holding_control_compare_same_assumed_cost(sell_binding, monkeypatch):
    live, saved = sell_binding
    item = saved["event"]["identity"]["binding"]
    created = controls.create_control(live, saved["binding_id"])
    assert created["status"] == "created"
    policy = protocols._policy(
        protocols.read_historical_protocol(live, item["protocol_id"])["event"]["identity"]["policy"]
    )
    rules = policy.funds[item["fund_code"]].rules
    clock = live._synthetic_control_clock
    store = ShadowStore(live.root / "shadow.sqlite3", clock=live.clock).paper

    def fetch(code):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)
        return pd.DataFrame(
            {
                "fund_code": code,
                "nav_date": dates,
                "unit_nav": [1 + (day.toordinal() % 1000) / 1000 for day in dates],
                "observed_at": clock[0].isoformat(),
                "source": "synthetic",
            }
        )

    live.fetcher = fetch

    def capture(day):
        clock[0] = datetime.combine(day, time(20, 30), ZoneInfo("Asia/Shanghai"))
        batch = live._capture_refresh_history()[3]
        store.advance(
            nav_batches._read_batch(live, batch, policy.funds, live.clock())[1], record_equity=False
        )
        return batch

    original_day = datetime.fromisoformat(item["target_date"]).date()
    sale_batch = capture(original_day)
    capture(_offset(original_day, rules.redemption_payment_sessions, rules))
    first = datetime.fromisoformat(
        schedules.schedule(live, saved["binding_id"])["first_submission_date"]
    ).date()
    current_batch = capture(first)
    order = control_exit.submit_control_exit(live, saved["binding_id"], current_batch=current_batch)
    assert order["status"] == "submitted"
    target = datetime.fromisoformat(order["completion_event"]["identity"]["target_date"]).date()
    control_sale_batch = capture(target)
    pending = comparison.compare_paid_sell(
        live, saved["binding_id"], sale_batch=sale_batch, control_sale_batch=control_sale_batch
    )
    assert pending["status"] == "waiting" and pending["reason"] == "holding_control_payment_pending"
    capture(_offset(target, rules.redemption_payment_sessions, rules))
    result = comparison.compare_paid_sell(
        live, saved["binding_id"], sale_batch=sale_batch, control_sale_batch=control_sale_batch
    )
    assert result["status"] == "observed"
    values = result["comparison"]
    assert Decimal(values["sell_minus_hold_exact"]) == Decimal(
        values["sell_now_net_profit_exact"]
    ) - Decimal(values["hold_then_sell_net_profit_exact"])
    assert values["assumed_cost_exact"] == result["original_sale"]["assumed_cost_exact"]
    assert (
        result["included_in_main_account_win_rate"] is False
        and result["training_eligible"] is False
    )
    # 比较计算后删除对照创建及退出的真实同步观察，不能继续输出收益差。
    proof_paths = [
        live.ledger.root / f"{name}_sync_observations.jsonl"
        for name in (control_exit._ORDER_FINALS, control_exit._FINALS, controls._CREATION_FINALS)
    ]
    saved_proofs = [path.read_bytes() for path in proof_paths]
    original_clock = live.clock
    removed = []

    def clock_with_removed_proofs():
        frame = inspect.currentframe().f_back
        if (
            frame.f_code.co_name == "compare_paid_sell"
            and "hold_profit" in frame.f_locals
            and "after" not in frame.f_locals
            and not removed
        ):
            for path in proof_paths:
                path.unlink()
            removed.append(True)
        return original_clock()

    with monkeypatch.context() as patch:
        patch.setattr(live, "clock", clock_with_removed_proofs)
        assert (
            comparison.compare_paid_sell(
                live,
                saved["binding_id"],
                sale_batch=sale_batch,
                control_sale_batch=control_sale_batch,
            )["status"]
            == "unknown"
        )
    assert removed
    for path, content in zip(proof_paths, saved_proofs, strict=True):
        path.write_bytes(content)
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        raw = db.execute(
            "SELECT state FROM accounts WHERE id=?", (created["control_id"],)
        ).fetchone()[0]
        state = json.loads(raw)
        state["cash"] = "999999"
        db.execute(
            "UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), created["control_id"])
        )
    assert (
        comparison.compare_paid_sell(
            live, saved["binding_id"], sale_batch=sale_batch, control_sale_batch=control_sale_batch
        )["status"]
        == "unknown"
    )
