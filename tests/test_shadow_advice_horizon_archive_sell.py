"""离线验证卖出建议和持有对照的到账归档。"""

from datetime import datetime, time, timedelta
from time import perf_counter
from zoneinfo import ZoneInfo

import pandas as pd
from test_shadow_advice_horizon_control import sell_binding as sell_binding
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import provisional_paired_refresh as nav_batches
from fund_research import shadow_advice_horizon_archive as archive
from fund_research import shadow_advice_horizon_control as controls
from fund_research import shadow_advice_horizon_control_execution as control_exit
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research import shadow_advice_horizon_schedule as schedules
from fund_research.paper import _offset
from fund_research.shadow import ShadowStore


def test_paid_sell_comparison_archive(sell_binding):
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
    pending = archive.record_sell_comparison(
        live, saved["binding_id"], sale_batch=sale_batch, control_sale_batch=control_sale_batch
    )
    assert pending["status"] == "waiting"
    capture(_offset(target, rules.redemption_payment_sessions, rules))
    start = perf_counter()
    result = archive.record_sell_comparison(
        live, saved["binding_id"], sale_batch=sale_batch, control_sale_batch=control_sale_batch
    )
    print(f"SELL_ARCHIVE_SECONDS={perf_counter() - start:.3f}")
    assert result["status"] == "observed", result
    assert result["training_eligible"] is False
    assert result["included_in_main_account_win_rate"] is False
    loaded = archive.read_latest(
        live,
        saved["binding_id"],
        kind="sell_comparison",
        before=live.clock() + timedelta(seconds=1),
    )
    assert loaded["status"] == "observed", loaded
    assert loaded["event"] == result["event"]
