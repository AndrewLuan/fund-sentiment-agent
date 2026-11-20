"""离线核对订单净值批次定位与刷新交接。"""

import json
import sqlite3
from pathlib import Path

from test_shadow_advice_horizon_binding import bound as bound
from test_shadow_advice_horizon_execution import _ready
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_batches as batches
from fund_research import shadow_advice_horizon_protocol as plans
from fund_research.paper import PaperStore


def test_find_entry_batch_and_reject_damaged_capture(bound):
    live, saved, entry, current = _ready(bound)
    item = saved["event"]["identity"]["binding"]
    plan = plans.read_historical_protocol(live, item["protocol_id"])
    policy = plans._policy(plan["event"]["identity"]["policy"])
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        state = PaperStore._load(db, item["scenario_id"])
    order = next(row for row in state["orders"] if row["order_id"] == item["order_id"])
    result = batches.find_order_batch(live, policy, item, order)
    assert result["status"] == "available", result
    assert result["batch"] == entry
    unrelated = live.root / "nav-captures" / ("f" * 32)
    unrelated.mkdir()
    (unrelated / (("0" * 64) + ".bin")).write_bytes(b"synthetic unrelated damage")
    partial = batches.find_order_batch(live, policy, item, order)
    assert partial["status"] == "available" and partial["batch"] == entry
    assert partial["relevant_match"] == "verified_against_order_and_version_chain"
    assert partial["directory_search_completeness"] == "unknown"
    assert partial["errors"][0]["batch_id"] == unrelated.name
    report = live.root / "report.json"
    report.write_text(json.dumps({"refresh_batch": current}))
    latest = batches.latest_refresh_batch(live)
    assert latest["status"] == "available" and latest["batch"] == current
    path = Path(entry["manifest"]["path"])
    original = path.read_bytes()
    path.write_bytes(b"corrupt")
    assert batches.find_order_batch(live, policy, item, order)["status"] == "unknown"
    path.write_bytes(original)
