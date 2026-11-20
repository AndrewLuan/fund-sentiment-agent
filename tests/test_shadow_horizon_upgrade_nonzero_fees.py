# 功能概述：离线验证影子持仓跨源码版本、进程重启及非零费率的结算。
# 主要职责：两个新 Python 进程分别创建已提交卖单和模拟非语义源码升级后的重试、刷新。
# 代码库关系：复用 horizon 协议/绑定、真实模拟订单、LiveSession.refresh 和项目测试夹具。
# 输入输出与副作用：仅操作 pytest 临时目录和合成净值；子进程禁用网络，源码文件不变。

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

CREATE_PENDING = r"""
import json, socket, sqlite3, sys
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, "tests")
socket.socket.connect = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("network blocked"))
socket.socket.connect_ex = socket.socket.connect
import test_live
from test_shadow_advice_horizon_binding import bound
from test_shadow_advice_horizon_execution import _ready
from fund_research import shadow_advice_horizon_execution as execution
from fund_research.paper import FeeBand

root = Path(sys.argv[1]).resolve()
live, clock, synthetic = test_live.rig.__wrapped__(root)
funds = []
for fund in live.funds.values():
    rules = fund.rules.model_copy(update={
        "purchase_fee_rate": Decimal("0.01"),
        "redemption_fee_bands": [FeeBand(max_days=None, fee_rate=Decimal("0.015"))],
    })
    funds.append(fund.model_copy(update={"rules": rules}))
codes = [fund.code for fund in funds]
sell = {code: {"units": "10", "holding_days": 30,
               "cost_basis": "units_times_latest_nav", "assumption_source": "synthetic holding",
               "nav_source": "synthetic nav"} for code in codes}
live.settings = live.settings.model_copy(update={
    "fund_codes": funds, "shadow_enabled": True,
    "shadow_buy_amounts": {code: "1000" for code in codes},
    "shadow_buy_sources": {code: "synthetic budget" for code in codes},
    "shadow_sell_policies": sell,
})
live.funds = {fund.code: fund for fund in funds}
live._synthetic_fetch_state = synthetic
live.initialize()
start = (clock[0] + timedelta(days=1)).replace(hour=20, minute=30, second=0, microsecond=0)
policy = {"start_at": start.isoformat(), "end_date": (start + timedelta(days=30)).date().isoformat(),
          "exit_submission_cutoff": "20:45:00", "funds": {
              code: {"rules": live.funds[code].rules.model_dump(mode="json"),
                     "rule_sources": live.funds[code].rule_sources, "buy_amount": "1000",
                     "buy_amount_source": "synthetic budget", "sell_holding": sell[code]}
              for code in codes}}
bundle = bound.__wrapped__((live, clock, policy))
live, saved, entry, current = _ready(bundle)
item = saved["event"]["identity"]["binding"]
result = execution.submit_exit(live, saved["binding_id"], entry_batch=entry, current_batch=current)
assert result["status"] == "submitted", result
with sqlite3.connect(live.root / "shadow.sqlite3") as db:
    state = json.loads(db.execute("SELECT state FROM accounts WHERE id=?", (item["scenario_id"],)).fetchone()[0])
buy = next(row for row in state["orders"] if row["order_id"] == item["order_id"])
sell_order = next(row for row in state["orders"] if row["order_id"] == result["order_id"])
assert buy["status"] == "confirmed" and Decimal(buy["fee"]) > 0
assert sell_order["status"] == "pending" and sell_order["rules"] == buy["rules"]
(root / "settings.json").write_text(live.settings.model_dump_json())
(root / "meta.json").write_text(json.dumps({
    "binding": saved["binding_id"], "scenario": item["scenario_id"], "origin": item["origin"],
    "buy_id": buy["order_id"], "sell_id": sell_order["order_id"], "rules": sell_order["rules"],
    "entry": entry, "current": current, "clock": clock[0].isoformat(),
}))
print("RESULT:" + json.dumps({"buy_fee": buy["fee"], "sell_status": sell_order["status"]}))
"""

RESTART_AND_SETTLE = r"""
import json, socket, sqlite3, sys
from datetime import datetime, time, timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from zoneinfo import ZoneInfo

socket.socket.connect = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("network blocked"))
socket.socket.connect_ex = socket.socket.connect
original_read = Path.read_bytes
target = Path.cwd() / "src/fund_research/main_strategy_policy.py"
def changed(path):
    raw = original_read(path)
    return raw + b"\n# synthetic nonsemantic maintenance comment\n" if path == target else raw
Path.read_bytes = changed

import pandas as pd
from fund_research.live import LiveSession, LiveSettings
from fund_research.paper import ALLOCATION_CONTEXT, _offset
from fund_research import shadow_advice_horizon_binding as binding
from fund_research import shadow_advice_horizon_execution as execution

root = Path(sys.argv[1]).resolve()
meta = json.loads((root / "meta.json").read_text())
settings = LiveSettings.model_validate_json((root / "settings.json").read_text())
instant = [datetime.fromisoformat(meta["clock"])]
def clock():
    value = instant[0]
    instant[0] += timedelta(microseconds=1)
    return value
def fetch(code):
    dates = pd.bdate_range(end=instant[0].date(), periods=25)
    return pd.DataFrame({"fund_code": code, "nav_date": dates,
                         "unit_nav": [1 + (d.toordinal() % 1000) / 1000 for d in dates],
                         "observed_at": instant[0].isoformat(), "source": "synthetic"})
live = LiveSession(settings, root, clock=clock, fetcher=fetch)
proof = binding.read_binding(live, meta["binding"])
assert proof["status"] == "ready", proof
assert proof["event"]["identity"]["binding"]["origin"] == meta["origin"] == "frequency"
result = execution.submit_exit(live, meta["binding"], entry_batch=meta["entry"], current_batch=meta["current"])
assert result["status"] == "submitted" and not result["created"], result
assert result["order_id"] == meta["sell_id"]
def account():
    with sqlite3.connect(live.root / "shadow.sqlite3") as db:
        return json.loads(db.execute("SELECT state FROM accounts WHERE id=?", (meta["scenario"],)).fetchone()[0])
def selected(state, order_id):
    return next(row for row in state["orders"] if row["order_id"] == order_id)
pending = selected(account(), meta["sell_id"])
assert pending["status"] == "pending" and pending["rules"] == meta["rules"]
target_day = datetime.fromisoformat(pending["execution_date"]).date()
rules = live.funds[pending["fund_code"]].rules
instant[0] = datetime.combine(target_day, time(20, 30), ZoneInfo("Asia/Shanghai"))
live.refresh()
assert selected(account(), meta["sell_id"])["status"] == "executed"
pay_day = _offset(target_day, rules.redemption_payment_sessions, rules)
instant[0] = datetime.combine(pay_day, time(20, 30), ZoneInfo("Asia/Shanghai"))
live.refresh()
state = account()
sale = selected(state, meta["sell_id"])
buy = selected(state, meta["buy_id"])
assert sale["status"] == "paid" and sale["rules"] == meta["rules"]
assert len([o for o in state["orders"] if o["side"] == "sell"]) == 1
with localcontext(ALLOCATION_CONTEXT):
    amount = Decimal(buy["amount"])
    expected_buy_fee = amount - amount / (1 + Decimal("0.01"))
    gross = sum((Decimal(part["gross_exact"]) for part in sale["allocations"]), Decimal(0))
    expected_sell_fee = sum((Decimal(part["gross_exact"]) * Decimal("0.015") for part in sale["allocations"]), Decimal(0))
    assert Decimal(buy["fee"]) == expected_buy_fee > 0
    assert Decimal(sale["fee"]) == expected_sell_fee > 0
    assert Decimal(sale["proceeds"]) == gross - expected_sell_fee
print("RESULT:" + json.dumps({"buy_fee": buy["fee"], "sell_fee": sale["fee"], "net": sale["proceeds"]}))
"""


def _run(source, root):
    result = subprocess.run(
        [sys.executable, "-u", "-c", source, str(root)],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    lines = [
        line.removeprefix("RESULT:")
        for line in result.stdout.splitlines()
        if line.startswith("RESULT:")
    ]
    assert len(lines) == 1, result.stdout
    return json.loads(lines[0])


def test_existing_sell_survives_nonsemantic_upgrade_with_nonzero_fees(tmp_path):
    before = _run(CREATE_PENDING, tmp_path)
    after = _run(RESTART_AND_SETTLE, tmp_path)
    assert before["sell_status"] == "pending"
    assert Decimal(before["buy_fee"]) == Decimal(after["buy_fee"]) > 0
    assert Decimal(after["sell_fee"]) > 0 and Decimal(after["net"]) > 0
