"""在墙钟驱动的合成时钟下衡量三基金六建议截止前的交接。"""

import json
from datetime import datetime, timedelta
from time import perf_counter
from zoneinfo import ZoneInfo

import test_live

from fund_research import collection_dispatch, terra_handoff_live
from fund_research import sentiment_missing_apply as missing_apply
from fund_research import sentiment_missing_decision as missing
from fund_research import sentiment_missing_policy as missing_policy
from fund_research import shadow_advice_horizon_discovery as discovery
from fund_research import shadow_advice_horizon_protocol as plans
from fund_research.live import LiveSession


def test_three_fund_six_advice_before_real_elapsed_deadline(tmp_path):
    initial, clock, state = test_live.rig.__wrapped__(tmp_path)
    clock[0] = datetime(2025, 3, 3, 20, 28, tzinfo=ZoneInfo("Asia/Shanghai"))
    base = [clock[0], perf_counter()]

    def tick():
        return base[0] + timedelta(seconds=perf_counter() - base[1])

    def jump(target):
        assert target >= tick()
        base[:] = [target, perf_counter()]
        clock[0] = target

    original_fetch = initial.fetcher

    def fetch(code):
        clock[0] = tick()
        frame = original_fetch(code)
        frame["unit_nav"] = list(reversed(frame["unit_nav"].tolist()))
        frame["observed_at"] = tick().isoformat()
        return frame

    third = initial.settings.fund_codes[0].model_copy(
        update={"code": "000003", "user_code": "000003", "name": "000003"}
    )
    funds = [*initial.settings.fund_codes, third]
    codes = [fund.code for fund in funds]
    sell = {
        code: {
            "units": "10",
            "holding_days": 30,
            "cost_basis": "units_times_latest_nav",
            "assumption_source": "synthetic holding",
            "nav_source": "fixture",
        }
        for code in codes
    }
    settings = initial.settings.model_copy(
        update={
            "fund_codes": funds,
            "shadow_enabled": True,
            "shadow_buy_amounts": {code: "1000" for code in codes},
            "shadow_buy_sources": {code: "synthetic budget" for code in codes},
            "shadow_sell_policies": sell,
        }
    )
    live = LiveSession(settings, tmp_path, clock=tick, fetcher=fetch)
    live.initialize()
    start = datetime(2025, 3, 3, 20, 29, tzinfo=ZoneInfo("Asia/Shanghai"))
    policy = {
        "start_at": start,
        "end_date": (start + timedelta(days=30)).date(),
        "exit_submission_cutoff": "23:30",
        "funds": {
            code: {
                "rules": live.funds[code].rules.model_dump(mode="json"),
                "rule_sources": live.funds[code].rule_sources,
                "buy_amount": "1000",
                "buy_amount_source": "synthetic budget",
                "sell_holding": sell[code],
            }
            for code in codes
        },
    }
    registered = plans.register_protocol(live, policy)
    assert registered["status"] == "ready", registered
    fallback = missing_policy.register_missing_policy(
        live, {"start_at": start, "end_at": start + timedelta(days=30), "action": "baseline"}
    )
    assert fallback["status"] == "observed", fallback
    jump(datetime(2025, 3, 3, 20, 30, tzinfo=ZoneInfo("Asia/Shanghai")))
    t0 = perf_counter()
    live.cycle()
    print(f"PERF_CYCLE_SECONDS={perf_counter() - t0:.3f}", flush=True)
    cycle = json.loads((live.root / "cycle-latest.json").read_text())
    handoff = terra_handoff_live.freeze(live, {"search": 2, "open": 1, "read": 1})
    dispatch_start = tick()
    plan = collection_dispatch.freeze_dispatch(
        live.ledger,
        handoff_plan_id=handoff["plan_id"],
        output_root=tmp_path / "collection",
        join_deadline=dispatch_start + timedelta(seconds=30),
        information_cutoff=dispatch_start + timedelta(seconds=60),
        workers=[
            {
                "worker_id": "web",
                "scope": "open sources",
                "output_dir": str(tmp_path / "collection" / "web"),
                "budget": {"search": 2, "open": 1, "read": 1},
            }
        ],
    )
    current = tick()
    if current < dispatch_start + timedelta(seconds=60):
        jump(dispatch_start + timedelta(seconds=60))
    for code in codes:
        started = perf_counter()
        decision = missing.freeze_missing_decision(
            live,
            policy_id=fallback["event"]["record_id"],
            cycle_id=cycle["registry"]["cycle_id"],
            fund_code=code,
            dispatch_id=plan["dispatch_id"],
        )
        assert decision["status"] == "observed", decision
        applied = missing_apply.apply_missing_decision(live, decision["event"]["record_id"])
        assert applied["status"] == "blocked", applied
        print(f"PERF_FALLBACK fund={code} seconds={perf_counter() - started:.3f}", flush=True)
    started = perf_counter()
    result = discovery.discover_registered_advice(live)
    print(
        f"PERF_DISCOVERY items={len(result.get('items', []))} seconds={perf_counter() - started:.3f} now={tick().isoformat()} deadline={cycle['deadline']}",
        flush=True,
    )
    assert result["status"] == "observed", result
    rows = [row for row in result["items"] if row.get("action") == "sell"]
    assert len(rows) == 6, rows
    assert all(row["status"] == "ready" and row.get("control_id") for row in rows), rows
    assert tick() < datetime.fromisoformat(cycle["deadline"])
    print(f"PERF_TOTAL_SECONDS={perf_counter() - t0:.3f}", flush=True)
