# 功能概述：以临时 Ledger 验证配对组合前向协议及追加版本链。
# 主要职责：检查未来登记、幂等、变更、损坏、冻结三基金与待认证身份。
# 代码库关系：复用 Ledger 和配对协议模型；不调用行情、账户或订单逻辑。
# 输入输出与副作用：全部使用临时路径与合成规则，异常不修复或覆盖原账本。

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from fund_research.ledger import Ledger
from fund_research.paired_portfolio_protocol import register, replay


def protocol():
    identity = dict(identity="declared", sha256="a" * 64)
    rules = dict(
        calendar="XNYS",
        purchase_fee_rate="0",
        redemption_fee_bands=[dict(max_days=None, fee_rate="0")],
        confirmation_sessions=1,
        redemption_available_sessions=1,
        redemption_payment_sessions=1,
    )
    return dict(
        group="test",
        candidate_model=identity,
        baseline_method=identity,
        candidate_action_rule=identity,
        baseline_action_rule=identity,
        funds={
            code: dict(initial_budget="1000", rules=deepcopy(rules))
            for code in ("003096", "022653", "023520")
        },
        start_at="2027-01-02T00:00:00+00:00",
        end_date="2027-03-01",
        observation_cutoff="20:45:00",
        timezone="Asia/Shanghai",
        thresholds=dict(
            min_completed=20,
            min_dates=10,
            min_excess_return="0",
            max_drawdown="0.2",
            max_unknown_fraction="0.1",
        ),
    )


def test_idempotence_versions_and_no_account(tmp_path):
    now = [datetime(2027, 1, 1, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path, clock=lambda: now[0])
    first = register(ledger, protocol())
    repeat = register(ledger, protocol())
    assert first["created"] and not repeat["created"] and first["event_id"] == repeat["event_id"]
    updated = protocol()
    updated["thresholds"]["min_dates"] = 11
    second = register(ledger, updated)
    assert second["version"] == 2 and second["previous_event_id"] == first["event_id"]
    assert replay(ledger)["identity_status"] == "unavailable"
    assert not (tmp_path / "paper.sqlite3").exists()
    now[0] += timedelta(days=2)
    assert not register(ledger, updated)["created"]
    with pytest.raises(ValueError, match="precede"):
        register(ledger, protocol())


def test_invalid_scope_time_and_truncated_chain(tmp_path):
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    ledger = Ledger(tmp_path, clock=lambda: now)
    data = protocol()
    data["funds"].pop("003096")
    with pytest.raises(ValueError):
        register(ledger, data)
    data = protocol()
    data["start_at"] = now.isoformat()
    with pytest.raises(ValueError, match="precede"):
        register(ledger, data)
    register(ledger, protocol())
    path = tmp_path / "paired_portfolio_protocols.jsonl"
    with path.open("a") as handle:
        handle.write('{"partial":')
    before = path.read_bytes()
    with pytest.raises(ValueError):
        replay(ledger)
    assert path.read_bytes() == before


def test_same_content_concurrent_is_one_event(tmp_path):
    ledger = Ledger(tmp_path, clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    with ThreadPoolExecutor(max_workers=3) as pool:
        events = list(pool.map(lambda _: register(ledger, protocol()), range(3)))
    assert sum(e["created"] for e in events) == 1 and len(replay(ledger)["events"]) == 1


def test_version_bool_rejected_and_zero_opportunity_window(tmp_path):
    import json

    from fund_research.paired_portfolio_protocol import _digest

    ledger = Ledger(tmp_path, clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    data = protocol()
    data["start_at"] = "2027-01-02T13:00:01+00:00"
    data["end_date"] = "2027-01-02"
    data["observation_cutoff"] = "21:00:00"
    with pytest.raises(ValueError, match="opportunity"):
        register(ledger, data)
    data["start_at"] = "2027-01-02T13:00:00+00:00"
    register(ledger, data)
    path = tmp_path / "paired_portfolio_protocols.jsonl"
    event = json.loads(path.read_text())
    event["version"] = True
    event["event_sha256"] = _digest({k: v for k, v in event.items() if k != "event_sha256"})
    path.write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="chain"):
        replay(ledger)
