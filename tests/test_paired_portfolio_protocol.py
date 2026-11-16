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


def test_clock_crossing_and_rollback_during_read(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    now = [datetime(2027, 1, 1, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path, clock=lambda: now[0])
    original = module._read

    def crossing(*args):
        result = original(*args)
        now[0] = datetime(2027, 1, 2, tzinfo=timezone.utc)
        return result

    monkeypatch.setattr(module, "_read", crossing)
    with pytest.raises(ValueError, match="precede"):
        register(ledger, protocol())
    assert not (tmp_path / "paired_portfolio_protocols.jsonl").exists()

    now[0] = datetime(2027, 1, 1, tzinfo=timezone.utc)

    def backward(*args):
        result = original(*args)
        now[0] -= timedelta(seconds=1)
        return result

    monkeypatch.setattr(module, "_read", backward)
    with pytest.raises(ValueError, match="clock"):
        register(ledger, protocol())
    assert not (tmp_path / "paired_portfolio_protocols.jsonl").exists()


def test_recorded_time_and_retry_across_start(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    now = [datetime(2027, 1, 1, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path, clock=lambda: now[0])
    original = module._read

    def forward(*args):
        value = original(*args)
        now[0] += timedelta(hours=1)
        return value

    monkeypatch.setattr(module, "_read", forward)
    first = register(ledger, protocol())
    assert first["recorded_at"] == "2027-01-01T01:00:00+00:00"
    now[0] = datetime(2027, 1, 1, 23, 30, tzinfo=timezone.utc)
    again = register(ledger, protocol())
    assert not again["created"] and again["event_id"] == first["event_id"]
    assert now[0] > datetime(2027, 1, 2, tzinfo=timezone.utc)


def test_prepare_fsync_crossing_or_crash_cannot_be_retroactively_proven(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    now = [datetime(2027, 1, 1, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path, clock=lambda: now[0])
    original = ledger._append

    def cross(name, item):
        result = original(name, item)
        if name == module._NAME:
            now[0] = datetime(2027, 1, 2, tzinfo=timezone.utc)
        return result

    monkeypatch.setattr(ledger, "_append", cross)
    with pytest.raises(ValueError, match="observation must precede"):
        register(ledger, protocol())
    assert replay(ledger)["latest"]["test"]["timing_verification"] == "timing_unverified"
    assert not register(ledger, protocol())["created"]
    assert not (tmp_path / "paired_portfolio_protocol_proofs.jsonl").exists()


def test_proof_write_failure_never_backfilled(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    ledger = Ledger(tmp_path, clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    original = ledger._append

    def crash(name, item):
        if name == module._PROOFS:
            raise OSError("synthetic crash")
        return original(name, item)

    monkeypatch.setattr(ledger, "_append", crash)
    with pytest.raises(OSError, match="crash"):
        register(ledger, protocol())
    monkeypatch.setattr(ledger, "_append", original)
    repeat = register(ledger, protocol())
    assert not repeat["created"] and repeat["timing_verification"] == "timing_unverified"
    assert not (tmp_path / "paired_portfolio_protocol_proofs.jsonl").exists()


def test_old_record_is_readable_but_unverified(tmp_path):
    import json

    from fund_research import paired_portfolio_protocol as module

    ledger = Ledger(tmp_path, clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    register(ledger, protocol())
    path = tmp_path / "paired_portfolio_protocols.jsonl"
    old = json.loads(path.read_text())
    old.pop("phase")
    old["event_sha256"] = module._digest({k: v for k, v in old.items() if k != "event_sha256"})
    path.write_text(json.dumps(old) + "\n")
    (tmp_path / "paired_portfolio_protocol_proofs.jsonl").unlink()
    assert replay(ledger)["latest"]["test"]["timing_verification"] == "timing_unverified"
    assert not register(ledger, protocol())["created"]


def test_clock_rollback_after_proof_write_preserves_record(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    now = [datetime(2027, 1, 1, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path, clock=lambda: now[0])
    original = ledger._append

    def append_then_rollback(name, item):
        result = original(name, item)
        if name == module._PROOFS:
            now[0] -= timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", append_then_rollback)
    with pytest.raises(ValueError, match="backwards after proof"):
        register(ledger, protocol())
    proof_path = tmp_path / "paired_portfolio_protocol_proofs.jsonl"
    proof = proof_path.read_bytes()
    with pytest.raises(ValueError):
        replay(ledger)
    now[0] += timedelta(seconds=1)
    assert (
        replay(ledger)["latest"]["test"]["timing_verification"]
        == "prepare_fsync_observed_before_start"
    )
    assert proof_path.read_bytes() == proof


def test_proof_persisted_before_interruption_is_reused(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    ledger = Ledger(tmp_path, clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    original = ledger._append

    def append_then_interrupt(name, item):
        result = original(name, item)
        if name == module._PROOFS:
            raise OSError("interrupted after fsync")
        return result

    monkeypatch.setattr(ledger, "_append", append_then_interrupt)
    with pytest.raises(OSError, match="interrupted"):
        register(ledger, protocol())
    monkeypatch.setattr(ledger, "_append", original)
    before = (tmp_path / "paired_portfolio_protocol_proofs.jsonl").read_bytes()
    result = register(ledger, protocol())
    assert (
        not result["created"]
        and result["timing_verification"] == "prepare_fsync_observed_before_start"
    )
    assert (tmp_path / "paired_portfolio_protocol_proofs.jsonl").read_bytes() == before


def test_directory_sync_precedes_observation_and_failure_is_unknown(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    now = [datetime(2027, 1, 1, tzinfo=timezone.utc)]
    calls = []
    ledger = Ledger(tmp_path, clock=lambda: (calls.append("clock"), now[0])[1])
    append = ledger._append
    sync = module._sync_ledger_directory

    def tracked_append(name, item):
        result = append(name, item)
        calls.append("prepare" if name == module._NAME else "proof")
        return result

    def tracked_sync(value):
        calls.append("dir_fsync")
        sync(value)

    monkeypatch.setattr(ledger, "_append", tracked_append)
    monkeypatch.setattr(module, "_sync_ledger_directory", tracked_sync)
    register(ledger, protocol())
    assert calls.index("prepare") < calls.index("dir_fsync") < calls.index("proof")
    assert "clock" in calls[calls.index("dir_fsync") + 1 : calls.index("proof")]

    other = Ledger(tmp_path / "other", clock=lambda: now[0])

    def fail(_):
        raise OSError("directory fsync failure")

    monkeypatch.setattr(module, "_sync_ledger_directory", fail)
    with pytest.raises(OSError, match="directory fsync"):
        register(other, protocol())
    assert replay(other)["latest"]["test"]["timing_verification"] == "timing_unverified"
    assert not (other.root / "paired_portfolio_protocol_proofs.jsonl").exists()
    assert not register(other, protocol())["created"]


def test_historical_proof_without_directory_sync_is_unverified(tmp_path):
    import json

    from fund_research import paired_portfolio_protocol as module

    ledger = Ledger(tmp_path, clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    register(ledger, protocol())
    path = tmp_path / "paired_portfolio_protocol_proofs.jsonl"
    proof = json.loads(path.read_text())
    proof.pop("durability")
    proof["event_sha256"] = module._digest({k: v for k, v in proof.items() if k != "event_sha256"})
    path.write_text(json.dumps(proof) + "\n")
    assert replay(ledger)["latest"]["test"]["timing_verification"] == "timing_unverified"


def test_directory_replacement_after_prepare_is_rejected(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    original = module._sync_ledger_directory

    def swap(value):
        value.root.rename(tmp_path / "old")
        value.root.mkdir()
        original(value)

    monkeypatch.setattr(module, "_sync_ledger_directory", swap)
    with pytest.raises(ValueError, match="directory identity"):
        register(ledger, protocol())
    assert not (ledger.root / "paired_portfolio_protocol_proofs.jsonl").exists()
    assert (tmp_path / "old" / "paired_portfolio_protocols.jsonl").exists()


def test_recheck_detects_missing_prepare_or_proof(tmp_path, monkeypatch):
    from fund_research import paired_portfolio_protocol as module

    ledger = Ledger(tmp_path / "ledger", clock=lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    original = ledger._append

    def remove_proof(name, item):
        result = original(name, item)
        if name == module._PROOFS:
            (ledger.root / "paired_portfolio_protocol_proofs.jsonl").unlink()
        return result

    monkeypatch.setattr(ledger, "_append", remove_proof)
    with pytest.raises(ValueError, match="proof changed"):
        register(ledger, protocol())
    assert replay(ledger)["latest"]["test"]["timing_verification"] == "timing_unverified"


def test_retry_rejects_directory_swap_after_first_check(tmp_path):
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    root = tmp_path / "ledger"
    ledger = Ledger(root, clock=lambda: now)
    register(ledger, protocol())
    calls = [0]

    def swap_clock():
        calls[0] += 1
        if calls[0] == 2:
            root.rename(tmp_path / "old")
            root.mkdir()
        return now

    ledger.clock = swap_clock
    with pytest.raises(ValueError, match="directory identity"):
        register(ledger, protocol())
    assert not (root / "paired_portfolio_protocols.jsonl").exists()
    assert (tmp_path / "old" / "paired_portfolio_protocols.jsonl").exists()
