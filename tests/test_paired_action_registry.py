# 功能概述：以临时账本验证配对动作规则登记及只读身份核验。
# 主要职责：覆盖事前版本、幂等、阈值匹配、时间与源码变化；执行授权始终关闭。
# 代码库关系：复用合成配对模型/基线与 Ledger fixture，不调用实际行情或账户。


import pytest
import test_live
from test_paired_portfolio_auth import setup_auth
from test_trade_candidate_selection import POLICY

from fund_research import paired_action_registry as registry
from fund_research import paired_portfolio_protocol

rig = test_live.rig


def configure(rig, monkeypatch):
    from datetime import timedelta

    live, clock, _, _, content = setup_auth(rig, monkeypatch)
    baseline = registry.register(
        live.ledger, role="baseline", buy_threshold=0.55, sell_threshold=0.45
    )
    candidate = registry.register(
        live.ledger,
        role="candidate",
        buy_threshold=0.55,
        sell_threshold=0.45,
        min_net_profit_probability=0.6,
    )
    for role, item in (("candidate", candidate), ("baseline", baseline)):
        content[f"{role}_action_rule"] = dict(identity=item["rule_id"], sha256=item["event_sha256"])
    clock[0] += timedelta(microseconds=1)
    paired_portfolio_protocol.register(live.ledger, content)
    return live, clock, content, candidate


def test_rule_registration_and_partial_verification(rig, monkeypatch):
    live, _, content, candidate = configure(rig, monkeypatch)
    repeat = registry.register(
        live.ledger,
        role="candidate",
        buy_threshold=0.55,
        sell_threshold=0.45,
        min_net_profit_probability=0.6,
    )
    assert not repeat["created"] and repeat["rule_id"] == candidate["rule_id"]
    result = registry.verify_protocol(live, content["group"], POLICY, ["frequency"])
    assert result["action_rule_status"] == "verified" and not result["execution_authorized"]


def test_source_and_protocol_time_fail_closed(rig, monkeypatch):
    live, clock, content, _ = configure(rig, monkeypatch)
    monkeypatch.setattr(registry, "_source_hash", lambda: "a" * 64)
    assert (
        registry.verify_protocol(live, content["group"], POLICY, ["frequency"])["status"]
        == "unavailable"
    )


def test_rule_parameters_are_strict():
    with pytest.raises(ValueError):
        registry._parameters("candidate", 0.55, 0.45, float("nan"))
    with pytest.raises(ValueError):
        registry._parameters("baseline", 0.45, 0.55, None)
    with pytest.raises(ValueError):
        registry._parameters("baseline", 0.55, 0.45, 0.6)


def test_rule_tampering_is_unavailable(rig, monkeypatch):
    import json

    live, _, content, _ = configure(rig, monkeypatch)
    path = live.ledger.root / "paired_action_registry.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["identity"]["parameters"]["buy_threshold"] = 0.9
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    result = registry.verify_protocol(live, content["group"], POLICY, ["frequency"])
    assert result["status"] == "unavailable" and not result["execution_authorized"]


def test_protocol_start_crossing_is_unavailable(rig, monkeypatch):
    from datetime import datetime

    live, clock, content, _ = configure(rig, monkeypatch)
    clock[0] = datetime.fromisoformat(content["start_at"])
    result = registry.verify_protocol(live, content["group"], POLICY, ["frequency"])
    assert result["status"] == "unavailable" and not result["execution_authorized"]


def test_changed_model_after_partial(rig, monkeypatch):
    live, clock, content, _ = configure(rig, monkeypatch)
    original = registry._read
    model = live.ledger._read("trade_model_registry")[-1]

    def change(*args):
        out = original(*args)
        (live.root / "trade-models" / (model["model_sha256"] + ".bin")).write_bytes(b"changed")
        return out

    monkeypatch.setattr(registry, "_read", change)
    result = registry.verify_protocol(live, content["group"], POLICY, ["frequency"])
    assert result["status"] == "unavailable"


def test_different_thresholds_accepted(rig, monkeypatch):
    from fund_research import paired_portfolio_protocol as p

    live, clock, content, _ = configure(rig, monkeypatch)
    for role in ("baseline", "candidate"):
        kwargs = {"role": role, "buy_threshold": 0.8, "sell_threshold": 0.2}
        if role == "candidate":
            kwargs["min_net_profit_probability"] = 0.6
        item = registry.register(live.ledger, **kwargs)
        content[role + "_action_rule"] = {
            "identity": item["rule_id"],
            "sha256": item["event_sha256"],
        }
    p.register(live.ledger, content)
    result = registry.verify_protocol(live, content["group"], POLICY, ["frequency"])
    assert result["status"] == "unavailable"


def test_registration_timestamp_before_write(rig, monkeypatch):
    from datetime import timedelta

    live, clock, content, _ = configure(rig, monkeypatch)
    orig = registry._read

    def delay(*args):
        out = orig(*args)
        clock[0] += timedelta(hours=1)
        return out

    monkeypatch.setattr(registry, "_read", delay)
    result = registry.register(
        live.ledger,
        role="candidate",
        buy_threshold=0.55,
        sell_threshold=0.45,
        min_net_profit_probability=0.777,
    )
    assert result["recorded_at"] == (clock[0] - timedelta(hours=1)).isoformat()
    assert result["durability_receipt"]["observed_at"] == result["recorded_at"]


def test_missing_rule_receipt_never_retroactively_certified(rig, monkeypatch):
    live, _, content, _ = configure(rig, monkeypatch)
    path = live.ledger.root / "paired_action_registry_receipts.jsonl"
    path.unlink()
    rows = registry._read(live.ledger, live.clock())
    assert all(row["durability_receipt"] is None for row in rows)
    assert (
        registry.verify_protocol(live, content["group"], POLICY, ["frequency"])["status"]
        == "unavailable"
    )
    again = registry.register(live.ledger, role="baseline", buy_threshold=0.55, sell_threshold=0.45)
    assert not again["created"] and again["durability_receipt"] is None and not path.exists()


def test_rule_receipt_must_strictly_precede_protocol_prepare(rig, monkeypatch):
    import json

    from fund_research import trade_research

    live, clock, content, _ = configure(rig, monkeypatch)
    path = live.ledger.root / "paired_action_registry_receipts.jsonl"
    receipts = [json.loads(line) for line in path.read_text().splitlines()]
    receipts[0]["observed_at"] = clock[0].isoformat()
    receipts[0]["receipt_sha256"] = trade_research._digest(
        {k: v for k, v in receipts[0].items() if k != "receipt_sha256"}
    )
    path.write_text("".join(json.dumps(row) + "\n" for row in receipts))
    assert (
        registry.verify_protocol(live, content["group"], POLICY, ["frequency"])["status"]
        == "unavailable"
    )


def test_action_receipt_crash_and_directory_swap_fail_closed(rig, monkeypatch):
    live, _, _, _ = configure(rig, monkeypatch)
    original = live.ledger._append

    def crash(name, item):
        if name == registry._RECEIPTS:
            raise OSError("receipt failure")
        return original(name, item)

    monkeypatch.setattr(live.ledger, "_append", crash)
    with pytest.raises(OSError, match="receipt failure"):
        registry.register(
            live.ledger,
            role="candidate",
            buy_threshold=0.55,
            sell_threshold=0.45,
            min_net_profit_probability=0.7123,
        )
    monkeypatch.setattr(live.ledger, "_append", original)
    old = registry.register(
        live.ledger,
        role="candidate",
        buy_threshold=0.55,
        sell_threshold=0.45,
        min_net_profit_probability=0.7123,
    )
    assert not old["created"] and old["durability_receipt"] is None


def test_rule_directory_replacement_during_sync_rejected(rig, monkeypatch, tmp_path):
    live, _, _, _ = configure(rig, monkeypatch)
    original = paired_portfolio_protocol._sync_ledger_directory

    def swap(ledger):
        ledger.root.rename(tmp_path / "old-ledger")
        ledger.root.mkdir()
        original(ledger)

    monkeypatch.setattr(paired_portfolio_protocol, "_sync_ledger_directory", swap)
    with pytest.raises(ValueError, match="directory identity"):
        registry.register(
            live.ledger,
            role="candidate",
            buy_threshold=0.55,
            sell_threshold=0.45,
            min_net_profit_probability=0.8765,
        )


@pytest.mark.parametrize("damage", ["duplicate", "truncated"])
def test_invalid_receipt_log_fails_closed_and_preserves_bytes(rig, monkeypatch, damage):
    live, _, content, _ = configure(rig, monkeypatch)
    path = live.ledger.root / "paired_action_registry_receipts.jsonl"
    original = path.read_bytes()
    path.write_bytes(
        original
        + (original.splitlines(keepends=True)[0] if damage == "duplicate" else b'{"partial":')
    )
    corrupted = path.read_bytes()
    result = registry.verify_protocol(live, content["group"], POLICY, ["frequency"])
    assert result["status"] == "unavailable" and not result["execution_authorized"]
    with pytest.raises(ValueError):
        registry.register(live.ledger, role="baseline", buy_threshold=0.55, sell_threshold=0.45)
    assert path.read_bytes() == corrupted


def test_directory_sync_failure_never_gets_receipt(rig, monkeypatch):
    live, _, _, _ = configure(rig, monkeypatch)
    before = (live.ledger.root / "paired_action_registry_receipts.jsonl").read_bytes()

    def fail(_):
        raise OSError("directory sync failed")

    monkeypatch.setattr(paired_portfolio_protocol, "_sync_ledger_directory", fail)
    args = dict(
        role="candidate", buy_threshold=0.55, sell_threshold=0.45, min_net_profit_probability=0.9123
    )
    with pytest.raises(OSError, match="directory sync failed"):
        registry.register(live.ledger, **args)
    again = registry.register(live.ledger, **args)
    assert not again["created"] and again["durability_receipt"] is None
    assert (live.ledger.root / "paired_action_registry_receipts.jsonl").read_bytes() == before


def test_receipt_fsynced_then_exception_reuses_exact_record(rig, monkeypatch):
    live, _, _, _ = configure(rig, monkeypatch)
    original = live.ledger._append

    def interrupt(name, item):
        result = original(name, item)
        if name == registry._RECEIPTS:
            raise OSError("interrupted after receipt")
        return result

    monkeypatch.setattr(live.ledger, "_append", interrupt)
    args = dict(
        role="candidate", buy_threshold=0.55, sell_threshold=0.45, min_net_profit_probability=0.9234
    )
    with pytest.raises(OSError, match="interrupted"):
        registry.register(live.ledger, **args)
    path = live.ledger.root / "paired_action_registry_receipts.jsonl"
    before = path.read_bytes()
    monkeypatch.setattr(live.ledger, "_append", original)
    result = registry.register(live.ledger, **args)
    assert not result["created"] and result["durability_receipt"] is not None
    assert path.read_bytes() == before
