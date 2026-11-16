"""使用临时 Ledger 和合成账户核验协议模型/基线身份。"""

from copy import deepcopy

import pytest
import test_live
from test_paired_portfolio_protocol import protocol
from test_trade_candidate_live import setup_run
from test_trade_candidate_selection import POLICY

from fund_research import paired_portfolio_auth as auth
from fund_research import paired_portfolio_protocol, trade_baseline_registry, trade_model_publish

rig = test_live.rig


def setup_auth(rig, monkeypatch):
    from datetime import timedelta

    live, clock, _ = rig
    first = next(iter(live.funds.values()))
    live.funds = {
        code: first.model_copy(update={"code": code, "user_code": code})
        for code in ("003096", "022653", "023520")
    }
    live.initialize()
    run, _, _ = setup_run(live, clock, monkeypatch)
    model = trade_model_publish.publish_live_candidate(live, run["run_id"], POLICY)
    clock[0] += timedelta(microseconds=1)
    baseline = trade_baseline_registry.register_live_baseline(live, POLICY)
    content = protocol()
    content["start_at"] = "2027-01-03T00:00:00+00:00"
    content["candidate_model"] = dict(identity=model["model_id"], sha256=model["model_sha256"])
    content["baseline_method"] = dict(
        identity=baseline["baseline_id"], sha256=baseline["event_sha256"]
    )
    for code in content["funds"]:
        content["funds"][code]["rules"] = live.funds[code].rules.model_dump(mode="json")
    clock[0] += timedelta(microseconds=1)
    paired_portfolio_protocol.register(live.ledger, content)
    return live, clock, model, baseline, content


def test_partial_authentication_read_only(rig, monkeypatch):
    live, _, model, baseline, content = setup_auth(rig, monkeypatch)
    before = (live.ledger.root / "paired_portfolio_protocols.jsonl").read_bytes()
    result = auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])
    assert result["candidate_model_status"] == result["baseline_status"] == "verified"
    assert (
        result["model_id"] == model["model_id"] and result["baseline_id"] == baseline["baseline_id"]
    )
    assert result["identity_status"] == result["action_rule_status"] == "unavailable"
    assert not result["execution_authorized"]
    assert (live.ledger.root / "paired_portfolio_protocols.jsonl").read_bytes() == before


def test_wrong_scope_rules_and_time(rig, monkeypatch):
    from datetime import timedelta

    live, clock, _, _, content = setup_auth(rig, monkeypatch)
    with pytest.raises(ValueError, match="account"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["sentiment"])
    changed = deepcopy(content)
    changed["funds"]["003096"]["rules"]["purchase_fee_rate"] = "0.01"
    paired_portfolio_protocol.register(live.ledger, changed)
    with pytest.raises(ValueError, match="rule"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])
    clock[0] += timedelta(days=2)
    with pytest.raises(ValueError, match="window"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])


def test_model_file_changed_rejected(rig, monkeypatch):
    live, _, model, _, content = setup_auth(rig, monkeypatch)
    (live.root / "trade-models" / (model["model_sha256"] + ".bin")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])


def test_source_changes_during_authentication_rejected(rig, monkeypatch):
    live, _, _, _, content = setup_auth(rig, monkeypatch)
    original = auth.trade_model_load.load_live_candidate
    calls = [0]

    def changed(*args):
        result = original(*args)
        calls[0] += 1
        if calls[0] == 1:
            monkeypatch.setattr(auth, "_source_hash", lambda: "a" * 64)
        return result

    monkeypatch.setattr(auth.trade_model_load, "load_live_candidate", changed)
    with pytest.raises(ValueError, match="changed"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])


def test_recheck_crossing_start_rejected_and_final_clock_recorded(rig, monkeypatch):
    from datetime import datetime, timedelta, timezone

    live, clock, _, _, content = setup_auth(rig, monkeypatch)
    original = auth.read_account_snapshots
    calls = [0]

    def advance(*args, **kwargs):
        value = original(*args, **kwargs)
        calls[0] += 1
        if calls[0] == 2:
            clock[0] += timedelta(seconds=1)
        return value

    monkeypatch.setattr(auth, "read_account_snapshots", advance)
    result = auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])
    assert result["checked_at"] == clock[0].isoformat()
    calls[0] = 0
    clock[0] = datetime.fromisoformat(content["start_at"]) - timedelta(microseconds=1)

    def cross(*args, **kwargs):
        value = original(*args, **kwargs)
        calls[0] += 1
        if calls[0] == 2:
            clock[0] = datetime.fromisoformat(content["start_at"]).astimezone(timezone.utc)
        return value

    monkeypatch.setattr(auth, "read_account_snapshots", cross)
    with pytest.raises(ValueError, match="changed"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])


def test_historical_protocol_timing_is_unverified(rig, monkeypatch):
    import json

    live, _, _, _, content = setup_auth(rig, monkeypatch)
    path = live.ledger.root / "paired_portfolio_protocols.jsonl"
    event = json.loads(path.read_text())
    event.pop("phase")
    event["event_sha256"] = paired_portfolio_protocol._digest(
        {k: v for k, v in event.items() if k != "event_sha256"}
    )
    path.write_text(json.dumps(event) + "\n")
    (live.ledger.root / "paired_portfolio_protocol_proofs.jsonl").unlink()
    assert (
        paired_portfolio_protocol.replay(live.ledger)["latest"][content["group"]][
            "timing_verification"
        ]
        == "timing_unverified"
    )
    with pytest.raises(ValueError, match="timing unverified"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])


def test_model_persistence_upper_bound_must_precede_protocol(rig, monkeypatch):
    import json

    from fund_research import trade_research

    live, clock, _, _, content = setup_auth(rig, monkeypatch)
    path = live.ledger.root / "trade_model_registry_receipts.jsonl"
    receipt = json.loads(path.read_text())
    receipt["observed_at"] = clock[0].isoformat()
    receipt["receipt_sha256"] = trade_research._digest(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    )
    path.write_text(json.dumps(receipt) + "\n")
    with pytest.raises(ValueError, match="timing mismatch|baseline unavailable"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])


def test_baseline_receipt_must_precede_protocol_prepare(rig, monkeypatch):
    import json

    from fund_research import trade_research

    live, clock, _, _, content = setup_auth(rig, monkeypatch)
    path = live.ledger.root / "trade_baseline_registry_receipts.jsonl"
    receipt = json.loads(path.read_text())
    receipt["observed_at"] = clock[0].isoformat()
    receipt["receipt_sha256"] = trade_research._digest(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    )
    path.write_text(json.dumps(receipt) + "\n")
    with pytest.raises(ValueError, match="timing mismatch"):
        auth.authenticate_paired_protocol(live, content["group"], POLICY, ["frequency"])
