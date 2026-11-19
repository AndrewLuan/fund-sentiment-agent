"""离线核验周期与逐基金刷新绑定同一份冻结净值字节及隔离故障。"""

from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

from test_live import rig as rig

from fund_research import live as live_module
from fund_research import settlement_input_registry as registry


def _sources(batch):
    return {
        item["fund_code"]: item["snapshot"]
        for item in batch["results"]
        if item["usable_for_settlement"]
    }


def _next_day(live, clock, state):
    live.cycle()
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)


def test_refresh_binds_each_fund_original_bytes(rig):
    live, clock, state = rig
    _next_day(live, clock, state)
    report = live.refresh()
    assert report["status"] == "provisional"
    sources = _sources(report["refresh_batch"])
    predictions = {p["prediction_id"]: p for p in live.ledger.records("predictions")}
    outcomes = live.ledger.records("outcomes")
    assert len(outcomes) == 2
    for outcome in outcomes:
        code = predictions[outcome["prediction_id"]]["fund_code"]
        proof = outcome["settlement_provenance"]
        registered = registry.read_settlement_input(live.ledger, proof["registration_id"])
        original = Path(sources[code]["path"]).read_bytes()
        assert registered["snapshot_bytes"] == original
        assert proof["snapshot_sha256"] == sha256(original).hexdigest() == sources[code]["sha256"]
        assert registered["registration"]["identity"]["fund_codes"] == [code]
    assert (
        outcomes[0]["settlement_provenance"]["registration_id"]
        != outcomes[1]["settlement_provenance"]["registration_id"]
    )


def test_first_registration_failure_does_not_block_second_or_orders(rig, monkeypatch):
    live, clock, state = rig
    _next_day(live, clock, state)
    original = registry.register_settlement_input

    def broken(ledger, payload):
        if b"\n000001," in payload:
            raise OSError("synthetic registration failure")
        return original(ledger, payload)

    monkeypatch.setattr(registry, "register_settlement_input", broken)
    report = live.refresh()
    assert report["status"] == "data_error"
    assert "000001" in report["error"] and "synthetic registration failure" in report["error"]
    forecasts = {f["fund_code"]: f for f in report["forecasts"]}
    assert forecasts["000001"]["status"] == "pending"
    assert forecasts["000002"]["status"] == "settled", report["error"]
    account = next(a for a in report["accounts"] if a["account_id"] == "buy_hold")
    assert all(order["status"] in {"executed", "confirmed"} for order in account["orders"])


def test_postwrite_failure_retry_same_refresh_batch_is_idempotent(rig, monkeypatch):
    live, clock, state = rig
    _next_day(live, clock, state)
    original = live_module.settle_previous_registered
    injected = set()

    def interrupted(ledger, registrations, **kwargs):
        result = original(ledger, registrations, **kwargs)
        code = next(iter(registrations))
        if code == "000001" and code not in injected:
            injected.add(code)
            raise OSError("synthetic postwrite failure")
        return result

    monkeypatch.setattr(live_module, "settle_previous_registered", interrupted)
    report = live.refresh()
    assert report["status"] == "data_error"
    assert "synthetic postwrite failure" in report["error"]
    before = live.ledger.records("outcomes")
    assert len(before) == 2
    batch = report["refresh_batch"]
    failures = live._settle_snapshot_sources(
        _sources(batch),
        batch_id=f"refresh:{batch['batch_id']}",
        before_target_date=date(2025, 3, 5),
    )
    assert failures == {}
    assert live.ledger.records("outcomes") == before


def test_cycle_uses_shared_frozen_snapshot_and_retries(rig, monkeypatch):
    live, clock, state = rig
    _next_day(live, clock, state)
    original = live_module.settle_previous_registered
    injected = set()

    def interrupted(ledger, registrations, **kwargs):
        result = original(ledger, registrations, **kwargs)
        code = next(iter(registrations))
        if code == "000001" and code not in injected:
            injected.add(code)
            raise OSError("synthetic postwrite failure")
        return result

    monkeypatch.setattr(live_module, "settle_previous_registered", interrupted)
    first = live.cycle()
    assert first["status"] == "data_error"
    outcomes = live.ledger.records("outcomes")
    assert len(outcomes) == 2
    cycle = live._cycle_status()
    # 完整周期使用同一冻结文件的原字节，而非将解析后数据重新序列化。
    import json

    manifest = json.loads((live.root / "cycle-latest.json").read_bytes())
    frozen = Path(manifest["snapshot"]).read_bytes()
    for outcome in outcomes:
        registered = registry.read_settlement_input(
            live.ledger, outcome["settlement_provenance"]["registration_id"]
        )
        assert registered["snapshot_bytes"] == frozen
    assert cycle["baseline_status"] == "ready"
    assert live.cycle()["status"] == "provisional"
    assert live.ledger.records("outcomes") == outcomes


def test_existing_legacy_settlement_is_preserved_as_comparison(rig):
    live, clock, state = rig
    live.cycle()
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    prediction = live.ledger.records("predictions")[0]
    original = live.ledger.settle(
        prediction["prediction_id"], live.fetcher(prediction["fund_code"])
    )
    before = live.ledger.score()["groups"]
    report = live.refresh()
    assert report["status"] == "provisional"
    matching = [
        o
        for o in live.ledger.records("outcomes")
        if o["prediction_id"] == prediction["prediction_id"]
    ]
    assert len(matching) == 1 and matching[0]["outcome_id"] == original.outcome_id
    assert any(
        o["prediction_id"] == prediction["prediction_id"]
        and o["reason"] == "legacy_comparison_unknown"
        for o in live.ledger.records("settlement_observations")
    )
    # 其他基金可以同时首次结算，旧结果本身保持原状。
    assert before[next(iter(before))]["settled"] == 1


def test_legacy_pending_gets_first_bound_outcome(rig):
    live, clock, state = rig
    live.cycle()
    prediction = live.ledger.records("predictions")[0]
    pending = live.ledger.settle(prediction["prediction_id"], live.fetcher(prediction["fund_code"]))
    assert pending.status == "pending"
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 4)
    report = live.refresh()
    assert report["status"] == "provisional"
    matching = [
        row
        for row in live.ledger.records("outcomes")
        if row["prediction_id"] == prediction["prediction_id"]
    ]
    assert len(matching) == 2
    assert matching[-1]["previous_outcome_id"] == pending.outcome_id
    assert matching[-1]["settlement_provenance"]["change_reason"] == "first_settlement"


def test_refresh_changed_nav_is_observation_without_replacing_bound_result(rig):
    live, clock, state = rig
    _next_day(live, clock, state)
    assert live.refresh()["status"] == "provisional"
    before = live.ledger.records("outcomes")
    original_fetch = live.fetcher
    clock[0] += timedelta(minutes=1)

    def revised(code):
        frame = original_fetch(code)
        if code == "000001":
            frame.loc[frame.nav_date == frame.nav_date.max(), "unit_nav"] = 0.9
        return frame

    live.fetcher = revised
    report = live.refresh()
    assert report["status"] == "data_error"
    assert "000001" in report["error"]
    assert "2025-03-04" in report["error"]
    assert "0.9" in report["error"] and "nav_version_order_unknown" in report["error"]
    assert live.ledger.records("outcomes") == before
    observations = live.ledger.records("settlement_observations")
    prediction_ids = {
        p["prediction_id"] for p in live.ledger.records("predictions") if p["fund_code"] == "000001"
    }
    assert any(
        item["prediction_id"] in prediction_ids and item["reason"] == "nav_version_order_unknown"
        for item in observations
    )
    affected = next(item for item in report["forecasts"] if item["fund_code"] == "000001")
    previous = next(item for item in before if item["prediction_id"] in prediction_ids)
    assert affected["status"] == "settled"
    assert affected["actual_return"] == previous["actual_return"]
    candidate = affected["pending_settlement_observations"][0]
    assert candidate["reason"] == "nav_version_order_unknown"
    assert candidate["candidate"]["target_nav"] == 0.9
    assert candidate["candidate"]["actual_return"] != affected["actual_return"]
    assert candidate["candidate_verification"] == "record_integrity_only"
    clock[0] += timedelta(minutes=1)
    repeated = live.refresh()
    assert repeated["status"] == "data_error"
    assert any(
        row["observation_id"] == candidate["observation_id"]
        for row in next(item for item in repeated["forecasts"] if item["fund_code"] == "000001")[
            "pending_settlement_observations"
        ]
    )


def test_corrupt_settlement_observation_writes_error_report(rig):
    import json

    live, clock, state = rig
    _next_day(live, clock, state)
    live.refresh()
    original = live.fetcher
    clock[0] += timedelta(minutes=1)

    def revised(code):
        frame = original(code)
        if code == "000001":
            frame.loc[frame.nav_date == frame.nav_date.max(), "unit_nav"] = 0.9
        return frame

    live.fetcher = revised
    live.refresh()
    path = live.ledger.root / "settlement_observations.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["candidate"]["actual_return"] = 999
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    report = live.write_report(None)
    assert report["status"] == "data_error"
    assert "预测结算核验失败" in report["error"]
    assert report["prediction_scores"]["status"] == "unknown"
    assert all(item["status"] == "unknown" for item in report["forecasts"])


def test_corrupt_settlement_artifact_writes_error_report_with_advanced_account(rig):
    import json

    live, clock, state = rig
    _next_day(live, clock, state)
    assert live.refresh()["status"] == "provisional"
    previous = (live.root / "report.json").read_bytes()
    outcome = live.ledger.records("outcomes")[0]
    digest = outcome["settlement_provenance"]["snapshot_sha256"]
    (live.ledger.root / registry._ARTIFACTS / f"{digest}.bin").write_bytes(b"damaged")
    clock[0] += timedelta(days=1)
    state["last"] = date(2025, 3, 5)
    report = live.refresh()
    assert report["status"] == "data_error"
    assert "预测结算核验失败" in report["error"]
    assert "sha256" in report["error"]
    assert report["prediction_scores"]["status"] == "unknown"
    assert all(f["status"] == "unknown" and f["actual_return"] is None for f in report["forecasts"])
    account = next(a for a in report["accounts"] if a["account_id"] == "buy_hold")
    assert all(order["status"] == "confirmed" for order in account["orders"])
    saved = (live.root / "report.json").read_bytes()
    assert saved != previous
    assert json.loads(saved) == report


def test_parser_drift_reports_raw_and_verified_states_separately(rig, monkeypatch):
    live, clock, state = rig
    _next_day(live, clock, state)
    live.refresh()
    original = registry._source_material

    def drift():
        sources, environment = original()
        return sources, {**environment, "pandas_version": "synthetic-drift"}

    monkeypatch.setattr(registry, "_source_material", drift)
    report = live.write_report(None)
    assert report["status"] == "data_error"
    assert "解析环境不可核验" in report["error"]
    assert all(
        item["raw_status"] == "settled"
        and item["status"] == "unknown"
        and item["actual_return"] is None
        and item["verification"]["status"] == "parser_environment_unavailable"
        for item in report["forecasts"]
    )
    group = next(iter(report["prediction_scores"]["groups"].values()))
    assert group["settled"] == 0 and group["verification_unknown"] == 2


def test_report_exposes_missing_observation_anchor_and_empty_ambiguity(rig):
    live, clock, state = rig
    _next_day(live, clock, state)
    live.refresh()
    clock[0] += timedelta(minutes=1)
    assert live.refresh()["settlement_observation_integrity"]["status"] == "anchored"
    (live.ledger.root / "settlement_observation_anchors.jsonl").unlink()
    report = live.write_report(None)
    assert report["status"] == "data_error"
    assert "缺少独立锚" in report["error"]
    assert report["settlement_observation_integrity"]["status"] == "legacy_unknown"
    assert report["settlement_observation_integrity"]["legacy_count"] == 2
    (live.ledger.root / "settlement_observations.jsonl").unlink()
    ambiguous = live.write_report(None)
    assert ambiguous["settlement_observation_integrity"]["status"] == "legacy_unknown"
    assert ambiguous["settlement_observation_integrity"]["legacy_count"] == 0
    assert ambiguous["settlement_observation_integrity"]["whole_ledger_rollback"] == "unknown"
    assert any("结算观察锚状态待核验" in warning for warning in ambiguous["warnings"])
