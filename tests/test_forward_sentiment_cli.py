"""用合成账本、可控时钟和临时文件核验舆情前向 CLI 交接。"""

import json
from datetime import timedelta
from hashlib import sha256

import pytest
import test_sentiment_forecast_intent as fixtures
from typer.testing import CliRunner

from fund_research import live
from fund_research.cli import app
from fund_research.models import ForecastInput


@pytest.fixture
def rig(tmp_path, monkeypatch):
    setup = fixtures.setup.__wrapped__(tmp_path)
    ledger, paper, context, now, method, evidence, cycle = setup
    original = live.LiveSession

    class ClockedSession(original):
        def __init__(self, settings, project_root, **kwargs):
            super().__init__(settings, project_root, clock=lambda: now[0], **kwargs)

    monkeypatch.setattr(live, "LiveSession", ClockedSession)
    config = tmp_path / "forward.json"
    config.write_text(
        json.dumps(
            {
                "enabled": True,
                "root": str(tmp_path),
                "fund_codes": [
                    dict(
                        code=code,
                        user_code="FD" + code,
                        name="synthetic",
                        rules=rules,
                        rule_sources=[],
                        assumptions=[],
                    )
                    for code, rules in context["funds"].items()
                ],
            }
        ),
        encoding="utf-8",
    )
    return setup, config


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def invoke(command, path, config):
    return CliRunner().invoke(app, [command, str(path), "--live-config", str(config)])


def test_cli_freezes_and_registers_prediction_after_real_cutoff(rig, tmp_path):
    setup, config = rig
    ledger, _, context, now, method, evidence, cycle = setup
    cutoff = now[0] + timedelta(seconds=5)
    raw = b"synthetic raw response\n"
    (tmp_path / "raw.bin").write_bytes(raw)
    request = dict(
        cycle_id=cycle["cycle_id"],
        fund_code="000001",
        method_id=method.method_id,
        evidence_ids=[item.evidence_id for item in evidence],
        information_cutoff=cutoff.isoformat(),
        raw_artifacts=[
            dict(
                evidence_id=evidence[0].evidence_id,
                kind="tool_response",
                path="raw.bin",
                sha256=sha256(raw).hexdigest(),
            )
        ],
    )
    input_file = write_json(tmp_path / "input.json", request)
    result = invoke("forward-sentiment-input", input_file, config)
    assert result.exit_code == 0, result.output
    frozen = json.loads(result.stdout)
    assert frozen["created"] and frozen["source_authentication"] == "unknown"
    assert frozen["cycle_order_authentication"] == "unknown"
    assert (
        ledger.root / "sentiment-input-artifacts" / f"{sha256(raw).hexdigest()}.bin"
    ).read_bytes() == raw
    again = invoke("forward-sentiment-input", input_file, config)
    assert again.exit_code == 0, again.output
    assert json.loads(again.stdout)["created"] is False
    now[0] += timedelta(seconds=1)
    forecast = ForecastInput(
        fund_code="000001",
        base_nav_date=context["base_nav_date"],
        target_nav_date=context["target_nav_date"],
        information_cutoff=cutoff,
        deadline=context["deadline"],
        p_up=0.7,
        method_id=method.method_id,
        evidence_ids=request["evidence_ids"],
        data_snapshot_sha256=context["snapshot_sha256"],
        rationale="synthetic",
    )
    intent_file = write_json(
        tmp_path / "intent.json",
        dict(bundle_id=frozen["bundle_id"], request=forecast.model_dump(mode="json")),
    )
    result = invoke("forward-sentiment-intent", intent_file, config)
    assert result.exit_code == 0, result.output
    intent = json.loads(result.stdout)
    assert intent["input_order_authentication"] == "recorded_before"
    assert intent["cycle_order_authentication"] == "unknown"
    assert intent["completion_observation_ack"]
    assert intent["clock_assumption"] == "controlled_local_clock"
    assert intent["clock_authentication"] == "caller_declared"
    assert intent["independent_time_authentication"] == "unknown"
    assert intent["final_commit_persistence_time_authentication"] == "unknown"
    assert intent["execution_eligibility"] == "provisional_under_controlled_clock"
    retry = invoke("forward-sentiment-intent", intent_file, config)
    assert retry.exit_code == 0 and json.loads(retry.stdout)["created"] is False
    altered = forecast.model_copy(update={"p_up": 0.9})
    conflicting = write_json(
        tmp_path / "conflicting.json",
        dict(bundle_id=frozen["bundle_id"], request=altered.model_dump(mode="json")),
    )
    assert invoke("forward-sentiment-intent", conflicting, config).exit_code != 0
    predict_file = write_json(tmp_path / "predict.json", {"intent_id": intent["intent_id"]})
    premature = invoke("forward-sentiment-predict", predict_file, config)
    assert premature.exit_code != 0
    assert ledger._read("predictions") == []
    now[0] = cutoff
    prediction = invoke("forward-sentiment-predict", predict_file, config)
    assert prediction.exit_code == 0, prediction.output
    reported = json.loads(prediction.stdout)
    assert reported["prediction"]["fund_code"] == "000001"
    assert reported["prediction_persistence_status"] == "within_deadline"
    assert reported["timing_score_eligibility"] == "eligible_if_other_checks_pass"
    assert reported["cycle_order_authentication"] == "unknown"
    assert reported["authenticated_timing_score_eligibility"] == "unknown"
    assert reported["clock_assumption"] == "controlled_local_clock"
    assert reported["clock_authentication"] == "caller_declared"
    assert reported["independent_time_authentication"] == "unknown"
    assert reported["final_commit_persistence_time_authentication"] == "unknown"
    repeated = invoke("forward-sentiment-predict", predict_file, config)
    assert repeated.exit_code == 0, repeated.output
    assert (
        json.loads(repeated.stdout)["prediction"]["prediction_id"]
        == reported["prediction"]["prediction_id"]
    )
    assert len(ledger._read("predictions")) == 1
    disabled = json.loads(config.read_text())
    disabled["enabled"] = False
    write_json(config, disabled)
    for command, path in (
        ("forward-sentiment-input", input_file),
        ("forward-sentiment-intent", intent_file),
        ("forward-sentiment-predict", predict_file),
    ):
        assert invoke(command, path, config).exit_code != 0
    now[0] = forecast.deadline + timedelta(seconds=1)
    disabled["enabled"] = True
    write_json(config, disabled)
    late_retry = invoke("forward-sentiment-predict", predict_file, config)
    assert late_retry.exit_code == 0, late_retry.output
    assert (
        json.loads(late_retry.stdout)["prediction"]["prediction_id"]
        == reported["prediction"]["prediction_id"]
    )


def test_cli_refuses_bad_artifact_fund_and_missing_forward_state(rig, tmp_path):
    setup, config = rig
    ledger, _, _, now, method, evidence, cycle = setup
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"real fixture bytes")
    request = dict(
        cycle_id=cycle["cycle_id"],
        fund_code="000001",
        method_id=method.method_id,
        evidence_ids=[evidence[0].evidence_id],
        information_cutoff=now[0].isoformat(),
        raw_artifacts=[
            dict(
                evidence_id=evidence[0].evidence_id, kind="raw_http", path=str(raw), sha256="0" * 64
            )
        ],
    )
    request_file = write_json(tmp_path / "bad.json", request)
    assert invoke("forward-sentiment-input", request_file, config).exit_code != 0
    assert ledger._read("sentiment_input_events") == []
    request["raw_artifacts"] = []
    request["fund_code"] = "000099"
    write_json(request_file, request)
    assert invoke("forward-sentiment-input", request_file, config).exit_code != 0
    request["fund_code"] = "000001"
    write_json(request_file, request)
    data = json.loads(config.read_text())
    data["root"] = str(tmp_path / "missing")
    missing = write_json(tmp_path / "missing.json", data)
    assert invoke("forward-sentiment-input", request_file, missing).exit_code != 0
    assert not (tmp_path / "missing").exists()


def test_expired_input_cannot_be_backfilled(rig, tmp_path):
    setup, config = rig
    ledger, _, _, now, method, evidence, cycle = setup
    request = dict(
        cycle_id=cycle["cycle_id"],
        fund_code="000001",
        method_id=method.method_id,
        evidence_ids=[evidence[0].evidence_id],
        information_cutoff=now[0].isoformat(),
    )
    input_file = write_json(tmp_path / "expired.json", request)
    now[0] += timedelta(seconds=1)
    result = invoke("forward-sentiment-input", input_file, config)
    assert result.exit_code != 0
    assert ledger._read("sentiment_input_events") == []


def test_disabled_config_blocks_all_sentiment_write_commands(rig, tmp_path):
    setup, config = rig
    ledger, _, context, now, method, evidence, cycle = setup
    cutoff = now[0] + timedelta(seconds=5)
    input_file = write_json(
        tmp_path / "input.json",
        dict(
            cycle_id=cycle["cycle_id"],
            fund_code="000001",
            method_id=method.method_id,
            evidence_ids=[evidence[0].evidence_id],
            information_cutoff=cutoff.isoformat(),
        ),
    )
    forecast = ForecastInput(
        fund_code="000001",
        base_nav_date=context["base_nav_date"],
        target_nav_date=context["target_nav_date"],
        information_cutoff=cutoff,
        deadline=context["deadline"],
        p_up=0.7,
        method_id=method.method_id,
        evidence_ids=[evidence[0].evidence_id],
        data_snapshot_sha256=context["snapshot_sha256"],
        rationale="synthetic",
    )
    intent_file = write_json(
        tmp_path / "intent.json", dict(bundle_id="a" * 64, request=forecast.model_dump(mode="json"))
    )
    predict_file = write_json(tmp_path / "predict.json", {"intent_id": "b" * 64})
    values = json.loads(config.read_text())
    values["enabled"] = False
    write_json(config, values)
    before = {p.name: p.read_bytes() for p in ledger.root.glob("*.jsonl")}
    for command, path in (
        ("forward-sentiment-input", input_file),
        ("forward-sentiment-intent", intent_file),
        ("forward-sentiment-predict", predict_file),
    ):
        result = invoke(command, path, config)
        assert result.exit_code != 0 and "disabled" in result.output
    assert before == {p.name: p.read_bytes() for p in ledger.root.glob("*.jsonl")}
    assert CliRunner().invoke(app, ["schema", "forward-sentiment-input"]).exit_code == 0
    assert CliRunner().invoke(app, ["forward-sentiment-input", "--help"]).exit_code == 0


def test_schema_exposes_explicit_requests():
    for kind in (
        "forward-sentiment-input",
        "forward-sentiment-intent",
        "forward-sentiment-predict",
    ):
        result = CliRunner().invoke(app, ["schema", kind])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["additionalProperties"] is False
