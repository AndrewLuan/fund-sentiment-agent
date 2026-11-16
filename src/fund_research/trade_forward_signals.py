"""将开发推理冻结为本地前向研究记录。"""

import hashlib
import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import trade_future_inference, trade_model_publish, trade_paired_baseline, trade_research
from .paper import _instant


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source_hash()
_NAME = "trade_forward_signals"


def _records(ledger, now):
    records = ledger._read(_NAME)
    registry = ledger._read(trade_model_publish._NAME)
    predictions = ledger.records("predictions")
    ids, events, logical_ids = set(), set(), set()
    verified_records = []
    try:
        current_baseline_method = trade_paired_baseline._method_hash()
    except OSError:
        current_baseline_method = None
    for row in records:
        if (
            row.get("status") != "committed"
            or row.get("signal_id") != trade_research._digest(row.get("identity"))
            or row.get("result_sha256") != trade_research._digest(row.get("result"))
            or row.get("event_sha256")
            != trade_research._digest({k: v for k, v in row.items() if k != "event_sha256"})
            or row.get("identity", {}).get("mode") != "local_forward"
            or row.get("result", {}).get("prediction_id")
            != row.get("identity", {}).get("prediction_id")
            or _instant(row["recorded_at"]) > _instant(row["deadline"])
            or row["signal_id"] in ids
            or row["event_id"] in events
        ):
            raise ValueError("invalid or duplicate signal record")
        uuid.UUID(row["event_id"])
        result = row["result"]
        logical_id = (row["identity"]["prediction_id"], row["identity"]["policy_sha256"])
        if logical_id in logical_ids:
            raise ValueError("duplicate prediction and policy signal")
        logical_ids.add(logical_id)
        models = [m for m in registry if m.get("event_id") == result.get("model_event_id")]
        forecasts = [
            p for p in predictions if p.get("prediction_id") == result.get("prediction_id")
        ]
        if len(models) != 1 or len(forecasts) != 1:
            raise ValueError("signal model or forecast unavailable")
        model, forecast = models[0], forecasts[0]
        trade_model_publish._validate_registry_item(model, now)
        protocol = row["identity"].get("protocol")
        if protocol not in ("development_signal_v1", "development_signal_v2"):
            raise ValueError("invalid signal protocol")
        baseline_verification = "legacy_unpaired"
        if protocol == "development_signal_v2":
            baseline = row.get("baseline") or {}
            baseline_identity = baseline.get("identity") or {}
            if (
                baseline.get("baseline_id") != trade_research._digest(baseline_identity)
                or baseline_identity.get("protocol") != "training_date_equal_frequency_v1"
                or baseline_identity.get("model_id") != model["model_id"]
                or baseline_identity.get("model_event_id") != model["event_id"]
                or baseline_identity.get("model_sha256") != model["model_sha256"]
                or baseline_identity.get("training_manifest_sha256") != model["manifest_sha256"]
                or not isinstance(baseline_identity.get("method_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", baseline_identity["method_sha256"]) is None
                or type(baseline_identity.get("probability")) not in (int, float)
                or not math.isfinite(baseline_identity["probability"])
                or not 0 <= baseline_identity["probability"] <= 1
                or not _instant(model["recorded_at"])
                <= _instant(baseline["checked_at"])
                <= _instant(row["recorded_at"])
            ):
                raise ValueError("invalid paired baseline")
            if (
                current_baseline_method is not None
                and current_baseline_method == trade_paired_baseline._LOADED_METHOD
                and baseline_identity["method_sha256"] == current_baseline_method
            ):
                calculated = trade_paired_baseline.trade_forward_evaluation._baseline(
                    model, {"result": result, "recorded_at": row["recorded_at"]}
                )
                if calculated != baseline_identity["probability"]:
                    raise ValueError("invalid paired baseline")
                baseline_verification = "verified"
            else:
                baseline_verification = "baseline_method_unavailable"
        if (
            model["model_id"] != result.get("model_id")
            or model["model_sha256"] != row["model_sha256"]
            or model["identity"]["policy_sha256"] != row["identity"].get("policy_sha256")
            or result.get("evidence_ids") != sorted(forecast["evidence_ids"])
            or result.get("method_sha256") != row.get("inference_method_sha256")
            or any(
                not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in (
                    row.get("inference_method_sha256"),
                    row.get("signal_source_sha256"),
                    row.get("dependency_sha256"),
                    result.get("model_input_sha256"),
                )
            )
            or row["forecast_sha256"] != trade_research._digest(forecast)
            or forecast["mode"] != "forward"
            or forecast["late"]
            or forecast["deadline"] != row["deadline"]
            or forecast["target_nav_date"] != result.get("target_nav_date")
            or _instant(forecast["information_cutoff"]) != _instant(result["information_cutoff"])
            or _instant(model["recorded_at"]) >= _instant(forecast["information_cutoff"])
            or not _instant(forecast["issued_at"])
            <= _instant(result["checked_at"])
            <= _instant(row["recorded_at"])
            <= now
            or row.get("clock_provenance") != "local_system_crosscheck"
            or abs(
                (_instant(row["system_observed_at"]) - _instant(row["recorded_at"])).total_seconds()
            )
            > 5
            or result.get("status") != "provisional"
            or result.get("evaluation_mode") != "development_only"
            or result.get("probability_target")
            != "positive_final_net_profit_among_completed_nonzero_cases"
            or type(result.get("net_profit_probability")) not in (int, float)
            or not math.isfinite(result["net_profit_probability"])
            or not 0 <= result["net_profit_probability"] <= 1
            or result.get("nav_p_up") != forecast["p_up"]
        ):
            raise ValueError("invalid frozen signal semantics")
        ids.add(row["signal_id"])
        events.add(row["event_id"])
        verified_records.append(dict(row, baseline_verification=baseline_verification))
    return verified_records


def _check_model_accounts(ledger, model, expected_accounts):
    runs = trade_research._read_runs(ledger, model["identity"]["research_run_id"])
    if not runs or set(runs[-1]["identity"]["protocol"]["account_ids"]) != set(expected_accounts):
        raise ValueError("model research account scope changed")


def _check_history_accounts(ledger, record, expected_accounts):
    models = [
        m
        for m in ledger._read(trade_model_publish._NAME)
        if m.get("event_id") == record["result"]["model_event_id"]
    ]
    if len(models) != 1:
        raise ValueError("historical model unavailable")
    _check_model_accounts(ledger, models[0], expected_accounts)


def freeze_live_signal(live_session, prediction_id, policy, *, mode, expected_accounts):
    """每个预测及策略固定一次；后续模型更替仍返回原冻结历史。"""
    if mode != "local_forward":
        raise ValueError("local_forward mode required")
    if (
        not isinstance(expected_accounts, (list, tuple))
        or not expected_accounts
        or len(set(expected_accounts)) != len(expected_accounts)
        or any(a not in ("frequency", "sentiment") for a in expected_accounts)
    ):
        raise ValueError("explicit unique strategy accounts required")
    expected_accounts = tuple(expected_accounts)
    if not isinstance(prediction_id, str) or not prediction_id:
        raise ValueError("prediction identity required")
    policy = json.loads(trade_research._canonical(policy))
    name = _NAME
    identity = dict(
        prediction_id=prediction_id,
        policy_sha256=trade_research._digest(policy),
        mode=mode,
        protocol="development_signal_v2",
    )
    signal_id = trade_research._digest(identity)
    with live_session.lock:
        with live_session.ledger.lock:
            rows = _records(live_session.ledger, _instant(live_session.clock()))
            matching = next(
                (
                    r
                    for r in rows
                    if r["identity"].get("prediction_id") == prediction_id
                    and r["identity"].get("policy_sha256") == identity["policy_sha256"]
                ),
                None,
            )
            if matching:
                _check_history_accounts(live_session.ledger, matching, expected_accounts)
                return dict(matching, created=False, verification="frozen_history")
            if _source_hash() != _LOADED_SOURCE:
                raise ValueError("signal source changed")
            _, features, registry, checked, deps, independence = trade_future_inference._freeze(
                live_session, prediction_id, policy
            )
            _check_model_accounts(live_session.ledger, registry, expected_accounts)
            baseline = trade_paired_baseline.derive_live_baseline(live_session, policy)
            if baseline["identity"]["model_id"] != registry["model_id"]:
                raise ValueError("baseline model changed")
    result = trade_future_inference.predict_live_development(live_session, prediction_id, policy)
    if result.get("status") != "provisional":
        raise ValueError("inference unavailable: " + "; ".join(result.get("reasons", [])))
    with live_session.lock:
        with live_session.ledger.lock:
            rows = _records(live_session.ledger, _instant(live_session.clock()))
            matching = next(
                (
                    r
                    for r in rows
                    if r["identity"].get("prediction_id") == prediction_id
                    and r["identity"].get("policy_sha256") == identity["policy_sha256"]
                ),
                None,
            )
            if matching:
                _check_history_accounts(live_session.ledger, matching, expected_accounts)
                if {k: v for k, v in matching["result"].items() if k != "checked_at"} != {
                    k: v for k, v in result.items() if k != "checked_at"
                }:
                    raise ValueError("concurrent signal identity conflict")
                return dict(matching, created=False, verification="frozen_history")
            if _source_hash() != _LOADED_SOURCE:
                raise ValueError("signal source changed")
            _, current, current_registry, now, current_deps, current_independence = (
                trade_future_inference._freeze(live_session, prediction_id, policy)
            )
            _check_model_accounts(live_session.ledger, current_registry, expected_accounts)
            current_baseline = trade_paired_baseline.derive_live_baseline(live_session, policy)
            final_now = _instant(live_session.clock())
            if final_now < now or final_now < _instant(current_baseline["checked_at"]):
                raise ValueError("signal clock moved backwards")
            now = final_now

            def stable(data):
                return {k: v for k, v in data.items() if k != "generated_at"}

            if (
                trade_research._digest(stable(features)) != trade_research._digest(stable(current))
                or registry != current_registry
                or deps != current_deps
                or independence != current_independence
                or baseline["baseline_id"] != current_baseline["baseline_id"]
                or baseline["identity"] != current_baseline["identity"]
                or now < checked
                or _instant(result["checked_at"]) > now
                or result["model_id"] != registry["model_id"]
                or result["model_event_id"] != registry["event_id"]
                or result["model_input_sha256"] != current["model_input_sha256"]
            ):
                raise ValueError("signal dependencies changed")
            forecasts = [
                r
                for r in live_session.ledger.records("predictions")
                if r["prediction_id"] == prediction_id
            ]
            if len(forecasts) != 1 or now > _instant(forecasts[0]["deadline"]):
                raise ValueError("signal deadline passed")
            system_now = datetime.now(timezone.utc)
            if mode == "local_forward" and abs((system_now - now).total_seconds()) > 5:
                raise ValueError("local clock differs from system clock")
            event = dict(
                event_id=uuid.uuid4().hex,
                signal_id=signal_id,
                identity=identity,
                status="committed",
                recorded_at=now.isoformat(),
                system_observed_at=system_now.isoformat(),
                clock_provenance="local_system_crosscheck",
                deadline=forecasts[0]["deadline"],
                forecast_sha256=trade_research._digest(forecasts[0]),
                model_sha256=registry["model_sha256"],
                dependency_sha256=deps,
                signal_source_sha256=_LOADED_SOURCE,
                inference_method_sha256=result["method_sha256"],
                baseline=current_baseline,
                result=result,
                result_sha256=trade_research._digest(result),
            )
            event["event_sha256"] = trade_research._digest(event)
            live_session.ledger._append(name, event)
            return dict(event, created=True)
