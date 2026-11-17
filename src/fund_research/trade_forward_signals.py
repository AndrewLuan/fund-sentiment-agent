"""将开发推理冻结为本地前向研究记录。"""

import hashlib
import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import (
    paired_portfolio_protocol,
    trade_baseline_registry,
    trade_case_archive,
    trade_future_inference,
    trade_model_publish,
    trade_paired_baseline,
    trade_research,
    trusted_model_bytes,
)
from .daily_supervision import read_account_snapshots, verify_snapshot, verify_source
from .paper import _instant


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source_hash()
_NAME = "trade_forward_signals"
_RECEIPTS = "trade_forward_signal_receipts"


def _receipts(ledger, records, now):
    targets = {r["event_id"]: r for r in records}
    found, seen = {}, set()
    for receipt in ledger._read(_RECEIPTS):
        try:
            row = targets[receipt["event_id_ref"]]
            observed = _instant(receipt["observed_at"])
            if (
                receipt["receipt_id"] in seen
                or receipt["event_id_ref"] in found
                or row["identity"].get("protocol") != "development_signal_v3"
                or receipt["signal_sha256"] != row["event_sha256"]
                or receipt["receipt_sha256"]
                != trade_research._digest(
                    {k: v for k, v in receipt.items() if k != "receipt_sha256"}
                )
                or receipt["durability"] != "file_and_ancestor_fsync_pinned_v1"
                or not _instant(row["recorded_at"]) <= observed < _instant(row["deadline"])
                or observed > now
            ):
                raise ValueError("invalid signal receipt")
            uuid.UUID(receipt["receipt_id"])
            seen.add(receipt["receipt_id"])
            found[receipt["event_id_ref"]] = receipt
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid signal receipt") from exc
    return found


def _records(ledger, now):
    records = ledger._read(_NAME)
    registry = ledger._read(trade_model_publish._NAME)
    receipts = _receipts(ledger, records, now)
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
        if protocol not in (
            "development_signal_v1",
            "development_signal_v2",
            "development_signal_v3",
        ):
            raise ValueError("invalid signal protocol")
        baseline_verification = "legacy_unpaired"
        if protocol in ("development_signal_v2", "development_signal_v3"):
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
        timing_verification = "unverified"
        if protocol == "development_signal_v3":
            baseline_rows = trade_baseline_registry._read_validated(ledger, now)
            matching = [b for b in baseline_rows if b["event_id"] == row.get("baseline_event_id")]
            model_receipt = trade_model_publish._read_receipts(ledger, registry, now).get(
                model["event_id"]
            )
            if len(matching) == 1 and model_receipt:
                registered = matching[0]
                proof = registered.get("durability_receipt")
                started = _instant(row["started_at"])
                if (
                    proof
                    and registered["baseline_id"] == baseline["baseline_id"]
                    and registered["event_sha256"] == row.get("baseline_event_sha256")
                    and proof["receipt_sha256"] == row.get("baseline_receipt_sha256")
                    and model_receipt["receipt_sha256"] == row.get("model_receipt_sha256")
                    and _instant(proof["observed_at"]) < started
                    and _instant(model_receipt["observed_at"])
                    < started
                    <= _instant(row["recorded_at"])
                    and registered["baseline_verification"] == "verified"
                    and registered["identity"] == baseline["identity"]
                    and row["event_id"] in receipts
                    and _current_v3_sources(ledger, row, model, forecast)
                    and _historical_training_sources(ledger, model)
                ):
                    timing_verification = "verified"
                else:
                    baseline_verification = "baseline_method_unavailable"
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
        verified_records.append(
            dict(
                row,
                baseline_verification=baseline_verification,
                timing_verification=timing_verification,
                signal_completed_at=(
                    receipts[row["event_id"]]["observed_at"]
                    if timing_verification == "verified"
                    else None
                ),
            )
        )
    return verified_records


def _current_v3_sources(ledger, row, model, forecast):
    """验证可重放来源；缺失或变化不能赋予可信时序状态。"""
    try:
        if _source_hash() != _LOADED_SOURCE or row["signal_source_sha256"] != _LOADED_SOURCE:
            return False
        if (
            trade_future_inference._source_hash() != trade_future_inference._LOADED_SOURCE
            or row["inference_method_sha256"] != trade_future_inference._LOADED_SOURCE
        ):
            return False
        data = trusted_model_bytes.read_bytes(
            ledger.root.parent / "trade-models", model["model_sha256"]
        )
        if hashlib.sha256(data).hexdigest() != model["model_sha256"]:
            return False
        snapshot = ledger.root / "snapshots" / (forecast["data_snapshot_sha256"] + ".csv")
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != forecast["data_snapshot_sha256"]:
            return False
        names = ("predictions", "evidence", "methods", "sentiment_snapshots", "annotations")
        counts = row["dependency_counts"]
        if set(counts) != set(names) or any(
            type(counts[name]) is not int or counts[name] < 0 for name in names
        ):
            return False
        dependencies = {}
        for name in names:
            current = ledger.records(name)
            if len(current) < counts[name]:
                return False
            dependencies[name] = current[: counts[name]]
        return trade_research._digest(dependencies) == row["dependency_sha256"]
    except (KeyError, TypeError, ValueError, OSError):
        return False


def _historical_training_sources(ledger, model):
    """重放冻结训练引用；覆盖证明未实现时保持未知。"""
    try:
        runs = trade_research._read_runs(ledger, model["identity"]["research_run_id"])
        if (
            not runs
            or runs[-1]["event_id"] != model["identity"]["research_event_id"]
            or runs[-1]["status"] != "completed"
        ):
            return False
        run = runs[-1]
        events, _ = trade_case_archive._validated_events(ledger)
        index = {e["event_id"]: e for e in events}
        manifest = run["result"]["case_input_manifest"]
        refs = run["identity"]["case_events"]
        if (
            len(manifest["event_ids"]) != len(set(manifest["event_ids"]))
            or set(manifest["event_ids"]) != {ref["event_id"] for ref in refs}
            or len(refs) != len(manifest["event_ids"])
        ):
            return False
        output = dict(
            generated_at=manifest["generated_at"],
            cases=[index[event_id]["case"] for event_id in manifest["event_ids"]],
        )
        if (
            trade_research._digest(output) != manifest["input_sha256"]
            or run["result"].get("input_sha256") != manifest["input_sha256"]
        ):
            return False
        for ref in refs:
            event = index[ref["event_id"]]
            case = event["case"]
            if any(
                event[k] != ref[k]
                for k in ("event_id", "account_id", "buy_order_id", "content_sha256")
            ):
                return False
            snapshot = case["verified_snapshot"]
            if not verify_snapshot("buy", snapshot, case["account_id"])["verified"]:
                return False
            if verify_source(snapshot["inputs"].get("source")) != "verified":
                return False
            forecast_source = case["forecast_snapshot"]
            if (
                forecast_source["sha256"] != case["prediction"]["data_snapshot_sha256"]
                or hashlib.sha256(Path(forecast_source["path"]).read_bytes()).hexdigest()
                != forecast_source["sha256"]
            ):
                return False
        # 公司行为覆盖的可信认证尚未提供，来源齐全也不能推断训练标签可信。
        return False
    except (KeyError, TypeError, ValueError, OSError, AttributeError):
        return False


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
        protocol="development_signal_v3",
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
            started = _instant(live_session.clock())
            accounts_before = {
                account: read_account_snapshots(
                    live_session.paper.path, account, include_requests=True
                )
                for account in expected_accounts
            }
            _, features, registry, checked, deps, independence = trade_future_inference._freeze(
                live_session, prediction_id, policy
            )
            dependency_names = (
                "predictions",
                "evidence",
                "methods",
                "sentiment_snapshots",
                "annotations",
            )
            captured_dependencies = {
                name: live_session.ledger.records(name) for name in dependency_names
            }
            if trade_research._digest(captured_dependencies) != deps:
                raise ValueError("signal dependencies changed during capture")
            dependency_counts = {
                name: len(captured_dependencies[name]) for name in dependency_names
            }
            _check_model_accounts(live_session.ledger, registry, expected_accounts)
            baseline_rows = trade_baseline_registry._read_validated(live_session.ledger, started)
            candidates = [
                b
                for b in baseline_rows
                if b["identity"]["model_event_id"] == registry["event_id"]
                and b["baseline_verification"] == "verified"
                and b.get("durability_receipt")
            ]
            model_rows = live_session.ledger._read(trade_model_publish._NAME)
            model_receipt = trade_model_publish._read_receipts(
                live_session.ledger, model_rows, started
            ).get(registry["event_id"])
            if len(candidates) != 1 or not model_receipt:
                raise ValueError("certified baseline or model receipt unavailable")
            baseline = candidates[0]
            if (
                _instant(baseline["durability_receipt"]["observed_at"]) >= started
                or _instant(model_receipt["observed_at"]) >= started
            ):
                raise ValueError("model and baseline must precede signal start")
    result = trade_future_inference.predict_live_development(live_session, prediction_id, policy)
    if result.get("status") != "provisional":
        raise ValueError("inference unavailable: " + "; ".join(result.get("reasons", [])))
    with live_session.lock:
        with (
            live_session.ledger.lock,
            paired_portfolio_protocol._pinned_root(live_session.ledger) as check_root,
        ):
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
            current_baselines = trade_baseline_registry._read_validated(live_session.ledger, now)
            current_baseline = next(
                (b for b in current_baselines if b["event_id"] == baseline["event_id"]), None
            )
            current_model_receipt = trade_model_publish._read_receipts(
                live_session.ledger, live_session.ledger._read(trade_model_publish._NAME), now
            ).get(registry["event_id"])
            if current_baseline != baseline or current_model_receipt != model_receipt:
                raise ValueError("signal baseline or model receipt changed")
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
                dependency_counts=dependency_counts,
                signal_source_sha256=_LOADED_SOURCE,
                inference_method_sha256=result["method_sha256"],
                baseline=current_baseline,
                baseline_event_id=baseline["event_id"],
                baseline_event_sha256=baseline["event_sha256"],
                baseline_receipt_sha256=baseline["durability_receipt"]["receipt_sha256"],
                model_receipt_sha256=model_receipt["receipt_sha256"],
                started_at=started.isoformat(),
                result=result,
                result_sha256=trade_research._digest(result),
            )
            event["event_sha256"] = trade_research._digest(event)
            check_root()
            live_session.ledger._append(name, event)
            check_root()
            paired_portfolio_protocol._sync_ledger_directory(live_session.ledger)
            check_root()
            observed = _instant(live_session.clock())
            if observed < now or observed >= _instant(event["deadline"]):
                raise ValueError("signal persistence observation outside deadline")
            _, after_features, after_registry, after_checked, after_deps, after_independence = (
                trade_future_inference._freeze(live_session, prediction_id, policy)
            )
            after_baselines = trade_baseline_registry._read_validated(
                live_session.ledger, after_checked
            )
            after_accounts = {
                account: read_account_snapshots(
                    live_session.paper.path, account, include_requests=True
                )
                for account in expected_accounts
            }
            if (
                trade_research._digest(stable(after_features))
                != trade_research._digest(stable(current))
                or after_registry != registry
                or after_deps != deps
                or after_independence != independence
                or baseline not in after_baselines
                or trade_research._digest(accounts_before) != trade_research._digest(after_accounts)
                or after_checked < observed
            ):
                raise ValueError("signal dependencies changed after persistence")
            observed = _instant(live_session.clock())
            if observed < after_checked or observed >= _instant(event["deadline"]):
                raise ValueError("signal persistence observation outside deadline")
            check_root()
            receipt = dict(
                receipt_id=uuid.uuid4().hex,
                event_id_ref=event["event_id"],
                signal_sha256=event["event_sha256"],
                observed_at=observed.isoformat(),
                durability="file_and_ancestor_fsync_pinned_v1",
            )
            receipt["receipt_sha256"] = trade_research._digest(receipt)
            live_session.ledger._append(_RECEIPTS, receipt)
            check_root()
            finished = _instant(live_session.clock())
            if finished < observed:
                raise ValueError("signal clock moved backwards after receipt")
            validated = _records(live_session.ledger, finished)
            final_accounts = {
                account: read_account_snapshots(
                    live_session.paper.path, account, include_requests=True
                )
                for account in expected_accounts
            }
            selected = next((r for r in validated if r["event_id"] == event["event_id"]), None)
            check_root()
            if (
                selected is None
                or event["event_id"]
                not in _receipts(live_session.ledger, live_session.ledger._read(_NAME), finished)
                or trade_research._digest(accounts_before) != trade_research._digest(final_accounts)
            ):
                raise ValueError("signal receipt or dependencies changed")
            return dict(selected, created=True)
