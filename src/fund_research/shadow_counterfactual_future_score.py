"""只读评分固定期限影子预测与相同案例的已到账净利标签。

沿用事前评价协议和基金开放日覆盖网格；仅对同计划、基金、目标日、预测、模型
的准时信号和已确认的按期到账非零标签配对，比较冻结训练频率基线。模型和基线
使用相同样本、目标日期等权 Brier 与对数损失；保留来源重叠和全部覆盖窗口。
结果是本机暂定观察，独立来源、时钟及正式前向优效仍保持各自状态。
"""

import hashlib
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from . import experiment
from . import paired_portfolio_protocol as directories
from . import shadow_counterfactual_archive as archive
from . import shadow_counterfactual_evaluation_plan as evaluation_plans
from . import shadow_counterfactual_evaluation_signal as evaluation_signals
from . import shadow_counterfactual_future_coverage as coverage
from . import shadow_counterfactual_future_signal as signals
from . import shadow_counterfactual_model_registry as models
from . import shadow_counterfactual_protocol as plans
from .paper import _instant


def _source_hash():
    paths = (
        Path(__file__),
        Path(coverage.__file__),
        Path(signals.__file__),
        Path(archive.__file__),
        Path(evaluation_plans.__file__),
        Path(evaluation_signals.__file__),
        Path(experiment.__file__),
    )
    return directories._digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


_LOADED_SOURCE = _source_hash()


def _metrics(rows, key):
    """复用日期等权指标，以同样权重计算 sklearn 对数损失。"""
    labels = pd.Series([row["label"] for row in rows])
    dates = pd.Series([row["target_nav_date"] for row in rows])
    probabilities = np.asarray([row[key] for row in rows], dtype=float)
    result = experiment._metrics(labels, probabilities, dates)
    result["binary_accuracy_at_half"] = result.pop("direction_accuracy")
    result.pop("forecast_coverage", None)
    counts = Counter(dates)
    weights = np.asarray([1 / counts[day] for day in dates])
    result["log_loss"] = float(
        log_loss(labels, probabilities, labels=[0, 1], sample_weight=weights)
    )
    return result


def _report_metrics(rows):
    if not rows:
        return {"status": "waiting", "reason": "no_eligible_pairs", "n": 0}
    model, baseline = _metrics(rows, "probability"), _metrics(rows, "baseline_probability")
    return {
        "status": "observed",
        "n": len(rows),
        "model": model,
        "baseline": baseline,
        "brier_improvement": baseline["brier_score"] - model["brier_score"],
    }


_URL_RELATION = {"no_common_url": "no_common_url", "overlap": "overlap", "unknown": "unknown"}


def _presentation_rows(rows):
    """将已有 URL 比较结果表述为 URL 关系，保留独立性未知。"""
    output = deepcopy(rows)
    for row in output:
        for key in ("signal", "signal_v1", "signal_v2"):
            signal = row.get(key, {})
            if "source_overlap" in signal:
                signal["normalized_url_overlap"] = _URL_RELATION.get(
                    signal.pop("source_overlap"), "unknown"
                )
                signal["source_independence"] = "unknown"
    return output


def _presentation_coverage(value):
    result = deepcopy(value)
    if isinstance(result.get("rows"), list):
        result["rows"] = _presentation_rows(result["rows"])
    if "source_overlap_policy" in result:
        result["source_overlap_policy"] = "preserve_and_report_no_common_normalized_url_subset"
    return result


def _pairs(
    coverage_rows,
    plan,
    signal_rows,
    archived,
    receipts,
    confirmations,
    model,
    *,
    signal_field="signal",
    evaluation_plan_id=None,
    registered=None,
    cross_version_conflicts=frozenset(),
):
    """核对已认证输入的全部关联；每个预期窗口仍有自己的状态。"""
    protocol, deps = plan["identity"]["protocol"], plan["identity"]["dependencies"]
    signal_by_id = {item["opportunity"]["opportunity_id"]: item for item in signal_rows}
    if len(signal_by_id) != len(signal_rows):
        raise ValueError("ambiguous signal opportunity")
    by_case = {item["event_id"]: item for item in archived.values()}
    if len(by_case) != len(archived):
        raise ValueError("ambiguous archived case")
    expected_training = [row["case_id"] for row in model["evaluation"]["samples"]]
    if (
        model["event_id"] != deps["model_event_id"]
        or model["model_sha256"] != deps["model_sha256"]
        or model["model_id"] != protocol["model_id"]
        or directories._digest(model["evaluation"]["samples"]) != deps["baseline"]["sample_sha256"]
    ):
        raise ValueError("fixed-horizon model or baseline training identity changed")
    windows = Counter((row["fund_code"], row["target_nav_date"]) for row in coverage_rows)
    signal_refs = Counter(
        row.get(signal_field, {}).get("opportunity_id")
        for row in coverage_rows
        if row.get(signal_field, {}).get("opportunity_id")
    )
    case_refs = Counter(
        row.get("archive", {}).get("case_event_id")
        for row in coverage_rows
        if row.get("archive", {}).get("case_event_id")
    )
    scored, annotated, used_signals, used_cases = [], [], set(), set()
    for original in coverage_rows:
        row = deepcopy(original)
        row["scoring"] = {"status": "excluded", "reason": "not_paired"}
        annotated.append(row)
        if (
            windows[(row["fund_code"], row["target_nav_date"])] > 1
            or signal_refs[row.get(signal_field, {}).get("opportunity_id")] > 1
            or case_refs[row.get("archive", {}).get("case_event_id")] > 1
        ):
            row["scoring"] = {"status": "unknown", "reason": "duplicate_window_signal_or_case"}
            continue
        forecast_identity = row.get("prediction", {})
        if forecast_identity.get("intent_id") and forecast_identity.get("prediction_id"):
            key = signals._hash(
                [
                    protocol["plan_id"],
                    forecast_identity["intent_id"],
                    forecast_identity["prediction_id"],
                ]
            )
            if key in cross_version_conflicts:
                row["scoring"] = {
                    "status": "unknown",
                    "reason": "cross_version_opportunity_conflict",
                }
                continue
        if row["window_status"] != "due" or row["scope_status"] != "eligible":
            row["scoring"]["reason"] = "window_not_due_or_subscription_disabled"
            continue
        for part, allowed in (
            ("prediction", {"timely_eligible"}),
            (signal_field, {"timely"}),
            ("case", {"positive", "negative"}),
            ("archive", {"confirmed"}),
        ):
            if row[part]["status"] not in allowed:
                row["scoring"]["reason"] = f"{part}:{row[part]['status']}"
                break
        else:
            try:
                signal_id = row[signal_field]["opportunity_id"]
                event_id = row["archive"]["case_event_id"]
                if signal_id in used_signals or event_id in used_cases:
                    raise ValueError("duplicate signal or case assignment")
                signal = signal_by_id[signal_id]
                if signal_field == "signal_v2" and not coverage._v2_binding_valid(
                    signal, evaluation_plan_id, registered
                ):
                    raise ValueError("evaluation binding unavailable")
                event = by_case[event_id]
                receipt, confirmation = receipts[event_id], confirmations[event_id]
                opportunity, result = signal["opportunity"], signal["result"]
                ident, frozen, case = (
                    opportunity["identity"],
                    opportunity["dependencies"],
                    event["case"],
                )
                forecast = frozen["forecast"]
                probability = result["fixed_horizon_net_profit_probability"]
                baseline = result["baseline_probability"]
                deadline = _instant(frozen["deadline"])
                if (
                    signal["status"] != "predicted"
                    or signal["opportunity_timing"] != "within_deadline"
                    or signal["opportunity_receipt"] is None
                    or signal["result_event"] is None
                    or signal["completion"] is None
                    or signal["result_receipt"] is None
                    or not _instant(signal["opportunity_receipt"]["observed_at"])
                    <= _instant(signal["result_event"]["started_at"])
                    <= _instant(signal["result_event"]["recorded_at"])
                    <= _instant(signal["result_receipt"]["observed_at"])
                    <= _instant(signal["completion"]["observed_at"])
                    <= deadline
                    or deadline > _instant(row["window_cutoff"])
                    or ident["plan_id"] != protocol["plan_id"]
                    or ident["model_id"] != protocol["model_id"]
                    or ident["prediction_id"] != row["prediction"]["prediction_id"]
                    or ident["intent_id"] != row["prediction"]["intent_id"]
                    or forecast["prediction_id"] != ident["prediction_id"]
                    or forecast["fund_code"] != row["fund_code"]
                    or forecast["target_nav_date"] != row["target_nav_date"]
                    or _instant(forecast["information_cutoff"]) < _instant(protocol["start_at"])
                    or case["status"] != "observed"
                    or case["reason"] is not None
                    or case["label_target"] != plans._SHADOW_TARGET
                    or case["label_quality"] != "provisional_shadow_registered_ledger"
                    or case["plan_id"] != ident["plan_id"]
                    or case["fund_code"] != row["fund_code"]
                    or case["target_nav_date"] != row["target_nav_date"]
                    or case["prediction_id"] != ident["prediction_id"]
                    or case["scenario_key"] != row["case"]["scenario_key"]
                    or case["forecast_sha256"] != directories._digest(forecast)
                    or case["label"] != row["case"]["status"]
                    or type(case["binary_label"]) is not int
                    or case["binary_label"] != {"positive": 1, "negative": 0}[case["label"]]
                    or event["case_sha256"] != row["archive"]["case_sha256"]
                    or confirmation["confirmed_at"] != row["archive"]["confirmed_at"]
                    or confirmation["receipt_sha256"] != receipt["receipt_sha256"]
                    or result["probability_target"] != plans._SHADOW_TARGET
                    or result["model_event_id"] != deps["model_event_id"]
                    or result["model_sha256"] != deps["model_sha256"]
                    or result["model_completion_sha256"] != deps["model_completion_sha256"]
                    or result["baseline_case_ids"] != expected_training
                    or any(
                        isinstance(x, bool)
                        or not isinstance(x, (int, float))
                        or not math.isfinite(x)
                        or not 0 <= x <= 1
                        for x in (probability, baseline)
                    )
                    or not math.isclose(
                        baseline, deps["baseline"]["probability"], rel_tol=1e-12, abs_tol=1e-12
                    )
                ):
                    raise ValueError("signal, model, case or timing mismatch")
                if row[signal_field]["source_overlap"] not in _URL_RELATION:
                    raise ValueError("normalized URL relation unavailable")
                sample = {
                    "plan_id": ident["plan_id"],
                    "fund_code": row["fund_code"],
                    "target_nav_date": row["target_nav_date"],
                    "prediction_id": ident["prediction_id"],
                    "model_id": ident["model_id"],
                    "opportunity_id": signal_id,
                    "case_event_id": event_id,
                    "case_sha256": event["case_sha256"],
                    "label_confirmed_at": confirmation["confirmed_at"],
                    "label": case["binary_label"],
                    "probability": float(probability),
                    "baseline_probability": float(baseline),
                    "normalized_url_overlap": _URL_RELATION[row[signal_field]["source_overlap"]],
                }
                scored.append(sample)
                used_signals.add(signal_id)
                used_cases.add(event_id)
                row["scoring"] = {
                    "status": "paired",
                    "opportunity_id": signal_id,
                    "case_event_id": event_id,
                }
            except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
                row["scoring"] = {"status": "unknown", "reason": str(exc)}
    return annotated, scored


def evaluate_paired_future_scores(session, *, evaluation_plan_id):
    """只读获取全部预期窗口、可核实配对和两类日期等权分数。"""
    try:
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            if (
                _source_hash() != _LOADED_SOURCE
                or coverage._source_hash() != coverage._LOADED_SOURCE
            ):
                return {"status": "unknown", "reason": "evaluation_source_changed"}
            grid = coverage.evaluate_expected_coverage(
                session, evaluation_plan_id=evaluation_plan_id
            )
            if grid.get("status") != "observed":
                return {"status": "waiting", "reason": "coverage_unavailable", "coverage": grid}
            registered = evaluation_plans.read_future_evaluation(session, evaluation_plan_id)
            if registered.get("status") != "registered" or grid.get("model_status") != "available":
                return {
                    "status": "waiting",
                    "reason": "model_or_evaluation_dependencies_unavailable",
                    "coverage": grid,
                }
            plan = registered["event"]
            deps = plan["identity"]["dependencies"]
            archive_state = archive._records(session.ledger, _instant(session.clock()))
            model_state = models._records(session.ledger, _instant(session.clock()))
            signal_rows = signals.read_future_signals(session)
            v2_signal_rows = evaluation_signals.read_evaluation_signals(session)
            v1_records = signals._records(session.ledger, _instant(session.clock()))
            v2_records = evaluation_signals._records(session.ledger, _instant(session.clock()))
            conflicts = set(v1_records[0]) & set(v2_records[0])
            model = model_state[0][deps["model_event_id"]]
            annotated, paired = _pairs(
                grid["rows"],
                plan,
                signal_rows,
                *archive_state,
                model,
                cross_version_conflicts=conflicts,
            )
            annotated_v2, paired_v2 = _pairs(
                grid["rows"],
                plan,
                v2_signal_rows,
                *archive_state,
                model,
                signal_field="signal_v2",
                evaluation_plan_id=evaluation_plan_id,
                registered=registered,
                cross_version_conflicts=conflicts,
            )
            for row, v2_row in zip(annotated, annotated_v2, strict=True):
                row["scoring_v1"] = row["scoring"]
                row["scoring_v2"] = v2_row["scoring"]
            later = _instant(session.clock())
            if later < now:
                return {"status": "unknown", "reason": "evaluation_clock_moved_backwards"}
            next_grid = coverage.evaluate_expected_coverage(
                session, evaluation_plan_id=evaluation_plan_id
            )

            def comparable(value):
                return {key: item for key, item in value.items() if key != "observed_at"}

            if (
                next_grid.get("status") != "observed"
                or comparable(grid) != comparable(next_grid)
                or evaluation_plans.read_future_evaluation(session, evaluation_plan_id)
                != registered
                or archive._records(session.ledger, _instant(session.clock())) != archive_state
                or models._records(session.ledger, _instant(session.clock())) != model_state
                or signals.read_future_signals(session) != signal_rows
                or evaluation_signals.read_evaluation_signals(session) != v2_signal_rows
                or signals._records(session.ledger, _instant(session.clock())) != v1_records
                or evaluation_signals._records(session.ledger, _instant(session.clock()))
                != v2_records
                or _source_hash() != _LOADED_SOURCE
                or coverage._source_hash() != coverage._LOADED_SOURCE
            ):
                return {
                    "status": "unknown",
                    "reason": "evaluation_inputs_changed",
                    "coverage": next_grid,
                }
            if _instant(session.clock()) < later:
                return {"status": "unknown", "reason": "evaluation_clock_moved_backwards"}
            source_counts = dict(Counter(row["normalized_url_overlap"] for row in paired))
            overall = _report_metrics(paired)
            no_common_url = _report_metrics(
                [row for row in paired if row["normalized_url_overlap"] == "no_common_url"]
            )
            v2_no_common_url = _report_metrics(
                [row for row in paired_v2 if row["normalized_url_overlap"] == "no_common_url"]
            )
            result = {
                "schema": "shadow_counterfactual_future_score_v1",
                "status": "observed" if paired or paired_v2 else "waiting",
                "evaluation_plan_id": evaluation_plan_id,
                "evaluation_plan_event_sha256": plan["event_sha256"],
                "label_target": plans._SHADOW_TARGET,
                "label_quality": "provisional_shadow_registered_ledger",
                "coverage": _presentation_coverage(grid),
                "windows": _presentation_rows(annotated),
                "paired_samples": paired,
                "paired_metrics": overall,
                "no_common_normalized_url_metrics": no_common_url,
                "normalized_url_overlap_counts": source_counts,
                "legacy_top_level_metrics_signal_version": "v1",
                "signal_versions": {
                    "v1": {
                        "paired_samples": paired,
                        "paired_metrics": overall,
                        "no_common_normalized_url_metrics": no_common_url,
                        "normalized_url_overlap_counts": source_counts,
                        "evaluation_binding": "not_established",
                        "model_selection_time_authentication": "unknown",
                    },
                    "v2": {
                        "paired_samples": paired_v2,
                        "paired_metrics": _report_metrics(paired_v2),
                        "no_common_normalized_url_metrics": v2_no_common_url,
                        "normalized_url_overlap_counts": dict(
                            Counter(row["normalized_url_overlap"] for row in paired_v2)
                        ),
                        "evaluation_binding": "predeclared_local_observation",
                        "model_selection_time_authentication": "unknown",
                    },
                },
                "source_independence": "unknown",
                "author_independence": "unknown",
                "content_independence": "unknown",
                "audience_independence": "unknown",
                "formal_forward_superiority_eligible": False,
                "included_in_account_win_rate": False,
                "model_selection_time_authentication": "unknown",
                "independent_time_authentication": "unknown",
                "source_authentication": "unknown",
                "corporate_action_coverage": "unknown",
            }
            if not paired and not paired_v2:
                result["reason"] = "no_eligible_pairs"
            return result
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        return {"status": "unknown", "reason": "evaluation_verification_failed", "detail": str(exc)}
