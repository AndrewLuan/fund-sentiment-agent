"""为影子买卖价格效果准备固定期限、逐折隔离的开发样本。

prepare_shadow_trade_learning 读取 shadow_learning_archive 的最新案例版本、写后
回执及 ShadowStore 中事前冻结的预测与证据证明；在周期、Ledger 和两账户 SQLite
锁内重验当前观察、来源与证明，只选择指定 action 和固定开放日 horizon 的案例。
消费已归档案例前同步事件及回执文件和 Ledger 目录；同步失败时不返回训练样本。
买入预测的是暂定持仓价格盈亏方向，卖出预测的是相对继续持有的暂定价格差方向；
它们分别成集，影子样本不进入主账户已结清交易胜率。缺失、零收益和未成熟观察
保留排除原因，重复表达和不同证据身份保留。

复用 FundRules 的开放日偏移、trade_learning 的预测特征投影与来源归一化，以及
sklearn TimeSeriesSplit。每折以目标日期排序，逐项清除标签在验证截止前不可用、
收益区间重叠、共享预测/场景/证据或来源的训练样本；不把连续持仓先连成大组。
本模块不训练、发信号、提交订单或获取行情。来源真实性、独立时间及公司行为覆盖
保持未知，案例使用自身写后回执而非本次读取时钟作为标签时间。
"""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date

from sklearn.model_selection import TimeSeriesSplit

from . import paired_portfolio_protocol as directories
from . import shadow_learning_archive as archive
from .context_adjustment import validate_adjustment
from .models import Forecast, Method
from .paper import FundRules, _instant, _offset
from .trade_case_archive import _content_hash
from .trade_learning import _source_url, project_prediction_features
from .workflow_proof_audit import _strict_json

_QUALITY = "provisional_shadow_price"
_TARGETS = {
    "buy": "shadow_buy_price_profit_before_distributions_conversions_future_exit_fees",
    "sell": "shadow_sell_vs_hold_price_difference_before_distributions_conversions_exit_fees",
}


def _digest(value):
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _unique_rows(rows, key):
    counts = Counter(row[key] for row in rows)
    return {row[key]: row for row in rows if counts[row[key]] == 1}, counts


def _prediction_inputs(
    session,
    db,
    case,
    predictions,
    prediction_counts,
    evidence,
    evidence_counts,
    methods,
    method_counts,
):
    """核对影子冻结证明，并返回截止前的预测、证据及关联身份。"""
    scenario = case["scenario_id"]
    rows = db.execute(
        "SELECT v.payload_sha256, v.proof, v.verified_at, a.payload "
        "FROM shadow_advice_verified v JOIN shadow_advice a ON a.id = v.id WHERE v.id = ?",
        (scenario,),
    ).fetchall()
    if len(rows) != 1:
        raise ValueError("shadow frozen proof unavailable")
    payload_hash, raw_proof, verified_at, raw_payload = rows[0]
    if (
        not isinstance(raw_payload, str)
        or hashlib.sha256(raw_payload.encode()).hexdigest() != payload_hash
    ):
        raise ValueError("shadow advice payload mismatch")
    proof, payload = _strict_json(raw_proof), _strict_json(raw_payload)
    if payload != case["assumptions"]:
        raise ValueError("shadow frozen assumptions changed")
    prediction = Forecast.model_validate(case["prediction"])
    if payload.get("missing_decision_id") is not None or (
        payload.get("strategy_account") == "sentiment"
        and prediction.method_id == proof.get("cycle", {}).get("frequency_method_id")
    ):
        raise ValueError("missing_evidence_fallback_excluded")
    if (
        proof["prediction"] != prediction.model_dump(mode="json")
        or prediction_counts[prediction.prediction_id] != 1
        or predictions[prediction.prediction_id] != proof["prediction"]
        or _instant(verified_at) > prediction.deadline
        or _instant(verified_at) < prediction.issued_at
    ):
        raise ValueError("shadow prediction proof mismatch")
    dependencies = [prediction]
    if prediction.context_adjustment is not None:
        base_id = prediction.context_adjustment.baseline_prediction_id
        baseline = [row for row in proof["baselines"] if row["prediction_id"] == base_id]
        if (
            len(baseline) != 1
            or prediction_counts[base_id] != 1
            or predictions[base_id] != baseline[0]
        ):
            raise ValueError("shadow baseline proof mismatch")
        dependencies.append(Forecast.model_validate(baseline[0]))
    session.ledger.validate_forecast_dependencies(dependencies)
    frozen_methods = proof["methods"]
    if not isinstance(frozen_methods, dict):
        raise ValueError("shadow methods proof unavailable")
    for dependency in dependencies:
        identity = dependency.method_id
        if method_counts[identity] != 1 or frozen_methods.get(identity) != methods[identity]:
            raise ValueError("shadow method proof mismatch")
    validate_adjustment(
        prediction,
        methods={key: Method.model_validate(value) for key, value in frozen_methods.items()},
        baselines=dependencies[1:],
    )
    proof_evidence, proof_counts = _unique_rows(proof["evidence"], "evidence_id")
    ids = {key for pred in dependencies for key in pred.evidence_ids}
    for identity in ids:
        if (
            evidence_counts[identity] != 1
            or proof_counts[identity] != 1
            or evidence[identity] != proof_evidence[identity]
        ):
            raise ValueError("shadow evidence proof mismatch")
    selected_evidence = [proof_evidence[key] for key in sorted(ids)]
    urls = sorted({_source_url(row["url"]) for row in selected_evidence})
    features = project_prediction_features(prediction.model_dump(mode="json"), selected_evidence)
    return {
        "prediction_ids": [pred.prediction_id for pred in dependencies],
        "evidence_ids": sorted(ids),
        "source_urls": urls,
        "features": {**features, "annotations": []},
        "proof_sha256": hashlib.sha256(raw_proof.encode()).hexdigest(),
        "proof_verified_at": _instant(verified_at).isoformat(),
    }


def _registered_sentiment_origin(session, case, now):
    """从独立周期与缺证账本判断 sentiment 样本来源，不采信影子声明。"""
    from . import forward_cycle_registry as cycles
    from . import sentiment_missing_decision as missing

    prediction = Forecast.model_validate(case["prediction"])
    events, _, _ = cycles._validated_events(session.ledger, now)
    matches = [
        event
        for event in events
        if event["context"]["target_nav_date"] == prediction.target_nav_date.isoformat()
        and prediction.fund_code in event["context"]["funds"]
    ]
    if len(matches) != 1:
        raise ValueError("registered_cycle_origin_unavailable")
    cycle = cycles.read_cycle(session.ledger, matches[0]["cycle_id"])
    context = cycle["context"]
    if (
        cycle["event"] != matches[0]
        or context["snapshot_sha256"] != prediction.data_snapshot_sha256
        or context["base_nav_date"] != prediction.base_nav_date.isoformat()
        or context["target_nav_date"] != prediction.target_nav_date.isoformat()
        or _instant(context["deadline"]) != _instant(prediction.deadline)
    ):
        raise ValueError("registered_cycle_origin_conflict")
    missing_events, _, _ = missing.proofs._records(
        session.ledger, now, missing._EVENTS, missing._OBSERVATIONS, missing._FINALS
    )
    claims = [
        event
        for event in missing_events.values()
        if event["identity"]["cycle_id"] == cycle["cycle_id"]
        and event["identity"]["fund_code"] == prediction.fund_code
    ]
    if len(claims) > 1:
        raise ValueError("missing_evidence_origin_ambiguous")
    if prediction.method_id == context["method_id"]:
        raise ValueError(
            "missing_evidence_fallback_excluded" if claims else "baseline_origin_unavailable"
        )
    if claims:
        raise ValueError("missing_evidence_origin_conflicts_with_sentiment")
    if not prediction.evidence_ids:
        raise ValueError("sentiment_evidence_unavailable")


def _temporal_folds(samples, n_splits, min_train_samples):
    """先按目标日分折，再逐项清除跨折依赖与重叠收益区间。"""
    dates = sorted({sample["target_nav_date"] for sample in samples})
    if len(dates) <= n_splits:
        return [], ["insufficient_independent_dates"]
    folds, failures = [], []
    for number, (train_dates, valid_dates) in enumerate(
        TimeSeriesSplit(n_splits=n_splits).split(dates), 1
    ):
        train_set = {dates[index] for index in train_dates}
        valid_set = {dates[index] for index in valid_dates}
        validation = [
            index for index, row in enumerate(samples) if row["target_nav_date"] in valid_set
        ]
        candidates = [
            index for index, row in enumerate(samples) if row["target_nav_date"] in train_set
        ]
        cutoff = min(_instant(samples[index]["information_cutoff"]) for index in validation)
        first_start = min(samples[index]["holding_start"] for index in validation)
        valid_scenarios = {samples[index]["scenario_id"] for index in validation}
        valid_predictions = {
            item for index in validation for item in samples[index]["prediction_ids"]
        }
        valid_evidence = {item for index in validation for item in samples[index]["evidence_ids"]}
        valid_urls = {item for index in validation for item in samples[index]["source_urls"]}
        train, purged = [], []
        for index in candidates:
            row = samples[index]
            reasons = []
            if _instant(row["label_available_at"]) >= cutoff:
                reasons.append("label_not_available")
            if row["holding_end"] >= first_start:
                reasons.append("holding_interval_overlap")
            if row["scenario_id"] in valid_scenarios:
                reasons.append("shared_scenario")
            if set(row["prediction_ids"]) & valid_predictions:
                reasons.append("shared_prediction")
            if set(row["evidence_ids"]) & valid_evidence:
                reasons.append("shared_evidence")
            if set(row["source_urls"]) & valid_urls:
                reasons.append("shared_source")
            if reasons:
                purged.append({"index": index, "reasons": reasons})
            else:
                train.append(index)
        classes = {samples[index]["label"] for index in train}
        usable = len(train) >= min_train_samples and classes == {0, 1}
        if len(train) < min_train_samples:
            failures.append(f"fold_{number}_insufficient_training_samples")
        if classes != {0, 1}:
            failures.append(f"fold_{number}_insufficient_training_classes")
        folds.append(
            {
                "fold": number,
                "usable": usable,
                "train_indices": train,
                "validation_indices": validation,
                "purged": purged,
                "validation_cutoff": cutoff.isoformat(),
                "validation_holding_start": first_start,
            }
        )
    return folds, failures


def prepare_shadow_trade_learning(session, *, action, horizon, n_splits=2, min_train_samples=4):
    """构建 action×开放日 horizon 的暂定研究样本和逐折隔离计划。"""
    if action not in _TARGETS or type(horizon) is not int or not 1 <= horizon <= 250:
        raise ValueError("invalid shadow action or horizon")
    if type(n_splits) is not int or n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if type(min_train_samples) is not int or min_train_samples < 2:
        raise ValueError("min_train_samples must be at least two")
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check_root,
        archive._reserve_accounts(session) as check_accounts,
    ):
        now = _instant(session.clock())
        current = archive._read_view(session)
        method = archive._method_hash()
        if method != archive._LOADED_METHOD_SHA256:
            raise RuntimeError("shadow calculation source changed; reload modules")
        latest, receipts = archive._read_archive(session.ledger, now)
        if latest:
            archive._sync_file(session.ledger, archive._EVENTS, check_root)
        if receipts:
            archive._sync_file(session.ledger, archive._RECEIPTS, check_root)
        present = {}
        for case in current["cases"]:
            if case.get("valuation_date") is None:
                continue
            body = archive._canonical_case({**case, "method_sha256": method})
            key = archive._case_key(body)
            if key in present:
                raise ValueError("duplicate current shadow observation")
            present[key] = body
        predictions, prediction_counts = _unique_rows(
            session.ledger.records("predictions"), "prediction_id"
        )
        evidence, evidence_counts = _unique_rows(session.ledger.records("evidence"), "evidence_id")
        methods, method_counts = _unique_rows(session.ledger.records("methods"), "method_id")
        samples, excluded, sources = [], [], []
        path = (session.root / "shadow.sqlite3").resolve(strict=True)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            for key, event in sorted(latest.items()):
                case = event["case"]
                if case.get("action") != action:
                    continue
                identity = {
                    "scenario_id": key[0],
                    "valuation_date": key[1],
                    "archive_event_id": event["event_id"],
                }
                try:
                    if case["status"] != "observed" or case["label"] == "unknown":
                        raise ValueError("shadow_observation_unknown")
                    if (
                        case.get("included_in_account_win_rate") is not False
                        or case.get("label_quality") != _QUALITY
                    ):
                        raise ValueError("shadow_quality_mismatch")
                    if present.get(key) != case or _content_hash(case) != event["content_sha256"]:
                        raise ValueError("shadow_observation_changed")
                    receipt = receipts.get(event["event_id"])
                    if receipt is None:
                        raise ValueError("shadow_receipt_unavailable")
                    if archive.verify_source(case.get("source")) != "verified":
                        raise ValueError("shadow_source_changed")
                    rules = FundRules.model_validate(case["assumptions"]["rules"])
                    start = date.fromisoformat(case["target_nav_date"])
                    if _offset(start, horizon, rules).isoformat() != case["valuation_date"]:
                        raise ValueError("outside_fixed_horizon")
                    if case["label"] == "zero":
                        raise ValueError("zero_price_effect")
                    if case.get("strategy_account") == "sentiment":
                        _registered_sentiment_origin(session, case, now)
                    inputs = _prediction_inputs(
                        session,
                        db,
                        case,
                        predictions,
                        prediction_counts,
                        evidence,
                        evidence_counts,
                        methods,
                        method_counts,
                    )
                    available = _instant(receipt["observed_at"])
                    cutoff = _instant(case["information_cutoff"])
                    if not cutoff < available <= now:
                        raise ValueError("shadow_label_time_invalid")
                    samples.append(
                        {
                            **identity,
                            "archive_content_sha256": event["content_sha256"],
                            "archive_receipt_observed_at": available.isoformat(),
                            "case_id": f"{key[0]}:{key[1]}",
                            "strategy_account": case["strategy_account"],
                            "fund_code": case["fund_code"],
                            "target_nav_date": start.isoformat(),
                            "holding_start": start.isoformat(),
                            "holding_end": case["valuation_date"],
                            "information_cutoff": cutoff.isoformat(),
                            "label_available_at": available.isoformat(),
                            "label": 1 if case["label"] == "positive" else 0,
                            "metric": case["metric"],
                            "metric_exact": case["metric_exact"],
                            "sample_type": "shadow_hypothesis",
                            "label_quality": _QUALITY,
                            "included_in_account_win_rate": False,
                            **inputs,
                        }
                    )
                    sources.append(case)
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                    AttributeError,
                    ArithmeticError,
                    sqlite3.Error,
                    OSError,
                ) as exc:
                    excluded.append({**identity, "reason": str(exc) or type(exc).__name__})
        samples.sort(
            key=lambda row: (row["target_nav_date"], row["scenario_id"], row["valuation_date"])
        )
        if len({row["scenario_id"] for row in samples}) != len(samples):
            raise ValueError("multiple samples for a scenario and fixed horizon")
        folds, reasons = _temporal_folds(samples, n_splits, min_train_samples)
        archive._check_sources(sources)
        check_accounts()
        check_root()
        finished = _instant(session.clock())
        if finished < now or archive._method_hash() != method:
            raise ValueError("shadow training input changed during preparation")
    protocol = {
        "action": action,
        "horizon_open_sessions": horizon,
        "probability_target": _TARGETS[action],
        "label_quality": _QUALITY,
        "sample_type": "shadow_hypothesis",
        "included_in_account_win_rate": False,
        "n_splits": n_splits,
        "min_train_samples": min_train_samples,
    }
    return {
        "schema": "shadow_trade_learning_v1",
        "generated_at": finished.isoformat(),
        "protocol": protocol,
        "status": "insufficient_data" if reasons else "ready",
        "reasons": reasons,
        "samples": samples,
        "excluded": excluded,
        "folds": folds,
        "input_sha256": _digest({"protocol": protocol, "samples": samples, "excluded": excluded}),
        "split_sha256": _digest({"protocol": protocol, "folds": folds}),
        "source_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "corporate_action_coverage": "unknown",
    }
