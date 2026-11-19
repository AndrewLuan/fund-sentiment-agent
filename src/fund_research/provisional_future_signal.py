"""固定暂定模型对未来模拟买入最终净盈利的独立研究信号。

freeze_provisional_profit_signal 读取指定模型、预测意图及预测，复用既有输入冻结、
净值快照和特征投影；模型回执及训练标签须早于信息截止，训练持仓须结束于目标日前。
在周期与账本锁内核对依赖，锁外执行已登记 sklearn Pipeline，再在锁内重验并追加
不可变事件与写后观察。最终重验至回执同步期间持有账户 SQLite 写保留锁，阻止
独立账户写入改变正在核验的训练案例。相同模型及预测重试复用原事件；缺回执保持未知，跨截止的
写后观察标为迟到。信号只描述模拟买入最终净盈利概率，原始次日净值涨跌概率独立
保存；本模块不下单、不选择策略、不访问网络或外部模型。
来源、独立时钟、资金总额和公司行为覆盖的认证沿用暂定研究边界。
"""

import hashlib
import io
import os
import re
import uuid
from collections import Counter
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import context_adjustment, trade_future_inference, trade_learning, trusted_model_bytes
from . import ledger as ledger_module
from . import paired_portfolio_protocol as directories
from . import provisional_model_registry as models
from . import provisional_trade_cases as cases
from . import provisional_trade_research as research
from . import sentiment_forecast_intent as forecasts
from . import sentiment_input_registry as inputs
from .models import Forecast, Method
from .paper import _instant

_NAME = "provisional_future_profit_signals"
_RECEIPTS = "provisional_future_profit_signal_receipts"
_SCHEMA = "provisional_future_profit_signal_v1"
_TARGET = "positive_final_net_profit_among_completed_nonzero_cases"
_QUALITY = "provisional_simulated_ledger"


def _source_hash():
    """固定本信号及输入、模型和推理所用代码的当前身份。"""
    digest = hashlib.sha256()
    for module in (
        context_adjustment,
        ledger_module,
        directories,
        models,
        cases,
        research,
        forecasts,
        inputs,
        trade_future_inference,
        trade_learning,
        trusted_model_bytes,
    ):
        raw = Path(module.__file__).read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    raw = Path(__file__).read_bytes()
    digest.update(len(raw).to_bytes(8, "big"))
    digest.update(raw)
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def _sync(ledger, name, check):
    check()
    with (ledger.root / f"{name}.jsonl").open("rb") as handle:
        os.fsync(handle.fileno())
    directories._sync_ledger_directory(ledger)
    check()


def _records(ledger, now):
    """检查全部信号和回执的身份、时间和内容。"""
    events, receipts = ledger._read(_NAME), ledger._read(_RECEIPTS)
    by_event, logical, found = {}, set(), {}
    for event in events:
        try:
            identity, result = event["identity"], event["result"]
            key = (identity["model_id"], identity["prediction_id"], identity["intent_id"])
            if (
                set(event)
                != {
                    "schema",
                    "signal_id",
                    "event_id",
                    "identity",
                    "dependency_sha256",
                    "started_at",
                    "recorded_at",
                    "deadline",
                    "result",
                    "event_sha256",
                }
                or set(identity) != {"model_id", "prediction_id", "intent_id", "protocol"}
                or identity["protocol"] != _SCHEMA
                or any(not isinstance(x, str) or not x.strip() for x in key)
                or any(
                    not isinstance(event[field], str)
                    or re.fullmatch(r"[0-9a-f]{64}", event[field]) is None
                    for field in ("signal_id", "dependency_sha256", "event_sha256")
                )
                or event["schema"] != _SCHEMA
                or event["event_id"] in by_event
                or key in logical
                or event["signal_id"] != research._digest(identity)
                or event["event_sha256"]
                != research._digest({k: v for k, v in event.items() if k != "event_sha256"})
                or result["probability_target"] != _TARGET
                or result["label_quality"] != _QUALITY
                or result["formal_model_authorization"] is not False
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or not 0 <= value <= 1
                    for value in (
                        result["net_profit_probability"],
                        result["training_prior_probability"],
                        result["nav_p_up"],
                    )
                )
                or date.fromisoformat(result["target_nav_date"]).isoformat()
                != result["target_nav_date"]
                or not _instant(result["information_cutoff"])
                <= _instant(event["started_at"])
                <= _instant(event["recorded_at"])
                <= min(_instant(event["deadline"]), now)
            ):
                raise ValueError("invalid provisional signal event")
            uuid.UUID(event["event_id"])
            by_event[event["event_id"]] = event
            logical.add(key)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid provisional signal event") from exc
    for receipt in receipts:
        try:
            event = by_event[receipt["event_id"]]
            observed = _instant(receipt["observed_at"])
            if (
                set(receipt)
                != {"event_id", "signal_id", "event_sha256", "observed_at", "receipt_sha256"}
                or receipt["event_id"] in found
                or receipt["signal_id"] != event["signal_id"]
                or receipt["event_sha256"] != event["event_sha256"]
                or receipt["receipt_sha256"]
                != research._digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                or not _instant(event["recorded_at"]) <= observed <= now
            ):
                raise ValueError("invalid provisional signal receipt")
            found[receipt["event_id"]] = receipt
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid provisional signal receipt") from exc
    return events, found


def _freeze(session, model_id, intent_id, prediction_id, *, _reserved_account=None):
    """在调用方的周期和账本锁内固定模型、预测、案例与特征。"""
    if _source_hash() != _LOADED_SOURCE:
        raise ValueError("profit signal source changed")
    status = (
        models.inspect_provisional_candidate(session, model_id)
        if _reserved_account is None
        else models.inspect_provisional_candidate(
            session, model_id, _reserved_account=_reserved_account
        )
    )
    if status["status"] != "available":
        raise ValueError("provisional model unavailable: " + status["status"])
    now = _instant(session.clock())
    entries, model_receipts = models._records(session.ledger, now)
    matching = [entry for entry in entries if entry["model_id"] == model_id]
    if len(matching) != 1:
        raise ValueError("provisional model identity unavailable")
    model = matching[0]
    model_receipt = model_receipts.get(model["event_id"])
    if model_receipt is None:
        raise ValueError("model persistence observation unavailable")
    proven = forecasts.verify_forecast_prediction(
        session.ledger, session.paper, intent_id=intent_id, prediction_id=prediction_id
    )
    prediction = proven["prediction"]
    cutoff, deadline = _instant(prediction.information_cutoff), _instant(prediction.deadline)
    if (
        prediction.mode != "forward"
        or prediction.late
        or proven["prediction_persistence_status"] != "within_deadline"
        or not cutoff <= _instant(prediction.issued_at) <= now <= deadline
        or prediction.target_nav_date <= now.astimezone(ZoneInfo("Asia/Shanghai")).date()
        or _instant(model_receipt["observed_at"]) >= cutoff
        or _instant(model["identity"]["training_cutoff"]) >= cutoff
    ):
        raise ValueError("model or forecast timing invalid")
    versions, observations = cases._validated_archive(session.ledger, now)
    training = []
    all_events = {row["event_id"]: row for row in session.ledger._read(cases._EVENTS)}
    for ref in model["identity"]["training_case_refs"]:
        event = all_events.get(ref["event_id"])
        current = versions.get((ref["account_id"], ref["buy_order_id"]))
        receipt = observations.get(ref["event_id"])
        if (
            event is None
            or current != event
            or receipt is None
            or event["content_sha256"] != ref["content_sha256"]
            or receipt["observed_at"] != ref["receipt_observed_at"]
            or _instant(receipt["observed_at"]) >= cutoff
            or date.fromisoformat(event["case"]["grouping"]["holding_end"])
            >= prediction.target_nav_date
        ):
            raise ValueError("training case unavailable or overlaps target")
        training.append(event["case"])
    raw_forecasts = inputs._records(session.ledger, "predictions", "prediction_id")
    all_forecasts = [Forecast.model_validate(value) for value in raw_forecasts.values()]
    raw_methods = inputs._records(session.ledger, "methods", "method_id")
    method_map = {key: Method.model_validate(value) for key, value in raw_methods.items()}
    context_adjustment.validate_adjustment(prediction, methods=method_map, baselines=all_forecasts)
    dependencies = [prediction]
    if prediction.context_adjustment:
        dependencies.append(raw_forecasts[prediction.context_adjustment.baseline_prediction_id])
        dependencies[-1] = Forecast.model_validate(dependencies[-1])
    session.ledger.validate_forecast_dependencies(dependencies)
    for dependency in dependencies:
        history = ledger_module._forecast_snapshot_history(
            session.ledger, dependency, _instant(dependency.information_cutoff)
        )
        if (
            history.empty
            or dependency.fund_code not in set(history.fund_code)
            or (history.nav_date >= dependency.target_nav_date).any()
            or (history.observed_at > _instant(dependency.information_cutoff)).any()
        ):
            raise ValueError("forecast snapshot cutoff mismatch")
    bundle = proven["intent"]["input_bundle"]["bundle"]
    features = trade_learning.project_prediction_features(
        prediction.model_dump(mode="json"), bundle["material"]["evidence"]
    )
    values = trade_learning.candidate_feature_values(
        [{"features": features}], model["identity"]["candidate"]
    )
    raw = trusted_model_bytes.read_bytes(
        session.root / "provisional-trade-models", model["model_sha256"]
    )
    loaded = joblib.load(io.BytesIO(raw))
    expected = (
        [("imputer", SimpleImputer), ("scaler", StandardScaler), ("classifier", LogisticRegression)]
        if model["identity"]["candidate"] == "numeric_logistic"
        else [("text", TfidfVectorizer), ("classifier", LogisticRegression)]
    )
    if (
        type(loaded) is not Pipeline
        or len(loaded.steps) != len(expected)
        or any(
            name != wanted or type(obj) is not cls
            for (name, obj), (wanted, cls) in zip(loaded.steps, expected, strict=True)
        )
        or list(loaded.classes_) != [0, 1]
    ):
        raise ValueError("invalid provisional model structure")
    training_rows = model["manifest"]["cases"]
    date_counts = Counter(row["target_nav_date"] for row in training_rows)
    prior = DummyClassifier(strategy="prior")
    prior.fit(
        np.zeros((len(training_rows), 1)),
        [row["label"] for row in training_rows],
        sample_weight=[1 / date_counts[row["target_nav_date"]] for row in training_rows],
    )
    if list(prior.classes_) != [0, 1]:
        raise ValueError("training prior requires both classes")
    prior_probability = float(prior.predict_proba(np.zeros((1, 1)))[0, 1])
    independence = trade_future_inference._source_independence(
        training,
        list(raw_forecasts.values()),
        session.ledger.records("evidence"),
        prediction_id,
    )
    dependence = dict(
        model_event=model,
        model_receipt=model_receipt,
        intent_event=proven["intent"]["event"],
        prediction=prediction.model_dump(mode="json"),
        prediction_observation=proven["persistence_observation"],
        bundle=bundle,
        training_events=training,
        model_input=values,
        training_prior_probability=prior_probability,
        source_independence=independence,
        forecast_timing_authentication=proven["authenticated_timing_score_eligibility"],
        source_sha256=_LOADED_SOURCE,
    )
    return loaded, dependence, now


def _probability(model, captured):
    """按冻结候选重建输入并检验模型二分类输出。"""
    values = captured["model_input"]
    model_input = (
        pd.DataFrame(values)
        if captured["model_event"]["identity"]["candidate"] == "numeric_logistic"
        else values
    )
    probabilities = np.asarray(model.predict_proba(model_input))
    if (
        probabilities.shape != (1, 2)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("invalid model probability")
    return float(probabilities[0, 1])


def _new_receipt(event, observed):
    receipt = dict(
        event_id=event["event_id"],
        signal_id=event["signal_id"],
        event_sha256=event["event_sha256"],
        observed_at=observed.isoformat(),
    )
    receipt["receipt_sha256"] = research._digest(receipt)
    return receipt


def freeze_provisional_profit_signal(session, *, model_id, intent_id, prediction_id):
    """固定一条准时未来研究信号；重复请求复用已有结果。"""
    if any(
        not isinstance(x, str) or not x.strip() or x != x.strip()
        for x in (model_id, intent_id, prediction_id)
    ):
        raise ValueError("model, intent and prediction identities required")
    identity = dict(
        model_id=model_id, intent_id=intent_id, prediction_id=prediction_id, protocol=_SCHEMA
    )
    signal_id = research._digest(identity)
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        events, receipts = _records(session.ledger, now)
        prior = next((event for event in events if event["signal_id"] == signal_id), None)
        if prior:
            receipt = receipts.get(prior["event_id"])
            if events:
                with directories._pinned_root(session.ledger) as check, ExitStack() as stack:
                    _sync(session.ledger, _NAME, check)
                    if receipt:
                        _sync(session.ledger, _RECEIPTS, check)
                    elif now <= _instant(prior["deadline"]):
                        # 中断后以当前真实观察恢复，复算与重验原事件，不回填历史时间。
                        account = stack.enter_context(cases._reserve_account(session))
                        loaded, current, checked = _freeze(
                            session, model_id, intent_id, prediction_id, _reserved_account=account
                        )
                        if (
                            research._digest(current) != prior["dependency_sha256"]
                            or not np.isclose(
                                _probability(loaded, current),
                                prior["result"]["net_profit_probability"],
                                rtol=1e-10,
                                atol=1e-12,
                            )
                            or checked < _instant(prior["recorded_at"])
                        ):
                            raise ValueError("signal recovery dependencies changed")
                        observed = _instant(session.clock())
                        if observed < checked:
                            raise ValueError("signal observation clock moved backwards")
                        receipt = _new_receipt(prior, observed)
                        session.ledger._append(_RECEIPTS, receipt)
                        _sync(session.ledger, _RECEIPTS, check)
            return {
                **prior,
                "durability_receipt": receipt,
                "timing_status": "unknown"
                if receipt is None
                else "within_deadline"
                if _instant(receipt["observed_at"]) <= _instant(prior["deadline"])
                else "after_deadline",
                "created": False,
            }
        model, captured, started = _freeze(session, model_id, intent_id, prediction_id)
    probability = _probability(model, captured)
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check,
        ExitStack() as stack,
    ):
        now = _instant(session.clock())
        events, _ = _records(session.ledger, now)
        if any(event["signal_id"] == signal_id for event in events):
            return freeze_provisional_profit_signal(
                session, model_id=model_id, intent_id=intent_id, prediction_id=prediction_id
            )
        account = stack.enter_context(cases._reserve_account(session))
        _, current, checked = _freeze(
            session, model_id, intent_id, prediction_id, _reserved_account=account
        )
        if current != captured or checked < started:
            raise ValueError("model or forecast changed during inference")
        recorded = _instant(session.clock())
        deadline = _instant(captured["prediction"]["deadline"])
        if recorded < checked or recorded > deadline:
            raise ValueError("signal deadline passed")
        result = dict(
            net_profit_probability=probability,
            training_prior_probability=captured["training_prior_probability"],
            probability_target=_TARGET,
            nav_p_up=captured["prediction"]["p_up"],
            fund_code=captured["prediction"]["fund_code"],
            model_event_id=captured["model_event"]["event_id"],
            model_sha256=captured["model_event"]["model_sha256"],
            model_receipt_sha256=captured["model_receipt"]["receipt_sha256"],
            prediction_observation_sha256=captured["prediction_observation"]["proof_sha256"],
            input_bundle_id=captured["intent_event"]["bundle_id"],
            evidence_ids=captured["prediction"]["evidence_ids"],
            forecast_timing_authentication=captured["forecast_timing_authentication"],
            source_independence=captured["source_independence"],
            label_quality=_QUALITY,
            formal_model_authorization=False,
            source_authentication="unknown",
            independent_time_authentication="unknown",
            model_input_sha256=research._digest(captured["model_input"]),
            information_cutoff=captured["prediction"]["information_cutoff"],
            target_nav_date=captured["prediction"]["target_nav_date"],
        )
        event = dict(
            schema=_SCHEMA,
            signal_id=signal_id,
            event_id=uuid.uuid4().hex,
            identity=identity,
            dependency_sha256=research._digest(captured),
            started_at=started.isoformat(),
            recorded_at=recorded.isoformat(),
            deadline=deadline.isoformat(),
            result=result,
        )
        event["event_sha256"] = research._digest(event)
        check()
        session.ledger._append(_NAME, event)
        _sync(session.ledger, _NAME, check)
        synced = _instant(session.clock())
        if synced < recorded:
            raise ValueError("signal observation clock moved backwards")
        if synced <= deadline:
            _, after, observed_check = _freeze(
                session, model_id, intent_id, prediction_id, _reserved_account=account
            )
            if after != captured or observed_check < synced:
                raise ValueError("signal dependencies changed after persistence")
        else:
            observed_check = synced
        observed = _instant(session.clock())
        if observed < observed_check:
            raise ValueError("signal observation clock moved backwards")
        receipt = _new_receipt(event, observed)
        session.ledger._append(_RECEIPTS, receipt)
        _sync(session.ledger, _RECEIPTS, check)
        return {
            **event,
            "durability_receipt": receipt,
            "timing_status": "within_deadline" if observed <= deadline else "after_deadline",
            "created": True,
        }
