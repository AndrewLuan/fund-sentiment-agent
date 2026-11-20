# 功能概述：事前冻结到账影子模型的未来评价计划，并按实际建议截止登记概率信号。
# 主要职责：register_plan/read_plan 固定模型、方向、基金、窗口和已有期限费用协议；
# record_signal/read_signal 固定实际建议、同一证据上的模型概率和训练期频率对照。
# 代码库关系：复用已登记 paid_shadow_model、逐建议 horizon binding、Forecast 和现有基线计算。
# 输入输出与副作用：只读受控模型字节后在本机 Ledger 写入影子研究事件；不提交模拟或真实订单。
# 延迟、数据缺失或未完成回执保持等待/未知；独立时钟和跨进程持久认证保持未知。

import hashlib
import io
import math
from collections import OrderedDict
from datetime import time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sklearn.pipeline import Pipeline

from . import local_event_proofs as proofs
from . import paid_shadow_model as models
from . import paired_portfolio_protocol as directories
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_protocol as horizons
from . import shadow_counterfactual_evaluation_plan as baseline
from . import trade_learning, trusted_model_bytes
from .models import Forecast
from .paper import _instant

_PLAN = (
    "paid_shadow_future_plans",
    "paid_shadow_future_plan_observations",
    "paid_shadow_future_plan_finals",
)
_SIGNAL = (
    "paid_shadow_future_signals",
    "paid_shadow_future_signal_observations",
    "paid_shadow_future_signal_finals",
)
_UNCERTAIN = set()
_VERIFIED_MODELS = OrderedDict()
_LOADED_JOBLIB = joblib.load
_ZONE = ZoneInfo("Asia/Shanghai")
_TARGETS = {"buy": "paid_buy_net_profit", "sell": "paid_sell_minus_holding_control_net_profit"}


class FuturePlan(BaseModel):
    """事前固定同一模型及协议下的实际建议机会窗口。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    horizon_protocol_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    action: Literal["buy", "sell"]
    target: Literal["paid_buy_net_profit", "paid_sell_minus_holding_control_net_profit"]
    fund_codes: list[str] = Field(min_length=1)
    forecast_start_time: time
    forecast_window_minutes: int = Field(default=15, ge=1, le=1440, strict=True)
    start_at: AwareDatetime
    end_at: AwareDatetime

    @model_validator(mode="after")
    def valid_scope(self):
        if (
            self.target != _TARGETS[self.action]
            or self.forecast_start_time.tzinfo is not None
            or _instant(self.start_at) >= _instant(self.end_at)
            or len(set(self.fund_codes)) != len(self.fund_codes)
            or self.fund_codes != sorted(self.fund_codes)
            or any(
                len(code) != 6 or not code.isascii() or not code.isdigit()
                for code in self.fund_codes
            )
        ):
            raise ValueError("invalid future evaluation scope")
        return self


def _source():
    paths = {
        "future": Path(__file__),
        "model": Path(models.__file__),
        "bindings": Path(bindings.__file__),
        "horizon": Path(horizons.__file__),
        "baseline": Path(baseline.__file__),
        "features": Path(trade_learning.__file__),
        "model_bytes": Path(trusted_model_bytes.__file__),
    }
    return {
        "files": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "environment": models._source()["environment"],
        "loaded_runtime_equivalence": "unknown",
    }


def _result(status, **extra):
    return {
        "status": status,
        **extra,
        "scope": "paid_shadow_future_evaluation",
        "formal_model_authorization": False,
        "main_strategy_promotion": "not_established",
        "independent_time_authentication": "unknown",
        "cross_process_completion_authentication": "unknown",
        "completion_durability_authentication": "unknown",
        "historical_inference_authentication": "unknown",
    }


def _read(session, names, record_id):
    events, observations, finals = proofs._records(
        session.ledger, _instant(session.clock()), *names
    )
    found = [row for row in events.values() if row["record_id"] == record_id]
    if not found:
        return _result("waiting", reason="record_unavailable")
    if len(found) != 1:
        raise ValueError("record_identity_ambiguous")
    event = found[0]
    key = (
        str(session.ledger.root.resolve()),
        names[0],
        event["identity"]["policy_id"],
        event["identity"]["fund_code"],
        event["identity"]["target_date"],
    )
    if key in _UNCERTAIN:
        return _result("unknown", reason="write_completion_uncertain", event=event)
    event_id = event["event_id"]
    sync = [
        row
        for row in session.ledger._read(names[2] + "_sync_observations")
        if row["event_id"] == event_id
    ]
    if event_id not in observations or event_id not in finals or len(sync) != 1:
        return _result("unknown", reason="record_completion_unavailable", event=event)
    return _result(
        "locally_recorded",
        record_id=record_id,
        event=event,
        observation=observations[event_id],
        final=finals[event_id],
        sync_observation=sync[0],
    )


def read_plan(session, plan_id):
    """只读检查计划身份及其模型、期限协议关联。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            result = _read(session, _PLAN, plan_id)
            if result["status"] != "locally_recorded":
                return result
            identity = result["event"]["identity"]
            spec = FuturePlan.model_validate(identity["plan"])
            if (
                identity["plan_sha256"] != directories._digest(identity["plan"])
                or identity["target_date"] != _instant(spec.start_at).isoformat()
                or identity["fund_code"] != spec.action
            ):
                raise ValueError("future_plan_identity_invalid")
            model = models.read_model(session, spec.model_id)
            horizon = horizons.read_historical_protocol(session, spec.horizon_protocol_id)
            if (
                model.get("status") != "locally_recorded"
                or horizon.get("status") != "ready"
                or model["event"]["event_sha256"] != identity["model_event_sha256"]
                or horizon["event"]["event_sha256"] != identity["horizon_event_sha256"]
            ):
                raise ValueError("future_plan_dependencies_unavailable")
            if (
                not _instant(model["sync_observation"]["observed_at"])
                < _instant(result["event"]["recorded_at"])
                < _instant(spec.start_at)
            ):
                raise ValueError("future_plan_time_invalid")
            if identity["horizon_policy"] != horizon["event"]["identity"]["policy"] or identity[
                "horizon_policy_sha256"
            ] != directories._digest(identity["horizon_policy"]):
                raise ValueError("future_horizon_policy_changed")
            check()
            return result
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result(
            "unknown", reason="plan_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def register_plan(session, request):
    """在窗口开始前登记未来模型、方向、基金和期限费用协议。"""
    spec = FuturePlan.model_validate(request)
    serialized = spec.model_dump(mode="json")
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_PLAN)
            for event in events.values():
                old = FuturePlan.model_validate(event["identity"]["plan"])
                if old == spec:
                    return read_plan(session, event["record_id"])
                if (
                    old.action == spec.action
                    and set(old.fund_codes) & set(spec.fund_codes)
                    and _instant(old.start_at) < _instant(spec.end_at)
                    and _instant(spec.start_at) < _instant(old.end_at)
                ):
                    return _result("waiting", reason="overlapping_future_plan")
            if now >= _instant(spec.start_at):
                return _result("waiting", reason="future_window_started")
            model = models.read_model(session, spec.model_id)
            horizon = horizons.read_protocol(session, spec.horizon_protocol_id)
            if model.get("status") != "locally_recorded" or horizon.get("status") != "ready":
                return _result("unknown", reason="model_or_horizon_unavailable")
            model_identity = model["event"]["identity"]
            policy = horizons._policy(horizon["event"]["identity"]["policy"])
            if (
                model_identity["target"] != spec.target
                or model_identity["fund_code"] != spec.action
                or not set(spec.fund_codes).issubset(policy.funds)
                or not set(spec.fund_codes).issubset(session.funds)
                or _instant(policy.start_at) > _instant(spec.start_at)
                or _instant(spec.end_at).astimezone(_ZONE).date() > policy.end_date
            ):
                raise ValueError("model_horizon_or_fund_scope_mismatch")
            if _instant(model["sync_observation"]["observed_at"]) >= now:
                return _result("waiting", reason="model_observation_not_before_plan")
            source = _source()
            identity = {
                "policy_id": spec.model_id,
                "fund_code": spec.action,
                "target_date": _instant(spec.start_at).isoformat(),
                "decision": {
                    "observed_at": now.isoformat(),
                    "deadline": _instant(spec.start_at).isoformat(),
                },
                "plan": serialized,
                "plan_sha256": directories._digest(serialized),
                "model_event_sha256": model["event"]["event_sha256"],
                "horizon_event_sha256": horizon["event"]["event_sha256"],
                "horizon_policy": horizon["event"]["identity"]["policy"],
                "horizon_policy_sha256": directories._digest(
                    horizon["event"]["identity"]["policy"]
                ),
                "source": source,
            }

            def validate():
                check()
                if (
                    _source() != source
                    or models.read_model(session, spec.model_id).get("event") != model["event"]
                    or horizons.read_protocol(session, spec.horizon_protocol_id).get("event")
                    != horizon["event"]
                ):
                    raise ValueError("future_plan_dependency_changed")

            key = (
                str(session.ledger.root.resolve()),
                _PLAN[0],
                identity["policy_id"],
                identity["fund_code"],
                identity["target_date"],
            )
            _UNCERTAIN.add(key)
            saved = proofs._save(
                session, *_PLAN, identity, _instant(spec.start_at), check, validate
            )
            if saved["status"] != "observed":
                return _result(
                    "unknown", reason="future_plan_write_incomplete", event=saved.get("event")
                )
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded",
                plan_id=saved["event"]["record_id"],
                event=saved["event"],
                sync_observation=saved["final_sync_observation"],
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result(
            "unknown", reason="plan_registration_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def _load_verified_model(session, model_id, prediction_cutoff):
    """重验依赖并在本进程首次使用时重拟合；每次加载全新模型实例。"""
    if prediction_cutoff > _instant(session.clock()):
        raise ValueError("prediction_cutoff_in_future")
    model = models.read_model(session, model_id)
    if model.get("status") != "locally_recorded":
        raise ValueError("model_unavailable")
    identity = model["event"]["identity"]
    if (
        _instant(model["sync_observation"]["observed_at"]) >= prediction_cutoff
        or models._source() != identity["source"]
    ):
        raise ValueError("model_source_or_cutoff_invalid")
    chosen, _, evaluated = models._dependencies(session, identity["selection_id"])
    samples = evaluated["event"]["identity"]["evaluation"]["samples"]
    models._fit_integrity(identity["candidate"])
    data = trusted_model_bytes.read_bytes(
        session.root / "paid-shadow-models", identity["model_sha256"]
    )
    if joblib.load is not _LOADED_JOBLIB:
        raise ValueError("model_loader_binding_changed")
    key = directories._digest(
        {
            "model_event_sha256": model["event"]["event_sha256"],
            "selection_event_sha256": chosen["event"]["event_sha256"],
            "evaluation_event_sha256": evaluated["event"]["event_sha256"],
            "model_sha256": hashlib.sha256(data).hexdigest(),
            "source": identity["source"],
        }
    )
    if key not in _VERIFIED_MODELS:
        features, regenerated = models._fit(identity["candidate"], samples)
        models._fit_integrity(identity["candidate"])
        if (
            features != identity["features"]
            or regenerated != data
            or models._source() != identity["source"]
        ):
            raise ValueError("model_refit_or_bytes_mismatch")
        _VERIFIED_MODELS[key] = None
        if len(_VERIFIED_MODELS) > 32:
            _VERIFIED_MODELS.popitem(last=False)
    else:
        _VERIFIED_MODELS.move_to_end(key)
    loaded = joblib.load(io.BytesIO(data))
    if type(loaded) is not Pipeline or [int(value) for value in loaded.classes_] != [0, 1]:
        raise ValueError("model_pipeline_invalid")
    return model, loaded, samples, chosen


def _prediction(session, item):
    rows = [
        row
        for row in session.ledger.records("predictions")
        if row.get("prediction_id") == item["prediction_id"]
    ]
    if len(rows) != 1:
        raise ValueError("prediction_unavailable_or_ambiguous")
    prediction = Forecast.model_validate(rows[0])
    if (
        prediction.fund_code != item["fund_code"]
        or prediction.target_nav_date.isoformat() != item["target_date"]
        or _instant(prediction.information_cutoff) != _instant(item["information_cutoff"])
        or _instant(prediction.deadline) != _instant(item["deadline"])
        or prediction.mode != "forward"
        or prediction.late
    ):
        raise ValueError("prediction_binding_mismatch")
    session.ledger.validate_forecast_dependencies([prediction])
    evidence = [
        row
        for row in session.ledger.records("evidence")
        if row.get("evidence_id") in prediction.evidence_ids
    ]
    features = trade_learning.project_prediction_features(
        prediction.model_dump(mode="json"), evidence
    )
    return prediction, features


def read_signal(session, signal_id):
    """读取已冻结影子信号并检查计划与实际建议绑定。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            result = _read(session, _SIGNAL, signal_id)
            if result["status"] != "locally_recorded":
                return result
            identity = result["event"]["identity"]
            plan = read_plan(session, identity["plan_id"])
            binding = bindings.read_binding(session, identity["binding_id"])
            if (
                plan.get("status") != "locally_recorded"
                or binding.get("status") != "ready"
                or plan["event"]["event_sha256"] != identity["plan_event_sha256"]
                or binding["event"]["event_sha256"] != identity["binding_event_sha256"]
            ):
                raise ValueError("signal_dependencies_unavailable")
            spec = FuturePlan.model_validate(plan["event"]["identity"]["plan"])
            item = binding["event"]["identity"]["binding"]
            if (
                item["protocol_id"] != spec.horizon_protocol_id
                or item["action"] != spec.action
                or item["fund_code"] not in spec.fund_codes
                or identity["fund_code"] != item["fund_code"]
                or identity["target_date"] != item["target_date"]
                or identity["binding_id"] != binding["binding_id"]
                or identity["source"] != plan["event"]["identity"]["source"]
                or not _instant(spec.start_at)
                <= _instant(item["information_cutoff"])
                < _instant(spec.end_at)
                or not _instant(item["information_cutoff"])
                <= _instant(identity["decision"]["observed_at"])
                < _instant(item["deadline"])
                or identity["signal_sha256"] != directories._digest(identity["signal"])
            ):
                raise ValueError("signal_binding_or_time_invalid")
            signal = identity["signal"]
            prediction, features = _prediction(session, item)
            model = models.read_model(session, spec.model_id)
            if model.get("status") != "locally_recorded":
                raise ValueError("signal_model_unavailable")
            _, _, evaluated = models._dependencies(
                session, model["event"]["identity"]["selection_id"]
            )
            base = baseline._baseline(
                evaluated["event"]["identity"]["evaluation"]["samples"],
                _instant(model["event"]["identity"]["target_date"]),
            )
            if (
                signal["target"] != spec.target
                or signal["model_id"] != spec.model_id
                or signal["prediction_id"] != prediction.prediction_id
                or signal["information_cutoff"]
                != _instant(prediction.information_cutoff).isoformat()
                or signal["evidence_ids"] != list(prediction.evidence_ids)
                or signal["features"] != features
                or signal["baseline"] != base
                or signal["baseline_probability"] != base["probability"]
            ):
                raise ValueError("signal_prediction_or_baseline_changed")
            for key in ("model_probability", "baseline_probability"):
                value = identity["signal"][key]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ValueError("signal_probability_invalid")
            check()
            return result
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result(
            "unknown", reason="signal_read_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )


def record_signal(session, *, plan_id, binding_id):
    """在实际建议截止前生成同例模型与频率基线概率。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_SIGNAL)
            matches = [
                row
                for row in events.values()
                if row["identity"].get("plan_id") == plan_id
                and row["identity"].get("binding_id") == binding_id
            ]
            if matches:
                return (
                    read_signal(session, matches[0]["record_id"])
                    if len(matches) == 1
                    else _result("unknown", reason="signal_identity_ambiguous")
                )
            plan = read_plan(session, plan_id)
            binding = bindings.read_binding(session, binding_id)
            if plan.get("status") != "locally_recorded" or binding.get("status") != "ready":
                return _result("unknown", reason="plan_or_binding_unavailable")
            spec = FuturePlan.model_validate(plan["event"]["identity"]["plan"])
            item = binding["event"]["identity"]["binding"]
            if (
                item["protocol_id"] != spec.horizon_protocol_id
                or item["action"] != spec.action
                or item["fund_code"] not in spec.fund_codes
                or not _instant(spec.start_at)
                <= _instant(item["information_cutoff"])
                < _instant(spec.end_at)
            ):
                return _result("unknown", reason="binding_outside_frozen_scope")
            deadline = _instant(item["deadline"])
            if now >= deadline:
                return _result("expired", reason="advice_deadline_passed")
            if now < _instant(item["information_cutoff"]) or _instant(
                plan["sync_observation"]["observed_at"]
            ) >= _instant(item["information_cutoff"]):
                return _result("unknown", reason="plan_or_prediction_time_invalid")
            source = _source()
            if source != plan["event"]["identity"]["source"]:
                return _result("unknown", reason="future_source_changed")
            prediction, features = _prediction(session, item)
            model, fitted, samples, _ = _load_verified_model(
                session, spec.model_id, _instant(item["information_cutoff"])
            )
            name = model["event"]["identity"]["candidate"]
            values = trade_learning.candidate_feature_values([{"features": features}], name)
            if name == "numeric_logistic":
                values = pd.DataFrame(values)
            probability = float(fitted.predict_proba(values)[0, list(fitted.classes_).index(1)])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("model_probability_invalid")
            base = baseline._baseline(samples, _instant(model["event"]["identity"]["target_date"]))
            observed = _instant(session.clock())
            if observed >= deadline:
                return _result("expired", reason="advice_deadline_passed_during_inference")
            signal = {
                "target": spec.target,
                "model_id": spec.model_id,
                "prediction_id": prediction.prediction_id,
                "information_cutoff": _instant(prediction.information_cutoff).isoformat(),
                "evidence_ids": list(prediction.evidence_ids),
                "features": features,
                "model_probability": probability,
                "baseline_probability": base["probability"],
                "baseline": base,
            }
            identity = {
                "policy_id": f"{plan_id}:{binding_id}",
                "fund_code": item["fund_code"],
                "target_date": item["target_date"],
                "decision": {"observed_at": observed.isoformat(), "deadline": deadline.isoformat()},
                "plan_id": plan_id,
                "plan_event_sha256": plan["event"]["event_sha256"],
                "binding_id": binding_id,
                "binding_event_sha256": binding["event"]["event_sha256"],
                "signal": signal,
                "signal_sha256": directories._digest(signal),
                "source": source,
            }

            def validate():
                check()
                if (
                    _source() != source
                    or read_plan(session, plan_id).get("event") != plan["event"]
                    or bindings.read_binding(session, binding_id).get("event") != binding["event"]
                    or models.read_model(session, spec.model_id).get("event") != model["event"]
                    or _prediction(session, item) != (prediction, features)
                ):
                    raise ValueError("signal_dependency_changed")

            key = (
                str(session.ledger.root.resolve()),
                _SIGNAL[0],
                identity["policy_id"],
                identity["fund_code"],
                identity["target_date"],
            )
            _UNCERTAIN.add(key)
            saved = proofs._save(session, *_SIGNAL, identity, deadline, check, validate)
            if saved["status"] != "observed":
                return _result(
                    "unknown", reason="signal_write_incomplete", event=saved.get("event")
                )
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded",
                signal_id=saved["event"]["record_id"],
                event=saved["event"],
                sync_observation=saved["final_sync_observation"],
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result(
            "unknown", reason="signal_unavailable", detail=f"{type(exc).__name__}: {exc}"
        )
