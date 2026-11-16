"""从可信账本重建前向预测的开发特征；不加载模型或操作订单。"""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from zoneinfo import ZoneInfo

import pandas as pd

from . import trade_model_publish, trade_research
from .context_adjustment import validate_adjustment
from .ledger import validate_history
from .models import Forecast, Method
from .paper import _instant
from .trade_learning import candidate_feature_values, project_prediction_features


def project_live_forecast(live_session, prediction_id):
    """在周期与账本锁内核验最新模型登记时间及预测依赖。"""
    if not isinstance(prediction_id, str) or not prediction_id:
        raise ValueError("prediction identity required")
    with live_session.lock:
        with live_session.ledger.lock:
            ledger = live_session.ledger
            now = _instant(live_session.clock())
            registry = ledger._read(trade_model_publish._NAME)
            if not registry:
                raise ValueError("model registration unavailable")
            model_ids, event_ids = set(), set()
            for item in registry:
                trade_model_publish._validate_registry_item(item, now)
                if item["model_id"] in model_ids or item["event_id"] in event_ids:
                    raise ValueError("duplicate model registration")
                model_ids.add(item["model_id"])
                event_ids.add(item["event_id"])
            model = registry[-1]
            predictions = ledger.records("predictions")
            counts = Counter(p["prediction_id"] for p in predictions)
            if counts[prediction_id] != 1:
                raise ValueError("prediction unavailable or ambiguous")
            forecast = Forecast.model_validate(
                next(p for p in predictions if p["prediction_id"] == prediction_id)
            )
            cutoff = _instant(forecast.information_cutoff)
            if (
                forecast.mode != "forward"
                or forecast.late
                or cutoff <= _instant(model["manifest"]["cutoff"])
                or cutoff <= _instant(model["recorded_at"])
                or now > _instant(forecast.deadline)
                or not cutoff
                <= _instant(forecast.issued_at)
                <= min(_instant(forecast.deadline), now)
                or forecast.target_nav_date <= now.astimezone(ZoneInfo("Asia/Shanghai")).date()
            ):
                raise ValueError("forecast time or mode invalid")
            methods_raw = ledger.records("methods")
            evidence_raw = ledger.records("evidence")
            snapshots_raw = ledger.records("sentiment_snapshots")
            annotations_raw = ledger.records("annotations")
            mc = Counter(x["method_id"] for x in methods_raw)
            ec = Counter(x["evidence_id"] for x in evidence_raw)
            sc = Counter(x["snapshot_id"] for x in snapshots_raw)
            ac = Counter(x["annotation_id"] for x in annotations_raw)
            methods = {m["method_id"]: Method.model_validate(m) for m in methods_raw}
            forecasts = [Forecast.model_validate(p) for p in predictions]
            validate_adjustment(forecast, methods=methods, baselines=forecasts)
            dependencies = [forecast]
            if forecast.context_adjustment is not None:
                base_id = forecast.context_adjustment.baseline_prediction_id
                if counts[base_id] != 1:
                    raise ValueError("baseline unavailable or ambiguous")
                dependencies.append(next(p for p in forecasts if p.prediction_id == base_id))
            evidence = {e["evidence_id"]: e for e in evidence_raw}
            ids = set()
            for prediction in dependencies:
                deadline = _instant(prediction.information_cutoff)
                if (
                    prediction.mode != "forward"
                    or prediction.late
                    or prediction.fund_code != forecast.fund_code
                    or prediction.target_nav_date != forecast.target_nav_date
                    or deadline > cutoff
                    or _instant(prediction.issued_at) < deadline
                    or (prediction is not forecast and _instant(prediction.issued_at) > cutoff)
                    or mc[prediction.method_id] != 1
                    or len(prediction.evidence_ids) != len(set(prediction.evidence_ids))
                    or len(prediction.sentiment_snapshot_ids)
                    != len(set(prediction.sentiment_snapshot_ids))
                ):
                    raise ValueError("prediction dependency invalid")
                raw = (
                    ledger.root / "snapshots" / f"{prediction.data_snapshot_sha256}.csv"
                ).read_bytes()
                if sha256(raw).hexdigest() != prediction.data_snapshot_sha256:
                    raise ValueError("forecast snapshot hash mismatch")
                history = validate_history(
                    pd.read_csv(BytesIO(raw), dtype={"fund_code": str}), deadline
                )
                if (
                    history.empty
                    or prediction.fund_code not in set(history.fund_code)
                    or (history.nav_date >= prediction.target_nav_date).any()
                    or (history.observed_at > deadline).any()
                ):
                    raise ValueError("forecast snapshot cutoff mismatch")
                for key in prediction.evidence_ids:
                    if ec[key] != 1:
                        raise ValueError("evidence unavailable or ambiguous")
                    source = evidence[key]
                    if (
                        source.get("related_funds")
                        and prediction.fund_code not in source["related_funds"]
                    ):
                        raise ValueError("evidence fund mismatch")
                    if any(
                        _instant(source[k]) > deadline for k in ("observed_at", "recorded_at")
                    ) or (
                        source.get("published_at") and _instant(source["published_at"]) > deadline
                    ):
                        raise ValueError("evidence after cutoff")
                    ids.add(key)
                for key in prediction.sentiment_snapshot_ids:
                    if sc[key] != 1:
                        raise ValueError("sentiment snapshot unavailable or ambiguous")
                    snapshot = ledger.sentiment_snapshot(key)
                    manifest = snapshot["result"]["manifest"]
                    refs = manifest["annotation_ids"]
                    if len(refs) != len(set(refs)) or any(ac[x] != 1 for x in refs):
                        raise ValueError("annotation unavailable or ambiguous")
                    if _instant(snapshot["recorded_at"]) > deadline:
                        raise ValueError("sentiment snapshot after cutoff")
                    for method_key in ("annotation_method_id", "feature_method_id"):
                        if mc[manifest[method_key]] != 1:
                            raise ValueError("sentiment method unavailable or ambiguous")
            ledger.validate_forecast_dependencies(dependencies)
            sources = [evidence[key] for key in sorted(ids)]
            features = project_prediction_features(forecast.model_dump(mode="json"), sources)
            candidate = model["identity"]["candidate"]
            values = candidate_feature_values([{"features": features}], candidate)
            result = dict(
                evaluation_mode="development_only",
                prediction_id=prediction_id,
                fund_code=forecast.fund_code,
                target_nav_date=forecast.target_nav_date.isoformat(),
                information_cutoff=cutoff.isoformat(),
                generated_at=now.isoformat(),
                model_id=model["model_id"],
                model_event_id=model["event_id"],
                candidate=candidate,
                features=features,
                model_input=values,
                model_input_sha256=trade_research._digest(values),
            )
            return result
