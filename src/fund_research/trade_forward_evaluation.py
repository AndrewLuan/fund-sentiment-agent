"""对已认证前向信号和策略买入案例生成日期等权开发观察。

调用者须先在一致视图认证信号、模型登记、策略账户案例及关联；本纯函数校验
字段一致性，不读取账本、不认证来源、不更新订单或触发交易胜率提醒。
"""

import math
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .experiment import _metrics
from .paper import _instant
from .trade_research import _digest

_TARGET = "positive_final_net_profit_among_completed_nonzero_cases"


def _canonical_day(value):
    if not isinstance(value, str):
        raise ValueError("invalid target date")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("noncanonical target date")
    return parsed


def _baseline(model, signal):
    """仅使用调用方已认证模型登记中冻结的训练日期和正负标签。"""
    try:
        if (
            model["model_id"] != signal["result"]["model_id"]
            or model["event_id"] != signal["result"]["model_event_id"]
        ):
            raise ValueError("model mismatch")
        if _instant(model["recorded_at"]) > _instant(signal["recorded_at"]):
            raise ValueError("model registered after signal")
        if _instant(model["manifest"]["cutoff"]) > _instant(model["recorded_at"]):
            raise ValueError("training cutoff after model registration")
        cases = model["manifest"]["cases"]
        if not isinstance(cases, list) or not cases:
            raise ValueError("training cases unavailable")
        dates = defaultdict(list)
        identities = set()
        for row in cases:
            identity = (row["account_id"], row["buy_order_id"])
            if identity in identities or any(not isinstance(x, str) or not x for x in identity):
                raise ValueError("invalid training identity")
            identities.add(identity)
            label = row["label"]
            day = _canonical_day(row["target_nav_date"])
            available = _instant(row["label_available_at"])
            if (
                type(label) is not int
                or label not in (0, 1)
                or available > _instant(model["manifest"]["cutoff"])
                or available.astimezone(ZoneInfo("Asia/Shanghai")).date() < day
            ):
                raise ValueError("invalid training case")
            dates[day].append(label)
        return sum(sum(group) / len(group) for group in dates.values()) / len(dates)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def evaluate(signals, cases, associations, *, models=()):
    """统计已认证输入；associations 显式关联 signal_id 与策略账户买单。"""

    def unique(rows, key):
        result = {}
        for row in rows:
            ident = key(row)
            if ident in result:
                raise ValueError("duplicate input identity")
            result[ident] = row
        return result

    signal_map = unique(signals, lambda x: x["signal_id"])
    case_map = unique(cases, lambda x: (x["account_id"], x["buy_order_id"]))
    model_map = unique(models, lambda x: x["model_id"])
    used = set()
    counts = Counter()
    eligible = []
    for link in associations:
        key = (link["account_id"], link["buy_order_id"])
        if key in used:
            raise ValueError("duplicate associated buy order")
        used.add(key)
        signal = signal_map.get(link["signal_id"])
        case = case_map.get(key)
        if key[0] not in ("frequency", "sentiment") or not signal or not case:
            counts["unknown"] += 1
            continue
        try:
            result = signal["result"]
            if (
                signal["status"] != "committed"
                or signal["identity"]["mode"] != "local_forward"
                or result["status"] != "provisional"
                or result["probability_target"] != _TARGET
                or signal["identity"]["prediction_id"] != result["prediction_id"]
            ):
                raise ValueError("invalid signal")
            if (
                signal["identity"].get("protocol") != "development_signal_v3"
                or signal.get("timing_verification") != "verified"
                or signal.get("baseline_verification") != "verified"
            ):
                raise ValueError("signal timing or baseline unverified")
            if result["source_independence"] == "overlap":
                counts["overlap"] += 1
                continue
            if result["source_independence"] != "candidate_independent":
                counts["unknown"] += 1
                continue
            if case["status"] != "completed":
                counts[
                    "pending"
                    if case["status"] in ("pending", "pending_payment", "holding")
                    else "unknown"
                ] += 1
                continue
            if case["label"] == "zero":
                counts["zero"] += 1
                continue
            prediction = case["prediction"]
            if (
                prediction["prediction_id"] != result["prediction_id"]
                or prediction["target_nav_date"] != result["target_nav_date"]
                or case["grouping"]["target_nav_date"] != result["target_nav_date"]
            ):
                raise ValueError("case prediction mismatch")
            if _instant(signal["recorded_at"]) > _instant(prediction["deadline"]) or _instant(
                case["label_available_at"]
            ) <= _instant(signal["recorded_at"]):
                raise ValueError("invalid signal or label time")
            target = _canonical_day(result["target_nav_date"])
            if (
                _instant(case["label_available_at"]).astimezone(ZoneInfo("Asia/Shanghai")).date()
                < target
            ):
                raise ValueError("label before target date")
            value = Decimal(str(case["final_profit_exact"]))
            if not value.is_finite() or case["label"] != (
                "positive" if value > 0 else "negative" if value < 0 else "zero"
            ):
                raise ValueError("label mismatch")
            p = result["net_profit_probability"]
            if (
                isinstance(p, bool)
                or not isinstance(p, (int, float))
                or not math.isfinite(p)
                or not 0 <= p <= 1
            ):
                raise ValueError("invalid probability")
            model = model_map.get(result["model_id"])
            base = None
            if (
                model
                and signal["identity"].get("protocol") == "development_signal_v3"
                and signal.get("baseline_verification") == "verified"
            ):
                paired = signal.get("baseline") or {}
                identity = paired.get("identity") or {}
                calculated = _baseline(model, signal)
                if (
                    paired.get("baseline_id") == _digest(identity)
                    and identity.get("model_id") == model["model_id"]
                    and identity.get("model_event_id") == model["event_id"]
                    and identity.get("training_manifest_sha256") == model.get("manifest_sha256")
                    and calculated is not None
                    and identity.get("probability") == calculated
                ):
                    base = calculated
            eligible.append(
                dict(
                    account_id=key[0],
                    buy_order_id=key[1],
                    signal_id=link["signal_id"],
                    target_nav_date=result["target_nav_date"],
                    label=int(value > 0),
                    probability=float(p),
                    baseline_probability=base,
                )
            )
        except (KeyError, ValueError, TypeError, InvalidOperation, AttributeError):
            counts["unknown"] += 1
    metrics = None
    baseline_metrics = None
    if eligible:
        y = pd.Series([r["label"] for r in eligible])
        dates = pd.Series([r["target_nav_date"] for r in eligible])
        metrics = _metrics(y, np.asarray([r["probability"] for r in eligible]), dates)
        if all(r["baseline_probability"] is not None for r in eligible):
            baseline_metrics = _metrics(
                y, np.asarray([r["baseline_probability"] for r in eligible]), dates
            )
    return dict(
        evaluation_mode="development_observation",
        unit="buy_order",
        date_weighting="equal_target_dates",
        within_date_dependence="related",
        eligible=eligible,
        exclusions={key: counts[key] for key in ("pending", "overlap", "unknown", "zero")},
        metrics=metrics,
        baseline=dict(
            status="available" if baseline_metrics else "unavailable",
            training_weighting="equal_target_dates",
            metrics=baseline_metrics,
        ),
    )
