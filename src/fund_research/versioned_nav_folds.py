# 功能概述：为净值方向研究按声明时间构造版本化样本与开发折。
# 主要职责：固定版本链，按预测截止选择特征，按折截止与评价时点分别选择标签。
# 代码库关系：复用 experiment 的价格特征与日期分组切分；输出仅供离线审计。
# 标签使用 Decimal 比较输入值；输入浮点数时原始精度未知。
# 价格特征转换为浮点数，可能丢失微小差异；输入身份使用类型敏感的无损编码。
# 来源和时间由调用方声明，历史持久化与来源真实性保持未知，不训练或保存模型。

import hashlib
import json
import math
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .experiment import PRICE_FEATURES, _aware_timestamp, _date_column, _price_features


def _frame_identity(frame):
    """按类型和无损数值编码行、列与索引；缺失与非有限数值分开。"""

    def encode(value, *, nullable=False):
        if value is None or value is pd.NA or value is pd.NaT:
            return ["missing"]
        if isinstance(value, (float, np.floating)):
            if isinstance(value, np.floating) and value.dtype.itemsize > 8:
                raise ValueError("unsupported extended precision float")
            if not math.isfinite(value):
                if nullable and math.isnan(value):
                    return ["missing"]
                raise ValueError("nonfinite input value")
            return ["float", float(value).hex()]
        if isinstance(value, Decimal):
            if not value.is_finite():
                raise ValueError("nonfinite input value")
            return ["decimal", str(value)]
        if isinstance(value, (bool, np.bool_)):
            return ["bool", bool(value)]
        if isinstance(value, (int, np.integer)):
            return ["int", str(value)]
        if isinstance(value, str):
            return ["str", value]
        if isinstance(value, (date, datetime, pd.Timestamp)):
            return ["datetime" if isinstance(value, datetime) else "date", value.isoformat()]
        raise ValueError("unsupported input value type")

    columns = list(frame.columns)
    rows = [
        [
            encode(value, nullable=(column == "previous_version_id"))
            for column, value in zip(columns, row, strict=True)
        ]
        for row in frame.itertuples(index=False, name=None)
    ]
    identity = {
        "columns": [encode(c) for c in columns],
        "index": [encode(x) for x in frame.index],
        "rows": rows,
    }
    return hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def build_versioned_folds(
    versions,
    predictions,
    *,
    selection_cutoff,
    evaluation_as_of,
    n_splits=3,
    test_fraction=0.2,
    include_test=True,
):
    """基于完整追加版本链构造折快照；缺失或时序不明的输入保留排除原因。"""
    as_of = _aware_timestamp(evaluation_as_of, "evaluation_as_of")
    selection = _aware_timestamp(selection_cutoff, "selection_cutoff")
    if selection > as_of:
        raise ValueError("selection cutoff after evaluation")
    if type(n_splits) is not int or n_splits < 2 or not 0 < test_fraction < 0.5:
        raise ValueError("invalid split protocol")
    input_identity = {
        "versions_sha256": _frame_identity(versions),
        "predictions_sha256": _frame_identity(predictions),
        "encoding": "typed_frame_v1",
    }
    v = versions.copy()
    p = predictions.copy()
    if v.empty or p.empty:
        raise ValueError("empty inputs")
    if not {
        "version_id",
        "previous_version_id",
        "fund_code",
        "nav_date",
        "unit_nav",
        "observed_at",
        "recorded_at",
    }.issubset(v.columns):
        raise ValueError("version fields missing")
    if not {
        "sample_id",
        "fund_code",
        "base_nav_date",
        "target_nav_date",
        "prediction_cutoff",
    }.issubset(p.columns):
        raise ValueError("prediction fields missing")
    for frame, field in ((v, "version_id"), (p, "sample_id")):
        if (
            frame[field].isna().any()
            or frame[field].duplicated().any()
            or not frame[field].map(lambda x: isinstance(x, str) and bool(x.strip())).all()
        ):
            raise ValueError("invalid or duplicate identity")
    for frame, field in ((v, "nav_date"), (p, "base_nav_date"), (p, "target_nav_date")):
        frame[field] = _date_column(frame[field], field)
    if (
        p.duplicated(["fund_code", "base_nav_date", "target_nav_date"]).any()
        or (p.target_nav_date <= p.base_nav_date).any()
    ):
        raise ValueError("invalid prediction identity")

    def decimal_nav(value):
        try:
            number = Decimal(str(value))
            if not number.is_finite() or number <= 0:
                raise ValueError("invalid unit nav")
            return number
        except (InvalidOperation, TypeError) as exc:
            raise ValueError("invalid unit nav") from exc

    input_has_float = any(isinstance(value, (float, np.floating)) for value in v.unit_nav)
    v["unit_nav"] = v.unit_nav.map(decimal_nav)
    chains, ambiguous = {}, set()
    for row in v.to_dict("records"):
        key = (row["fund_code"], row["nav_date"])
        chain = chains.setdefault(key, [])
        previous = row["previous_version_id"]
        previous = None if pd.isna(previous) else previous
        if previous != (chain[-1]["version_id"] if chain else None):
            raise ValueError("invalid nav version chain")
        try:
            row["observed_at"] = _aware_timestamp(row["observed_at"], "observed_at")
            row["recorded_at"] = _aware_timestamp(row["recorded_at"], "recorded_at")
            if (
                row["observed_at"] > row["recorded_at"]
                or row["observed_at"].tz_convert("Asia/Shanghai").date() < row["nav_date"].date()
            ):
                ambiguous.add(key)
        except (ValueError, TypeError, OverflowError):
            ambiguous.add(key)
            row["observed_at"] = row["recorded_at"] = None
        if chain and (
            row["recorded_at"] is None
            or chain[-1]["recorded_at"] is None
            or row["recorded_at"] < chain[-1]["recorded_at"]
        ):
            ambiguous.add(key)
        chain.append(row)

    def select(key, cutoff):
        if key in ambiguous:
            return None
        available = [
            x
            for x in chains.get(key, [])
            if x["observed_at"] <= cutoff and x["recorded_at"] <= cutoff
        ]
        return available[-1] if available else None

    all_dates = sorted(p.base_nav_date.unique())
    heldout_count = max(1, math.ceil(len(all_dates) * test_fraction))
    heldout_dates = set(all_dates[-heldout_count:])
    samples = []
    for row in p.to_dict("records"):
        cutoff = _aware_timestamp(row["prediction_cutoff"], "prediction_cutoff")
        if cutoff > as_of:
            raise ValueError("prediction cutoff after evaluation")
        if (
            not row["base_nav_date"].date()
            <= cutoff.tz_convert("Asia/Shanghai").date()
            < row["target_nav_date"].date()
        ):
            raise ValueError("prediction cutoff outside base and target dates")
        keys = sorted(
            (
                key
                for key in chains
                if key[0] == row["fund_code"] and key[1] <= row["base_nav_date"]
            ),
            key=lambda x: x[1],
        )
        selected = (
            [select(key, cutoff) for key in keys]
            if include_test or row["base_nav_date"] not in heldout_dates
            else []
        )
        entry = dict(
            sample_id=row["sample_id"],
            fund_code=row["fund_code"],
            base_nav_date=row["base_nav_date"],
            target_nav_date=row["target_nav_date"],
            cutoff=cutoff,
            feature_status="unknown",
        )
        if selected and all(selected) and selected[-1]["nav_date"] == row["base_nav_date"]:
            prices = pd.DataFrame(
                [
                    dict(
                        fund_code=x["fund_code"],
                        nav_date=x["nav_date"],
                        unit_nav=float(x["unit_nav"]),
                    )
                    for x in selected
                ]
            )
            features = _price_features(prices).iloc[-1]
            if np.isfinite(features[PRICE_FEATURES].to_numpy(dtype=float)).all():
                entry.update(
                    feature_status="available",
                    features={k: float(features[k]) for k in PRICE_FEATURES},
                    feature_version_ids=[x["version_id"] for x in selected],
                )
        samples.append(entry)

    dates = sorted({x["base_nav_date"] for x in samples})
    test_count = max(1, math.ceil(len(dates) * test_fraction))
    dev_dates, test_dates = dates[:-test_count], dates[-test_count:]
    test_samples = [x for x in samples if x["base_nav_date"] in test_dates]
    test_cutoff = min(x["cutoff"] for x in test_samples)
    if selection > test_cutoff:
        raise ValueError("selection cutoff after test cutoff")
    development = [
        x
        for x in samples
        if x["base_nav_date"] in dev_dates and x["target_nav_date"] < test_dates[0]
    ]
    if any(x["cutoff"] > selection for x in development):
        raise ValueError("development prediction cutoff after selection")
    dev_dates = sorted({x["base_nav_date"] for x in development})
    if len(dev_dates) <= n_splits + 1:
        raise ValueError("insufficient development dates")

    def attach(sample, label_cutoff):
        item = dict(sample)
        base = select((sample["fund_code"], sample["base_nav_date"]), label_cutoff)
        target = select((sample["fund_code"], sample["target_nav_date"]), label_cutoff)
        if base is None or target is None:
            item["label_status"] = "unknown"
        else:
            item.update(
                label_status="available",
                y_up=int(target["unit_nav"] > base["unit_nav"]),
                label_version_ids=[base["version_id"], target["version_id"]],
            )
        item["cutoff"] = item["cutoff"].isoformat()
        item["base_nav_date"] = item["base_nav_date"].date().isoformat()
        item["target_nav_date"] = item["target_nav_date"].date().isoformat()
        return item

    folds = []
    for number, (tr, va) in enumerate(
        TimeSeriesSplit(n_splits=n_splits, gap=1).split(dev_dates), 1
    ):
        validation_dates = [dev_dates[i] for i in va]
        valid = [x for x in development if x["base_nav_date"] in validation_dates]
        cutoff = min(x["cutoff"] for x in valid)
        train = [
            x
            for x in development
            if x["base_nav_date"] in [dev_dates[i] for i in tr]
            and x["target_nav_date"] < validation_dates[0]
        ]
        folds.append(
            dict(
                fold=number,
                training_cutoff=cutoff.isoformat(),
                train=[attach(x, cutoff) for x in train],
                validation=[attach(x, selection) for x in valid],
            )
        )
    return dict(
        protocol="versioned_nav_folds_v1",
        label_precision=(
            "decimal_from_float_input_precision_unknown" if input_has_float else "decimal_exact"
        ),
        feature_precision="float64_may_lose_small_differences",
        evaluation_as_of=as_of.isoformat(),
        selection_cutoff=selection.isoformat(),
        final_fit_cutoff=selection.isoformat(),
        input_identity=input_identity,
        time_authority="caller_declared_no_clock_verification",
        final_fit=[attach(x, selection) for x in development],
        test=[attach(x, as_of) for x in test_samples] if include_test else [],
        test_sample_ids=[x["sample_id"] for x in test_samples],
        historical_persistence_status="unknown",
        source_authentication="unknown",
        training_authorized=False,
        folds=folds,
        test_base_dates=[x.date().isoformat() for x in test_dates],
    )
