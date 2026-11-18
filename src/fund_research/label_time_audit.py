# 功能概述：审计日期分组实验中训练标签的声明可用时间。
# 主要职责：复用实验的日期分组及跨界清除，为每折保留可用样本并记录排除原因。
# 代码库关系：与 experiment 的 TimeSeriesSplit 口径一致；输出供研究者审阅与后续接线。
# 声明时间不证明历史持久化；本入口不训练模型或修改已有实验。

import math

from sklearn.model_selection import TimeSeriesSplit

from .experiment import _aware_timestamp, _date_column


def audit_label_times(frame, *, selection_cutoff, as_of, n_splits=3, test_fraction=0.2):
    """按显式验证 cutoff 审计每折训练标签；返回可追溯样本和排除原因。"""
    required = {
        "sample_id",
        "fund_code",
        "base_nav_date",
        "target_nav_date",
        "label_observed_at",
        "label_recorded_at",
        "prediction_cutoff",
    }
    if not required.issubset(frame.columns):
        raise ValueError("label audit columns missing")
    if type(n_splits) is not int or n_splits < 2 or not 0 < test_fraction < 0.5:
        raise ValueError("invalid split protocol")
    selection = _aware_timestamp(selection_cutoff, "selection_cutoff")
    limit = _aware_timestamp(as_of, "as_of")
    if selection > limit:
        raise ValueError("selection cutoff after as_of")
    data = frame.copy()
    if data.empty:
        raise ValueError("empty samples")
    if data["sample_id"].isna().any() or data["sample_id"].duplicated().any():
        raise ValueError("sample identities must be unique")
    for name in ("base_nav_date", "target_nav_date"):
        data[name] = _date_column(data[name], name)
    if (data["target_nav_date"] <= data["base_nav_date"]).any():
        raise ValueError("invalid target date")
    for row in data.itertuples(index=False):
        try:
            cutoff_date = (
                _aware_timestamp(row.prediction_cutoff, "prediction_cutoff")
                .tz_convert("Asia/Shanghai")
                .date()
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("prediction cutoff unavailable") from exc
        if not row.base_nav_date.date() <= cutoff_date < row.target_nav_date.date():
            raise ValueError("prediction cutoff outside base and target dates")
    if data.duplicated(["fund_code", "base_nav_date", "target_nav_date"]).any():
        raise ValueError("duplicate sample identity")
    dates = sorted(data["base_nav_date"].unique())
    count = max(1, math.ceil(len(dates) * test_fraction))
    dev_dates, test_dates = dates[:-count], dates[-count:]
    test_cutoff = min(
        _aware_timestamp(x, "prediction_cutoff")
        for x in data[data.base_nav_date.isin(test_dates)].prediction_cutoff
    )
    if selection > test_cutoff:
        raise ValueError("selection cutoff after test cutoff")
    development = data[data.base_nav_date.isin(dev_dates) & (data.target_nav_date < test_dates[0])]
    if any(
        _aware_timestamp(value, "prediction_cutoff") > selection
        for value in development.prediction_cutoff
    ):
        raise ValueError("development prediction cutoff after selection")
    dev_dates = sorted(development.base_nav_date.unique())
    if len(dev_dates) <= n_splits + 1:
        raise ValueError("insufficient development dates")
    folds = []
    for number, (train_idx, valid_idx) in enumerate(
        TimeSeriesSplit(n_splits=n_splits, gap=1).split(dev_dates), 1
    ):
        validation_start = dev_dates[valid_idx[0]]
        validation = development[development.base_nav_date.isin([dev_dates[i] for i in valid_idx])]
        train = development[
            development.base_nav_date.isin([dev_dates[i] for i in train_idx])
            & (development.target_nav_date < validation_start)
        ]
        try:
            cutoffs = [
                _aware_timestamp(v, "prediction_cutoff") for v in validation.prediction_cutoff
            ]
            cutoff = min(cutoffs)
            if cutoff > selection:
                raise ValueError("validation cutoff after selection cutoff")
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("validation cutoff unavailable") from exc

        def inspect(rows, deadline):
            included, excluded = [], []
            for row in rows.itertuples(index=False):
                try:
                    observed = _aware_timestamp(row.label_observed_at, "label_observed_at")
                    recorded = _aware_timestamp(row.label_recorded_at, "label_recorded_at")
                except (ValueError, TypeError, OverflowError):
                    excluded.append(
                        dict(sample_id=row.sample_id, reason="missing_or_invalid_label_time")
                    )
                    continue
                if observed > recorded:
                    reason = "invalid_time_order"
                elif observed.tz_convert("Asia/Shanghai").date() < row.target_nav_date.date():
                    reason = "target_nav_time_unknown"
                elif observed > deadline or recorded > deadline:
                    reason = "label_after_cutoff"
                else:
                    included.append(row.sample_id)
                    continue
                excluded.append(dict(sample_id=row.sample_id, reason=reason))
            return included, excluded

        included, excluded = inspect(train, cutoff)
        validation_included, validation_excluded = inspect(validation, selection)
        folds.append(
            dict(
                fold=number,
                validation_cutoff=cutoff.isoformat(),
                validation_sample_ids=validation.sample_id.tolist(),
                validation_label_included=validation_included,
                validation_label_excluded=validation_excluded,
                included_sample_ids=included,
                excluded=excluded,
                excluded_counts={
                    reason: sum(x["reason"] == reason for x in excluded)
                    for reason in (
                        "missing_or_invalid_label_time",
                        "invalid_time_order",
                        "target_nav_time_unknown",
                        "label_after_cutoff",
                    )
                },
            )
        )
    final_included, final_excluded = inspect(development, selection)
    return dict(
        selection_cutoff=selection.isoformat(),
        as_of=limit.isoformat(),
        final_fit_included=final_included,
        final_fit_excluded=final_excluded,
        target_time_basis="date_only_no_publication_time_proof",
        time_authority="caller_declared_no_clock_verification",
        protocol="declared_label_availability_v1",
        time_basis="caller_declared",
        historical_persistence_status="unknown",
        test_base_dates=[str(x) for x in test_dates],
        folds=folds,
    )
