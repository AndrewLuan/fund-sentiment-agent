# 功能概述：提供不调用 LLM 的基金历史研究入口；用 pandas 构造仅截至基础净值日的
# 行情特征，用 scikit-learn 的 Pipeline、TimeSeriesSplit 和指标比较候选方法。
# 主要职责：build_features 校验净值并产生下一条已记录净值标签；run_experiment 按
# 基础日期分组划分开发集与末尾测试集，清除跨越边界的标签，选定候选后仅评估一次。
# _metrics 通过 sklearn sample_weight 令每个目标日期等权；候选选择汇总所有验证折
# 的预测后评分，避免不规则净值日历使同一目标日期在多个验证折被重复加权。
# predict_model 使用同一 _price_features 计算各基金最新完整特征，核对本项目模型
# 清单与 SHA256 后只推理；拒绝缺特征、错位舆情和训练内日期，不决定目标日期或登记预测。
# 推理 information_cutoff 默认为当前 UTC；所有提供的观察时间不得晚于此截止，缺少
# 行情 observed_at 时明确标为未核验。实验在首次测试评分前记录已使用案例，异常仍保留。
# candidate_set="extended" 显式启用两个固定参数的 sklearn HGB 候选；其中技术候选
# 复用 ta 的收盘值 RSI、PPO 和 Bollinger 指标，保留预热缺值由各训练折的 imputer 处理。
# evaluation_mode="development_only" 保留相同测试边界但不预测或评分测试日期；只用
# 开发指标选择并保存模型。原始全帧仍参与特征构造和内容指纹，不能声称从未读取原始数据。
# _prediction_rows 共用已计算概率序列化测试与开发折案例；各候选默认保留 oof_predictions，
# 含该折训练日期边界和频率基线。include_oof_features 可附加插补前原始数值，缺值为 null。
# development_feedback 区分尚未生成、部分与全部完成；开发折案例参与选模，不是独立测试。
# 案例在评分和预算检查前追加，后续失败不抹掉已生成反馈，不增加 fit 或 predict_proba。
# 未预期异常由最外层失败处理终止尚在运行的候选；已完成候选及其完整反馈不降级。
# sentiment_provenance 仅记录调用方或本地账本的来源声明，不改变任何时间校验；模型
# 单独记录实际使用的训练舆情来源，旧模型缺此字段时返回 unknown_legacy。
# _training_sentiment_source 按实际开发样本筛选快照；_source_method_ids 仅检查声明的
# 日期覆盖与方法 ID 完整性。推理双方声明完整时要求标注/聚合方法 ID 一致，否则拒绝；
# 缺少来源时保持兼容并标为 unverified，matched 不表示真实性或签名认证。
# sentiment_time_mode="archive_assumption" 仅允许开发研究：_archive_context 核对独立记录的
# retrieved_at 与声明的自然日滞后/小时；_add_sentiment 用 source_date、assumed_available_at
# 和 cutoff_at 校验假设，不接受混入 observed_at。假设不证明历史发布或修订版本可用。
# 此模式生成的模型统一标记 archival_research_only，predict_model 拒绝进入现有推理入口。
# _archive_context 还通过 models 检查整个来源对象的显式 temporal_integrity；嵌套来源
# challenged/rejected 在特征构造和 fit 前失败，方法注册不解除该判断；缺标记仍仅为未验证。
# candidate_set="event_mask" 显式比较原价格与事件遮蔽价格；先固定 build_features 样本，
# 再调用 event_features.mask_event_features 增列，不改变标签、预热、切分或评分。事件
# 档案、特征方法元数据及事件模块源码指纹独立保存并参与方法标识；本模式仅开发研究，
# 产物同样禁止前向推理。
# ExperimentError 的 record 保存失败上下文，调用方可与成功返回值一样追加到实验账本。
# 代码库关系：输入是数据适配层的 fund_code/nav_date/unit_nav DataFrame；可选舆情
# 特征由当前 Codex 研究任务提供；默认模式须携带 observed_at/cutoff_at，档案模式使用
# 独立的假定可用时间与来源清单。使用 joblib 保存
# 已在开发集拟合的模型、特征名和元数据；本文件不负责采集、调度、账本写入或预测发布。
# 输入输出与副作用：返回可 JSON 序列化的实验记录；model_output 非空时写模型及其
# 同路径 .json 清单。清单检查只识别格式和意外损坏，调用方仍须只提供项目自己生成、
# 所在目录可信的 joblib 文件；不能把清单当作外部 pickle 文件的安全认证。
# 历史净值回放缺少真实历史公布时间，不能宣称已证明 point-in-time 可用性；预算在
# 每折前后检查并限制本地计算线程，不提供对正在执行的 fit 的硬抢占。

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import warnings
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .models import check_temporal_integrity

PRICE_FEATURES = ["return_1", "return_3", "return_5", "volatility_5"]
TECHNICAL_FEATURES = ["rsi_14", "ppo_12_26", "bollinger_position_20", "bollinger_width_20"]
TREE_PARAMETERS = {
    "max_iter": 100,
    "max_leaf_nodes": 7,
    "min_samples_leaf": 50,
    "l2_regularization": 1,
    "learning_rate": 0.05,
    "early_stopping": False,
    "random_state": 0,
}
HISTORY_COLUMNS = ["fund_code", "nav_date", "unit_nav"]
SENTIMENT_KEYS = ["fund_code", "base_nav_date"]
SENTIMENT_TIMES = ["observed_at", "cutoff_at"]
ARCHIVE_TIMES = ["assumed_available_at", "cutoff_at"]
SENTIMENT_PROVENANCE_NOTE = "来源元数据仅是调用方或本地账本声明；其中任何 verified 字段均不构成签名认证、权限或时间校验豁免。"


class ExperimentError(ValueError):
    """研究失败；record 可供调用方持久化，避免只保留成功候选。"""

    def __init__(self, message: str, record: dict[str, Any]):
        super().__init__(message)
        self.record = record


def _date_column(values: pd.Series, name: str) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if parsed.isna().any() or not pd.api.types.is_datetime64_dtype(parsed):
        raise ValueError(f"{name} 必须是无时区、非空的净值所属日期")
    if (parsed != parsed.dt.normalize()).any():
        raise ValueError(f"{name} 必须是日期，不能携带日内时间")
    return parsed.dt.normalize()


def _validate_history(history: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(history, pd.DataFrame):
        raise ValueError("history 必须是 pandas DataFrame")
    missing = set(HISTORY_COLUMNS) - set(history.columns)
    if missing:
        raise ValueError(f"行情缺少字段: {sorted(missing)}")
    frame = history[HISTORY_COLUMNS].copy()
    if frame.empty or frame.isna().any().any():
        raise ValueError("行情不能为空或含空字段")
    if (
        not frame["fund_code"]
        .map(lambda value: isinstance(value, str) and bool(value.strip()))
        .all()
    ):
        raise ValueError("fund_code 必须是非空字符串，以保留前导零")
    frame["nav_date"] = _date_column(frame["nav_date"], "nav_date")
    frame["unit_nav"] = pd.to_numeric(frame["unit_nav"], errors="raise").astype(float)
    if not np.isfinite(frame["unit_nav"]).all() or (frame["unit_nav"] <= 0).any():
        raise ValueError("unit_nav 必须为有限正数")
    if frame.duplicated(["fund_code", "nav_date"]).any():
        raise ValueError("同一基金同一净值日期存在重复记录；请先明确官方修订版本")
    return frame.sort_values(["fund_code", "nav_date"]).reset_index(drop=True)


def _price_features(history: pd.DataFrame, *, include_technical: bool = False) -> pd.DataFrame:
    """计算截至各基础日期的价格特征，保留最新行及不足预热的行。"""
    frame = _validate_history(history)
    grouped = frame.groupby("fund_code", sort=False)
    for periods in (1, 3, 5):
        frame[f"return_{periods}"] = grouped["unit_nav"].pct_change(
            periods=periods, fill_method=None
        )
    frame["volatility_5"] = frame.groupby("fund_code", sort=False)["return_1"].transform(
        lambda values: values.rolling(5, min_periods=5).std()
    )
    if include_technical:
        from ta.momentum import PercentagePriceOscillator, RSIIndicator
        from ta.volatility import BollingerBands

        for indices in grouped.groups.values():
            close = frame.loc[indices, "unit_nav"]
            frame.loc[indices, "rsi_14"] = RSIIndicator(close, window=14, fillna=False).rsi()
            frame.loc[indices, "ppo_12_26"] = PercentagePriceOscillator(
                close, window_slow=26, window_fast=12, window_sign=9, fillna=False
            ).ppo()
            bands = BollingerBands(close, window=20, window_dev=2, fillna=False)
            frame.loc[indices, "bollinger_position_20"] = bands.bollinger_pband()
            frame.loc[indices, "bollinger_width_20"] = bands.bollinger_wband()
    return frame.rename(columns={"nav_date": "base_nav_date"})


def build_features(history: pd.DataFrame, *, include_technical: bool = False) -> pd.DataFrame:
    """生成历史样本；下一条净值是标签，前五条用于预热且不作为样本。"""
    frame = _price_features(history, include_technical=include_technical)
    grouped = frame.groupby("fund_code", sort=False)
    frame["target_nav_date"] = grouped["base_nav_date"].shift(-1)
    frame["target_return"] = grouped["unit_nav"].shift(-1) / frame["unit_nav"] - 1
    frame["y_up"] = (frame["target_return"] > 0).astype(int)
    frame = frame.dropna(subset=PRICE_FEATURES + ["target_nav_date", "target_return"])
    if not np.isfinite(frame[PRICE_FEATURES + ["target_return"]].to_numpy()).all():
        raise ValueError("净值计算产生非有限收益率或特征")
    return frame.sort_values(["base_nav_date", "fund_code"]).reset_index(drop=True)


def _aware_timestamp(value: Any, name: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError(f"{name} 必须是带时区的非空时间")
    return stamp.tz_convert("UTC")


def _archive_context(provenance: dict | None) -> dict:
    """校验可追溯的档案假设；下载时间不能充当历史可用时间。"""
    if not isinstance(provenance, dict):
        raise ValueError("档案模式必须提供 sentiment_provenance 来源对象")
    check_temporal_integrity(provenance, location="archive_provenance")
    if provenance.get("kind") != "historical_archive":
        raise ValueError("档案模式来源 kind 必须为 historical_archive，不能混用账本快照")
    if not isinstance(provenance.get("manifest"), dict) or not provenance["manifest"]:
        raise ValueError("档案来源必须含非空 manifest")
    retrieved_at = _aware_timestamp(provenance.get("retrieved_at"), "档案 retrieved_at")
    if retrieved_at > pd.Timestamp.now(tz="UTC"):
        raise ValueError("档案 retrieved_at 不能晚于当前时间")
    assumption = provenance.get("availability_assumption")
    if not isinstance(assumption, dict):
        raise ValueError("档案来源必须声明 availability_assumption")
    lag = assumption.get("lag_calendar_days")
    hour = assumption.get("available_hour")
    if not isinstance(lag, int) or isinstance(lag, bool) or lag < 1:
        raise ValueError("档案 lag_calendar_days 必须为正整数")
    if not isinstance(hour, int) or isinstance(hour, bool) or not 0 <= hour <= 23:
        raise ValueError("档案 available_hour 必须为 0..23 的整数")
    if assumption.get("timezone") != "Asia/Shanghai":
        raise ValueError("档案 availability_assumption.timezone 必须为 Asia/Shanghai")
    return {
        "lag_calendar_days": lag,
        "available_hour": hour,
        "timezone": "Asia/Shanghai",
    }


def _add_sentiment(
    samples: pd.DataFrame,
    sentiment: pd.DataFrame | None,
    *,
    time_mode: str = "observed",
    availability_assumption: dict | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    if sentiment is None:
        return samples, []
    if not isinstance(sentiment, pd.DataFrame) or sentiment.empty:
        raise ValueError("提供的舆情特征必须是非空 DataFrame")
    archive = time_mode == "archive_assumption"
    times = ARCHIVE_TIMES if archive else SENTIMENT_TIMES
    metadata = SENTIMENT_KEYS + times + (["source_date"] if archive else [])
    if archive and "observed_at" in sentiment:
        raise ValueError("档案假设模式不能携带 observed_at；真实下载时间请保存在来源 retrieved_at")
    if not archive and {"source_date", "assumed_available_at"}.intersection(sentiment.columns):
        raise ValueError("档案时间字段需要显式 sentiment_time_mode=archive_assumption")
    missing = set(metadata) - set(sentiment.columns)
    if missing:
        raise ValueError(f"舆情缺少字段: {sorted(missing)}")
    features = [column for column in sentiment.columns if column not in metadata]
    if not features:
        raise ValueError("舆情至少需要一个数值特征")
    reserved = set(samples.columns) - set(SENTIMENT_KEYS)
    if reserved.intersection(features):
        raise ValueError(f"舆情特征与保留字段重名: {sorted(reserved.intersection(features))}")
    frame = sentiment.copy()
    frame["base_nav_date"] = _date_column(frame["base_nav_date"], "base_nav_date")
    if frame[SENTIMENT_KEYS].isna().any().any() or frame.duplicated(SENTIMENT_KEYS).any():
        raise ValueError("舆情每个基金/基础日期只能有一行汇总特征，且关联键不能缺失")
    for name in times:
        frame[name] = pd.to_datetime(
            [_aware_timestamp(value, name) for value in frame[name]], utc=True
        )
    available_field = "assumed_available_at" if archive else "observed_at"
    if (frame[available_field] > frame["cutoff_at"]).any():
        raise ValueError(f"舆情 {available_field} 晚于 cutoff_at，存在未来信息")
    if archive:
        if availability_assumption is None:
            raise ValueError("缺少已校验的档案 availability_assumption")
        frame["source_date"] = _date_column(frame["source_date"], "source_date")
        assumed_dates = frame["source_date"] + np.timedelta64(
            availability_assumption["lag_calendar_days"], "D"
        )
        if (assumed_dates != frame["base_nav_date"]).any():
            raise ValueError("档案 source_date 加声明的自然日滞后必须等于 base_nav_date")
        expected_available = (
            (assumed_dates + np.timedelta64(availability_assumption["available_hour"], "h"))
            .dt.tz_localize(availability_assumption["timezone"])
            .dt.tz_convert("UTC")
        )
        if (frame["assumed_available_at"] != expected_available).any():
            raise ValueError("档案 assumed_available_at 与声明的可用日期/小时不一致")
    for name in features:
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype(float)
        if np.isinf(frame[name]).any():
            raise ValueError(f"舆情特征 {name} 不能包含无穷大")
    merged = samples.merge(frame, on=SENTIMENT_KEYS, how="left", validate="one_to_one")
    available = merged["cutoff_at"].notna()
    cutoff_dates = (
        merged.loc[available, "cutoff_at"]
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    if (cutoff_dates < merged.loc[available, "base_nav_date"]).any():
        raise ValueError("舆情 cutoff_at 早于基础净值所属日期")
    if (
        "target_nav_date" in merged
        and (cutoff_dates >= merged.loc[available, "target_nav_date"]).any()
    ):
        raise ValueError("舆情 cutoff_at 已进入目标净值日期，存在未来信息")
    if not available.any():
        raise ValueError("舆情特征没有与可评估行情日期匹配的记录")
    return merged, features


def _frame_hash(frame: pd.DataFrame | None) -> str | None:
    if frame is None:
        return None
    serialized = frame.to_json(
        orient="split", date_format="iso", double_precision=15, default_handler=str
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _source_snapshots(provenance: dict | None) -> list | None:
    if not isinstance(provenance, dict):
        return None
    if provenance.get("kind") == "ledger_snapshot":
        return [
            {"snapshot_id": provenance.get("snapshot_id"), "manifest": provenance.get("manifest")}
        ]
    if provenance.get("kind") == "ledger_snapshots" and isinstance(
        provenance.get("snapshots"), list
    ):
        return provenance["snapshots"]
    return None


def _manifest_key(manifest: Any) -> tuple[str, str] | None:
    if not isinstance(manifest, dict):
        return None
    fund_code = manifest.get("fund_code")
    if not isinstance(fund_code, str) or not fund_code.strip():
        return None
    try:
        day = pd.Timestamp(manifest.get("base_nav_date"))
    except (TypeError, ValueError):
        return None
    if pd.isna(day) or day.tzinfo is not None or day != day.normalize():
        return None
    return fund_code, day.date().isoformat()


def _source_method_ids(
    provenance: dict | None, expected_keys: set[tuple[str, str]] | None
) -> set[tuple[str, str]] | None:
    """只识别完整覆盖的本地来源声明；不执行真实性、签名或权限认证。"""
    entries = _source_snapshots(provenance)
    if not entries or not expected_keys:
        return None
    keys = set()
    methods = set()
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("snapshot_id"), str)
            or not entry["snapshot_id"].strip()
        ):
            return None
        manifest = entry.get("manifest")
        key = _manifest_key(manifest)
        if key is None or key in keys:
            return None
        identifiers = tuple(
            manifest.get(field) for field in ("annotation_method_id", "feature_method_id")
        )
        if not all(
            isinstance(identifier, str) and identifier.strip() for identifier in identifiers
        ):
            return None
        keys.add(key)
        methods.add(identifiers)
    return methods if keys == expected_keys else None


def _training_sentiment_source(provenance: dict, development: pd.DataFrame) -> dict:
    used = development.loc[development["cutoff_at"].notna(), SENTIMENT_KEYS]
    sample_keys = [
        {"fund_code": row.fund_code, "base_nav_date": row.base_nav_date.date().isoformat()}
        for row in used.itertuples(index=False)
    ]
    expected_keys = {(row["fund_code"], row["base_nav_date"]) for row in sample_keys}
    declarations = _source_snapshots(provenance)
    if declarations is None:
        result = deepcopy(provenance)
    else:
        selected = []
        unresolved = []
        for entry in declarations:
            key = _manifest_key(entry.get("manifest")) if isinstance(entry, dict) else None
            if key is None:
                unresolved.append(deepcopy(entry))
            elif key in expected_keys:
                selected.append(deepcopy(entry))
        result = {"kind": "ledger_snapshots", "snapshots": selected}
        if unresolved:
            result["unverified_input_declarations"] = unresolved
    result.update(
        {
            "training_scope": "matched_development_samples",
            "training_sample_keys": sample_keys,
            "completeness": "unverified",
        }
    )
    if (
        not result.get("unverified_input_declarations")
        and _source_method_ids(result, expected_keys) is not None
    ):
        result["completeness"] = "complete"
    return result


def _training_source_method_ids(provenance: dict | None) -> set[tuple[str, str]] | None:
    if (
        not isinstance(provenance, dict)
        or provenance.get("training_scope") != "matched_development_samples"
        or provenance.get("completeness") != "complete"
    ):
        return None
    samples = provenance.get("training_sample_keys")
    if not isinstance(samples, list):
        return None
    keys = [_manifest_key(sample) for sample in samples]
    if not keys or any(key is None for key in keys) or len(set(keys)) != len(keys):
        return None
    return _source_method_ids(provenance, set(keys))


def _metrics(
    labels: pd.Series, probabilities: np.ndarray, target_dates: pd.Series
) -> dict[str, float | int | str]:
    weights = 1 / target_dates.groupby(target_dates).transform("size").to_numpy()
    return {
        "n": len(labels),
        "n_target_dates": int(target_dates.nunique()),
        "weighting": "equal_target_dates",
        "brier_score": float(brier_score_loss(labels, probabilities, sample_weight=weights)),
        "direction_accuracy": float(
            accuracy_score(labels, probabilities >= 0.5, sample_weight=weights)
        ),
        "forecast_coverage": 1.0,
    }


def _range(frame: pd.DataFrame) -> dict[str, str | int]:
    return {
        "n_rows": len(frame),
        "n_dates": int(frame["base_nav_date"].nunique()),
        "first_base_date": frame["base_nav_date"].min().date().isoformat(),
        "last_base_date": frame["base_nav_date"].max().date().isoformat(),
        "last_target_date": frame["target_nav_date"].max().date().isoformat(),
    }


def _prediction_rows(
    samples: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    fold_id: int | None = None,
    training_range: dict | None = None,
    baseline_p_up: float | None = None,
    feature_columns: list[str] | None = None,
) -> list[dict[str, Any]]:
    """序列化已生成预测；可附开发折上下文和插补前特征，不执行模型计算。"""
    frame = samples[
        ["fund_code", "base_nav_date", "target_nav_date", "y_up", "target_return"]
    ].copy()
    for column in ("base_nav_date", "target_nav_date"):
        frame[column] = frame[column].dt.strftime("%Y-%m-%d")
    frame["y_up"] = frame["y_up"].astype(int)
    frame["target_return"] = frame["target_return"].astype(float)
    frame["p_up"] = np.asarray(probabilities, dtype=float)
    if fold_id is not None:
        if training_range is None or baseline_p_up is None:
            raise ValueError("开发折预测需要训练范围和该折频率基线")
        frame["fold_id"] = fold_id
        frame["train_last_base_date"] = training_range["last_base_date"]
        frame["train_last_target_date"] = training_range["last_target_date"]
        frame["baseline_p_up"] = float(baseline_p_up)
    if feature_columns is not None:
        features = samples[feature_columns].astype(object)
        frame["features"] = features.where(features.notna(), None).to_dict(orient="records")
    return frame.to_dict(orient="records")


def _pipeline(estimator: str = "logistic") -> Pipeline:
    steps = [
        (
            "imputer",
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        )
    ]
    if estimator == "logistic":
        steps.extend(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(C=1.0, max_iter=2000, random_state=0)),
            ]
        )
    elif estimator == "hist_gradient_boosting":
        steps.append(("classifier", HistGradientBoostingClassifier(**TREE_PARAMETERS)))
    else:
        raise ValueError(f"不支持的估计器: {estimator}")
    return Pipeline(steps)


def run_experiment(
    history: pd.DataFrame,
    *,
    sentiment: pd.DataFrame | None = None,
    hypothesis: str = "截至基础净值日的行情特征具有下一净值日期方向预测信息",
    n_splits: int = 3,
    test_fraction: float = 0.2,
    min_train_dates: int = 20,
    max_seconds: float = 1200,
    max_candidates: int = 3,
    model_output: str | Path | None = None,
    candidate_set: str = "default",
    evaluation_mode: str = "full",
    sentiment_provenance: dict | None = None,
    sentiment_time_mode: str = "observed",
    include_oof_features: bool = False,
    event_archive: dict | None = None,
) -> dict[str, Any]:
    """按时间比较候选；失败抛出带完整失败记录的 ExperimentError。"""
    started = time.monotonic()
    record: dict[str, Any] = {
        "experiment_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "mode": "historical_replay",
        "candidate_set": candidate_set,
        "evaluation_mode": evaluation_mode,
        "sentiment_time_mode": sentiment_time_mode,
        "development_feedback": {
            "evaluation_role": "out_of_fold_development",
            "independent_test": False,
            "direction_threshold": 0.5,
            "status": "not_started",
            "features_included": include_oof_features,
            "feature_stage": "pre_imputation" if include_oof_features else None,
        },
        "usage_restriction": "archival_research_only"
        if sentiment_time_mode == "archive_assumption" or candidate_set == "event_mask"
        else "candidate_only",
        "sentiment_provenance": deepcopy(sentiment_provenance)
        if sentiment_provenance is not None
        else {"kind": "caller_supplied_timestamps" if sentiment is not None else "not_provided"},
        "sentiment_provenance_note": SENTIMENT_PROVENANCE_NOTE,
        "hypothesis": hypothesis,
        "target": "official_unit_nav_return",
        "label": "next_recorded_nav_return > 0; zero is not up",
        "point_in_time_status": "calendar_causality_only",
        "limitations": [
            "公开历史净值的 observed_at 只表示本次获取时间，不证明净值在历史截止时已公布。",
            "标签使用输入中下一条净值；数据适配层须核实净值日历和缺失记录，不能据此证明下一适用估值日完整。",
            "舆情时间检查验证所给 observed_at/cutoff_at 的一致性，不证明历史快照真实性。",
            "测试集一旦查看应归入开发资料；后续改进需要新的未见日期或前向记录。",
            "预算在每折前后检查；正在执行的 fit 不会被硬抢占。",
        ],
        "code_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {"scikit_learn": sklearn.__version__, "pandas": pd.__version__},
        "parameters": {
            "n_splits": n_splits,
            "test_fraction": test_fraction,
            "min_train_dates": min_train_dates,
            "max_seconds": max_seconds,
            "max_candidates": max_candidates,
            "random_state": 0,
            "candidate_set": candidate_set,
            "evaluation_mode": evaluation_mode,
            "sentiment_time_mode": sentiment_time_mode,
            "include_oof_features": include_oof_features,
        },
        "candidates": [],
        "promotion": "candidate_only",
    }
    if sentiment_time_mode == "archive_assumption":
        record["point_in_time_status"] = "historical_archive_assumption"
        record["archive_provenance"] = deepcopy(sentiment_provenance)
        record["limitations"].append(
            "档案的 source_date 与 assumed_available_at 仅描述实验假设，不证明历史发布或修订版本可用；"
            "真实 retrieved_at 独立记录，滞后不能排除归档修订、回填或标准化影响。"
        )
    if candidate_set == "event_mask" or event_archive is not None:
        record["event_archive"] = deepcopy(event_archive)
    if candidate_set == "event_mask":
        record["point_in_time_status"] = "historical_archive_assumption"
        record["limitations"].append(
            "事件公告档案的可用时间只按显式假设回放；当前获取时间不证明历史版本已可获得。"
            "事件遮蔽仅修改候选输入特征，不调整单位净值、预测目标或筛除样本。"
        )

    def check_budget() -> None:
        if time.monotonic() - started > max_seconds:
            raise TimeoutError(f"实验超过 {max_seconds:g} 秒检查预算")

    try:
        if not isinstance(include_oof_features, bool):
            raise ValueError("include_oof_features 必须为布尔值")
        if candidate_set not in {"default", "extended", "event_mask"}:
            raise ValueError("candidate_set 必须为 default、extended 或 event_mask")
        if evaluation_mode not in {"full", "development_only"}:
            raise ValueError("evaluation_mode 必须为 full 或 development_only")
        if sentiment_time_mode not in {"observed", "archive_assumption"}:
            raise ValueError("sentiment_time_mode 必须为 observed 或 archive_assumption")
        if candidate_set == "event_mask":
            if evaluation_mode != "development_only":
                raise ValueError("event_mask 仅允许 evaluation_mode=development_only")
            if sentiment is not None or sentiment_provenance is not None:
                raise ValueError("event_mask 不接收 sentiment 或 sentiment_provenance")
            if sentiment_time_mode != "observed":
                raise ValueError("event_mask 要求 sentiment_time_mode=observed，事件假设独立记录")
            if not isinstance(event_archive, dict) or not event_archive:
                raise ValueError("event_mask 必须提供非空 event_archive 对象")
        elif event_archive is not None:
            raise ValueError("event_archive 只能用于显式 candidate_set=event_mask")
        if (
            sentiment_time_mode == "observed"
            and isinstance(sentiment_provenance, dict)
            and sentiment_provenance.get("kind") == "historical_archive"
        ):
            raise ValueError(
                "historical_archive 来源需要显式 sentiment_time_mode=archive_assumption"
            )
        availability_assumption = None
        if sentiment_time_mode == "archive_assumption":
            if evaluation_mode != "development_only":
                raise ValueError("档案假设模式仅允许 evaluation_mode=development_only")
            if candidate_set != "default":
                raise ValueError("档案假设模式仅允许接入外部因子的 candidate_set=default")
            if sentiment is None:
                raise ValueError("档案假设模式必须提供档案特征")
            availability_assumption = _archive_context(sentiment_provenance)
            record["availability_assumption"] = availability_assumption
            record["parameters"]["availability_assumption"] = availability_assumption
        if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
            raise ValueError("n_splits 必须为不小于 2 的整数")
        if not 0 < test_fraction < 0.5:
            raise ValueError("test_fraction 必须介于 0 和 0.5 之间")
        if not isinstance(min_train_dates, int) or min_train_dates < 2:
            raise ValueError("min_train_dates 必须为不小于 2 的整数")
        if (
            not isinstance(max_candidates, int)
            or isinstance(max_candidates, bool)
            or max_candidates < 1
        ):
            raise ValueError("max_candidates 必须为正整数")
        if not math.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds 必须为有限正数")
        record["data_hashes"] = {
            "history": _frame_hash(history),
            "sentiment": _frame_hash(sentiment),
        }
        masked_price_features = []
        if candidate_set == "event_mask":
            from . import event_features

            record["event_feature_code_hash"] = hashlib.sha256(
                Path(event_features.__file__).read_bytes()
            ).hexdigest()
            record["data_hashes"]["event_archive"] = hashlib.sha256(
                json.dumps(
                    event_archive, sort_keys=True, ensure_ascii=False, allow_nan=False
                ).encode("utf-8")
            ).hexdigest()
            original_samples = build_features(history)
            samples, metadata = event_features.mask_event_features(
                history, original_samples.copy(deep=True), event_archive
            )
            record["event_feature_metadata"] = deepcopy(metadata)
            record["data_hashes"]["event_feature_metadata"] = hashlib.sha256(
                json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False).encode(
                    "utf-8"
                )
            ).hexdigest()
            if (
                not isinstance(samples, pd.DataFrame)
                or not set(original_samples.columns).issubset(samples.columns)
                or not samples[original_samples.columns].equals(original_samples)
            ):
                raise ValueError("事件特征模块改变了原样本、标签或基础价格列")
            masked_price_features = list(event_features.MASKED_PRICE_FEATURES)
            if masked_price_features != [f"masked_{name}" for name in PRICE_FEATURES] or not set(
                masked_price_features
            ).issubset(samples.columns):
                raise ValueError("事件特征模块缺少固定的四个 masked_price 输入列")
            sentiment_features = []
            record["sentiment_status"] = "not_applicable_event_mask"
        elif candidate_set == "extended":
            samples = build_features(history, include_technical=True)
            sentiment_features = []
            record["sentiment_status"] = (
                "ignored_by_extended_candidate_set" if sentiment is not None else "not_provided"
            )
            record["versions"]["ta"] = version("ta")
        else:
            samples, sentiment_features = _add_sentiment(
                build_features(history),
                sentiment,
                time_mode=sentiment_time_mode,
                availability_assumption=availability_assumption,
            )
            record["sentiment_status"] = "used" if sentiment is not None else "not_provided"
        record["data_hashes"]["samples"] = _frame_hash(samples)
        dates = np.sort(samples["base_nav_date"].unique())
        test_count = max(1, math.ceil(len(dates) * test_fraction))
        development_dates, test_dates = dates[:-test_count], dates[-test_count:]
        if len(development_dates) <= n_splits + 1:
            raise ValueError("可用日期不足，无法按日期建立训练/验证/测试区间")
        test_start = pd.Timestamp(test_dates[0])
        development = samples.loc[
            samples["base_nav_date"].isin(development_dates)
            & (samples["target_nav_date"] < test_start)
        ].copy()
        test = samples.loc[samples["base_nav_date"].isin(test_dates)].copy()
        development_dates = np.sort(development["base_nav_date"].unique())
        record["data_hashes"]["development_samples"] = _frame_hash(development)
        if len(development_dates) <= n_splits + 1:
            raise ValueError("清除跨界标签后可用开发日期不足")
        record["split"] = {
            "group_by": "base_nav_date",
            "development": _range(development),
            "test": _range(test),
            "purge_rule": "train.target_nav_date < validation_or_test.first_base_date",
        }
        splitter = TimeSeriesSplit(n_splits=n_splits, gap=1)
        folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
        fold_records = []
        baseline_predictions = []
        for train_indices, validation_indices in splitter.split(development_dates):
            validation_start = pd.Timestamp(development_dates[validation_indices[0]])
            train = development.loc[
                development["base_nav_date"].isin(development_dates[train_indices])
                & (development["target_nav_date"] < validation_start)
            ]
            validation = development.loc[
                development["base_nav_date"].isin(development_dates[validation_indices])
            ]
            if train["base_nav_date"].nunique() < min_train_dates:
                raise ValueError(
                    f"训练日期不足: 至少需要 {min_train_dates} 个，每折实际最少只有 {train['base_nav_date'].nunique()} 个"
                )
            baseline_probability = float(train.groupby("target_nav_date")["y_up"].mean().mean())
            folds.append((train, validation))
            baseline_predictions.append(np.full(len(validation), baseline_probability))
            fold_records.append(
                {
                    "train": _range(train),
                    "validation": _range(validation),
                    "baseline_p_up": baseline_probability,
                    "baseline": _metrics(
                        validation["y_up"],
                        baseline_predictions[-1],
                        validation["target_nav_date"],
                    ),
                }
            )
        record["validation_folds"] = fold_records
        validation_samples = pd.concat([validation for _, validation in folds])
        record["validation_baseline_metrics"] = _metrics(
            validation_samples["y_up"],
            np.concatenate(baseline_predictions),
            validation_samples["target_nav_date"],
        )
        record["validation_baseline_brier_score"] = record["validation_baseline_metrics"][
            "brier_score"
        ]
        candidates = [("price_only", PRICE_FEATURES, "logistic")]
        if candidate_set == "event_mask":
            candidates.append(("masked_price", masked_price_features, "logistic"))
        elif candidate_set == "extended":
            candidates.extend(
                [
                    ("price_tree", PRICE_FEATURES, "hist_gradient_boosting"),
                    (
                        "technical_tree",
                        PRICE_FEATURES + TECHNICAL_FEATURES,
                        "hist_gradient_boosting",
                    ),
                ]
            )
        elif sentiment_features:
            candidates.append(
                ("price_plus_sentiment", PRICE_FEATURES + sentiment_features, "logistic")
            )
        record["candidates_skipped_by_budget"] = [
            name for name, _, _ in candidates[max_candidates:]
        ]
        candidates = candidates[:max_candidates]
        with threadpool_limits(limits=1):
            for name, feature_columns, estimator in candidates:
                candidate: dict[str, Any] = {
                    "name": name,
                    "status": "running",
                    "feature_columns": feature_columns,
                    "estimator": estimator,
                    "estimator_parameters": (
                        TREE_PARAMETERS.copy()
                        if estimator == "hist_gradient_boosting"
                        else {"C": 1.0, "max_iter": 2000, "random_state": 0}
                    ),
                    "folds": [],
                    "oof_predictions": [],
                    "feedback_status": "not_started",
                }
                record["candidates"].append(candidate)
                try:
                    validation_predictions = []
                    for fold_id, (train, validation) in enumerate(folds, start=1):
                        check_budget()
                        if train["y_up"].nunique() < 2:
                            raise ValueError("训练集需要涨与不涨两类标签")
                        pipeline = _pipeline(estimator)
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", ConvergenceWarning)
                            pipeline.fit(train[feature_columns], train["y_up"])
                        probabilities = pipeline.predict_proba(validation[feature_columns])[:, 1]
                        validation_predictions.append(probabilities)
                        fold_record = fold_records[fold_id - 1]
                        candidate["oof_predictions"].extend(
                            _prediction_rows(
                                validation,
                                probabilities,
                                fold_id=fold_id,
                                training_range=fold_record["train"],
                                baseline_p_up=fold_record["baseline_p_up"],
                                feature_columns=feature_columns if include_oof_features else None,
                            )
                        )
                        candidate["feedback_status"] = "partial"
                        record["development_feedback"]["status"] = "partial"
                        candidate["folds"].append(
                            _metrics(
                                validation["y_up"], probabilities, validation["target_nav_date"]
                            )
                        )
                        check_budget()
                    candidate["validation_metrics"] = _metrics(
                        validation_samples["y_up"],
                        np.concatenate(validation_predictions),
                        validation_samples["target_nav_date"],
                    )
                    candidate["validation_brier_score"] = candidate["validation_metrics"][
                        "brier_score"
                    ]
                    candidate["status"] = "completed"
                    candidate["feedback_status"] = "completed"
                except TimeoutError:
                    candidate["status"] = "failed"
                    candidate["error"] = "计算预算耗尽"
                    raise
                except (ValueError, ConvergenceWarning) as error:
                    candidate["status"] = "failed"
                    candidate["error"] = str(error)
            if all(candidate["status"] == "completed" for candidate in record["candidates"]):
                record["development_feedback"]["status"] = "completed"
            successful = [
                candidate
                for candidate in record["candidates"]
                if candidate["status"] == "completed"
            ]
            if not successful:
                raise ValueError("所有候选均失败；已保留各候选失败原因")
            selected = min(successful, key=lambda candidate: candidate["validation_brier_score"])
            record["training_sentiment_provenance"] = (
                _training_sentiment_source(record["sentiment_provenance"], development)
                if selected["name"] == "price_plus_sentiment"
                else {"kind": "not_used_by_selected_model"}
            )
            record["selection"] = {
                "method": selected["name"],
                "metric": "validation_brier_score",
                "value": selected["validation_brier_score"],
                "test_used_for_selection": False,
                "estimator": selected["estimator"],
            }
            record["recommendation"] = (
                "retain_frequency_baseline"
                if record["validation_baseline_brier_score"] <= selected["validation_brier_score"]
                else "candidate_requires_forward_validation"
            )
            record["recommendation_basis"] = "development_out_of_fold_brier_score"
            check_budget()
            pipeline = _pipeline(selected["estimator"])
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                pipeline.fit(development[selected["feature_columns"]], development["y_up"])
            check_budget()
            record["heldout_status"] = "reserved_not_evaluated"
            if evaluation_mode == "full":
                test_probability = pipeline.predict_proba(test[selected["feature_columns"]])[:, 1]
                baseline_probability = float(
                    development.groupby("target_nav_date")["y_up"].mean().mean()
                )
                record["evaluated_test_cases"] = [
                    {
                        "fund_code": row.fund_code,
                        "target_nav_date": row.target_nav_date.date().isoformat(),
                    }
                    for row in test.itertuples(index=False)
                ]
                record["heldout_status"] = "evaluation_started"
                record["test_metrics"] = {
                    "selected": _metrics(test["y_up"], test_probability, test["target_nav_date"]),
                    "historical_up_frequency": _metrics(
                        test["y_up"],
                        np.full(len(test), baseline_probability),
                        test["target_nav_date"],
                    ),
                    "baseline_p_up": baseline_probability,
                }
                if selected["name"] == "price_only":
                    record["test_metrics"]["price_only"] = record["test_metrics"]["selected"].copy()
                elif any(candidate["name"] == "price_only" for candidate in successful):
                    check_budget()
                    price_pipeline = _pipeline()
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", ConvergenceWarning)
                        price_pipeline.fit(development[PRICE_FEATURES], development["y_up"])
                    record["test_metrics"]["price_only"] = _metrics(
                        test["y_up"],
                        price_pipeline.predict_proba(test[PRICE_FEATURES])[:, 1],
                        test["target_nav_date"],
                    )
                record["heldout_status"] = "evaluated"
            check_budget()
        if evaluation_mode == "full":
            record["test_predictions"] = _prediction_rows(test, test_probability)
        record["method_id"] = hashlib.sha256(
            json.dumps(
                {
                    "code_hash": record["code_hash"],
                    "data_hash": record["data_hashes"]["development_samples"],
                    "method": selected["name"],
                    "feature_columns": selected["feature_columns"],
                    "estimator": selected["estimator"],
                    "estimator_parameters": selected["estimator_parameters"],
                    "sentiment_time_mode": sentiment_time_mode,
                    "availability_assumption": availability_assumption,
                    "event_archive_sha256": record["data_hashes"].get("event_archive"),
                    "event_feature_metadata_sha256": record["data_hashes"].get(
                        "event_feature_metadata"
                    ),
                    **(
                        {"event_feature_code_hash": record["event_feature_code_hash"]}
                        if candidate_set == "event_mask"
                        else {}
                    ),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if model_output is not None:
            output = Path(model_output)
            output.parent.mkdir(parents=True, exist_ok=True)
            artifact_metadata = {
                "candidate_name": selected["name"],
                "candidate_set": candidate_set,
                "evaluation_mode": evaluation_mode,
                "sentiment_time_mode": sentiment_time_mode,
                "usage_restriction": record["usage_restriction"],
                "point_in_time_status": record["point_in_time_status"],
                "availability_assumption": availability_assumption,
                "archive_provenance": record.get("archive_provenance"),
                "event_archive": record.get("event_archive"),
                "event_feature_metadata": record.get("event_feature_metadata"),
                "event_archive_sha256": record["data_hashes"].get("event_archive"),
                "event_feature_metadata_sha256": record["data_hashes"].get(
                    "event_feature_metadata"
                ),
                "estimator": selected["estimator"],
                "estimator_parameters": selected["estimator_parameters"],
                "feature_spec": {
                    "price": PRICE_FEATURES if selected["name"] != "masked_price" else [],
                    "masked_price": masked_price_features
                    if selected["name"] == "masked_price"
                    else [],
                    "event_source": {
                        "event_archive_sha256": record["data_hashes"]["event_archive"],
                        "event_feature_metadata_sha256": record["data_hashes"][
                            "event_feature_metadata"
                        ],
                    }
                    if selected["name"] == "masked_price"
                    else None,
                    "technical": TECHNICAL_FEATURES if selected["name"] == "technical_tree" else [],
                    "sentiment": sentiment_features
                    if selected["name"] == "price_plus_sentiment"
                    else [],
                },
                "recommendation": record["recommendation"],
                "recommendation_basis": record["recommendation_basis"],
                "training_sentiment_provenance": record["training_sentiment_provenance"],
                "sentiment_provenance_note": SENTIMENT_PROVENANCE_NOTE,
            }
            if candidate_set == "event_mask":
                artifact_metadata["event_feature_code_hash"] = record["event_feature_code_hash"]
            joblib.dump(
                {
                    **artifact_metadata,
                    "pipeline": pipeline,
                    "feature_columns": selected["feature_columns"],
                    "method_id": record["method_id"],
                    "experiment_id": record["experiment_id"],
                    "training_range": _range(development),
                    "trained_on_test": False,
                },
                output,
                compress=3,
            )
            record["model_output"] = str(output.resolve())
            record["model_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
            manifest = {
                **artifact_metadata,
                "format": "fund-research-joblib",
                "version": 1,
                "model_sha256": record["model_sha256"],
                "method_id": record["method_id"],
                "experiment_id": record["experiment_id"],
                "feature_columns": selected["feature_columns"],
                "training_range": _range(development),
            }
            manifest_path = output.with_name(output.name + ".json")
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            record["model_manifest"] = str(manifest_path.resolve())
        record["status"] = "completed"
        record["elapsed_seconds"] = time.monotonic() - started
        return record
    except Exception as error:
        for candidate in record["candidates"]:
            if candidate["status"] == "running":
                candidate["status"] = "failed"
                candidate["error"] = str(error)
                candidate["error_type"] = type(error).__name__
                candidate["feedback_status"] = (
                    "partial" if candidate["oof_predictions"] else "not_started"
                )
        record["status"] = "failed"
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        record["elapsed_seconds"] = time.monotonic() - started
        raise ExperimentError(str(error), record) from error


def predict_model(
    model_path: Path,
    history: pd.DataFrame,
    *,
    sentiment: pd.DataFrame | None = None,
    information_cutoff: datetime | None = None,
    sentiment_provenance: dict | None = None,
) -> dict[str, Any]:
    """仅加载本项目可信模型作最新日期推理；清单不构成外来 joblib 的安全认证。"""
    now = datetime.now(timezone.utc)
    cutoff = _aware_timestamp(
        now if information_cutoff is None else information_cutoff, "information_cutoff"
    )
    if cutoff > pd.Timestamp(now):
        raise ValueError("information_cutoff 不能晚于当前时间")
    path = Path(model_path)
    manifest_path = path.with_name(path.name + ".json")
    if not manifest_path.is_file():
        raise ValueError("缺少本项目生成的模型清单，拒绝加载 joblib")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "fund-research-joblib"
        or manifest.get("version") != 1
    ):
        raise ValueError("模型清单格式不属于本项目支持的生成版本")
    if (
        manifest.get("usage_restriction") == "archival_research_only"
        or manifest.get("sentiment_time_mode") == "archive_assumption"
    ):
        raise ValueError(
            "archival_research_only 模型只能用于历史档案研究，不能进入现有前向推理入口"
        )
    model_bytes = path.read_bytes()
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()
    if model_sha256 != manifest.get("model_sha256"):
        raise ValueError("模型 SHA256 与生成清单不一致，拒绝加载")
    bundle = joblib.load(io.BytesIO(model_bytes))
    if not isinstance(bundle, dict) or not isinstance(bundle.get("pipeline"), Pipeline):
        raise ValueError("模型缺少本项目 Pipeline")
    for field in ("method_id", "experiment_id", "feature_columns", "training_range"):
        if field not in bundle or bundle[field] != manifest.get(field):
            raise ValueError(f"模型与清单中的 {field} 不一致")
    for field in (
        "candidate_name",
        "candidate_set",
        "evaluation_mode",
        "estimator",
        "estimator_parameters",
        "feature_spec",
        "recommendation",
        "recommendation_basis",
        "training_sentiment_provenance",
        "sentiment_provenance_note",
        "sentiment_time_mode",
        "usage_restriction",
        "point_in_time_status",
        "availability_assumption",
        "archive_provenance",
        "event_archive",
        "event_feature_metadata",
        "event_archive_sha256",
        "event_feature_metadata_sha256",
        "event_feature_code_hash",
    ):
        if field in manifest and bundle.get(field) != manifest[field]:
            raise ValueError(f"模型与清单中的 {field} 不一致")
    if (
        bundle.get("usage_restriction") == "archival_research_only"
        or bundle.get("sentiment_time_mode") == "archive_assumption"
    ):
        raise ValueError(
            "archival_research_only 模型只能用于历史档案研究，不能进入现有前向推理入口"
        )
    if bundle.get("trained_on_test") is not False:
        raise ValueError("模型缺少仅开发集训练的标记")
    feature_columns = bundle["feature_columns"]
    if (
        not isinstance(feature_columns, list)
        or not all(isinstance(name, str) for name in feature_columns)
        or not set(PRICE_FEATURES).issubset(feature_columns)
    ):
        raise ValueError("模型特征契约不完整")
    technical_columns = bundle.get("feature_spec", {}).get("technical", [])
    if (
        not isinstance(technical_columns, list)
        or not set(technical_columns).issubset(TECHNICAL_FEATURES)
        or not set(technical_columns).issubset(feature_columns)
    ):
        raise ValueError("模型技术特征契约不完整")
    latest = (
        _price_features(history, include_technical=bool(technical_columns))
        .groupby("fund_code", sort=False)
        .tail(1)
        .copy()
    )
    cutoff_date = cutoff.tz_convert("Asia/Shanghai").tz_localize(None).normalize()
    if (latest["base_nav_date"] > cutoff_date).any():
        raise ValueError("最新基础净值日期晚于本次信息截止的上海日期")
    point_in_time_status = "unverified_missing_nav_observed_at"
    if "observed_at" in history:
        history_observed = pd.to_datetime(
            [_aware_timestamp(value, "行情 observed_at") for value in history["observed_at"]],
            utc=True,
        )
        if (history_observed > cutoff).any():
            raise ValueError("行情 observed_at 晚于本次信息截止")
        point_in_time_status = "observation_cutoff_checked"
    if isinstance(sentiment, pd.DataFrame):
        for field in SENTIMENT_TIMES:
            if field in sentiment:
                stamps = pd.to_datetime(
                    [_aware_timestamp(value, f"舆情 {field}") for value in sentiment[field]],
                    utc=True,
                )
                if (stamps > cutoff).any():
                    raise ValueError(f"舆情 {field} 晚于本次信息截止")
    if not np.isfinite(latest[PRICE_FEATURES].to_numpy()).all():
        raise ValueError(
            "最新日期行情特征不足或非有限；每只基金至少需要 6 条有效净值，不能回退旧日期"
        )
    if technical_columns and not np.isfinite(latest[technical_columns].to_numpy()).all():
        raise ValueError("最新技术指标特征不足或非有限；需满足全部指标预热窗口，不能回退旧日期")
    training_last_date = pd.Timestamp(bundle["training_range"]["last_target_date"])
    if (latest["base_nav_date"] <= training_last_date).any():
        raise ValueError("推理基础日期必须晚于模型训练范围的最后目标日期")
    sentiment_columns = [
        column for column in feature_columns if column not in PRICE_FEATURES + technical_columns
    ]
    sentiment_status = "not_required_ignored" if sentiment is not None else "not_required"
    sentiment_method_compatibility = "not_applicable"
    if sentiment_columns:
        if sentiment is None:
            raise ValueError(f"模型需要舆情特征: {sentiment_columns}")
        if not isinstance(sentiment, pd.DataFrame) or not set(
            SENTIMENT_KEYS + sentiment_columns
        ).issubset(sentiment.columns):
            raise ValueError(f"舆情缺少模型需要的关联键或特征: {sentiment_columns}")
        aligned = sentiment.copy()
        aligned["base_nav_date"] = _date_column(aligned["base_nav_date"], "base_nav_date")
        expected_keys = set(latest[SENTIMENT_KEYS].itertuples(index=False, name=None))
        supplied_keys = set(aligned[SENTIMENT_KEYS].itertuples(index=False, name=None))
        if supplied_keys != expected_keys:
            raise ValueError("舆情关联键必须恰好匹配每只基金最新 base_nav_date，不能接入其他日期")
        latest, _ = _add_sentiment(latest, aligned)
        if not np.isfinite(latest[sentiment_columns].to_numpy()).all():
            raise ValueError("最新日期所需舆情特征不完整或非有限")
        sentiment_status = "used"
        sentiment_method_compatibility = "unverified"
        training_methods = _training_source_method_ids(bundle.get("training_sentiment_provenance"))
        inference_keys = {
            (row.fund_code, row.base_nav_date.date().isoformat())
            for row in latest.itertuples(index=False)
        }
        inference_methods = _source_method_ids(sentiment_provenance, inference_keys)
        if training_methods is not None and inference_methods is not None:
            if len(training_methods) != 1 or training_methods != inference_methods:
                raise ValueError("舆情 annotation_method_id/feature_method_id 与训练模型不一致")
            sentiment_method_compatibility = "matched"
    with threadpool_limits(limits=1):
        probabilities = bundle["pipeline"].predict_proba(latest[feature_columns])[:, 1]
    predictions = []
    for row, probability in zip(latest.itertuples(index=False), probabilities, strict=True):
        prediction = {
            "fund_code": row.fund_code,
            "base_nav_date": row.base_nav_date.date().isoformat(),
            "p_up": float(probability),
        }
        if sentiment_columns:
            prediction["cutoff_at"] = row.cutoff_at.isoformat()
            prediction["observed_at"] = row.observed_at.isoformat()
        predictions.append(prediction)
    return {
        "mode": "model_inference",
        "method_id": bundle["method_id"],
        "experiment_id": bundle["experiment_id"],
        "model_sha256": model_sha256,
        "feature_columns": feature_columns,
        "candidate_name": bundle.get("candidate_name", "not_recorded"),
        "estimator": bundle.get("estimator", "not_recorded"),
        "recommendation": bundle.get("recommendation", "not_recorded"),
        "recommendation_basis": bundle.get("recommendation_basis", "not_recorded"),
        "candidate_set": bundle.get("candidate_set", "not_recorded"),
        "evaluation_mode": bundle.get("evaluation_mode", "not_recorded"),
        "training_sentiment_provenance": bundle.get(
            "training_sentiment_provenance", {"kind": "unknown_legacy"}
        ),
        "sentiment_provenance_note": SENTIMENT_PROVENANCE_NOTE,
        "sentiment_provenance": deepcopy(sentiment_provenance)
        if sentiment_provenance is not None
        else {"kind": "caller_supplied_timestamps" if sentiment is not None else "not_provided"},
        "sentiment_method_compatibility": sentiment_method_compatibility,
        "sentiment_method_compatibility_note": "matched 仅比较方法ID及声明的样本覆盖，不构成真实性或签名认证。",
        "training_range": bundle["training_range"],
        "sentiment_status": sentiment_status,
        "predictions": predictions,
        "formal_prediction_recorded": False,
        "target_date_status": "not_assigned",
        "information_cutoff": cutoff.isoformat(),
        "point_in_time_status": point_in_time_status,
        "point_in_time_note": "只核对所给观察时间和截止的一致性；不能独立证明历史快照或官方公布时间。",
    }
