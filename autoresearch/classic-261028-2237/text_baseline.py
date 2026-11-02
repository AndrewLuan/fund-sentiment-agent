"""功能概述：原始日频文本与价格的内存研究原型，仅用合成数据验证接口。

数值扩展：extra_numeric_columns 显式保留 lex_ 或 expression_ 前缀特征，只用于 include_text=False；
text_logistic_c 仅显式调整文本加价格逻辑回归的整体L2强度，默认1.0保持原行为；
纯数值和HGB路径拒绝非默认值。参数在拟合前校验，结果记录实际传入的C，
不在验证结果上搜索或缩放概率；同一个C作用于组合模型全部系数。
允许 NaN 留给训练折内 imputer，拒绝无穷值和元数据列。默认文本路径保持原行为。
estimator 可显式选择现有固定参数 HGB，仅用于数值输入；结果保存估计器与参数，
各折仍新建同一 Pipeline。默认 logistic 与旧文本研究兼容，不支持文本转稠密后喂树。
主要职责：build_pipeline 组合现有价格预处理与 sklearn 字符 TF-IDF；
validate_samples 校验每日原文、来源行、基金日期及原价格标签，不补缺失或去重；
make_folds 沿用 base_nav_date 分组 TimeSeriesSplit(gap=1) 和训练标签 purge，
validation_dates 可显式传给 sklearn 的 test_size，默认None保持原切分；最少训练
日期与目标purge不变。只处理调用者提供的开发样本，不创建新留出；evaluate_development 为每折新建
Pipeline，训练折拟合全部预处理，保存 OOF、来源输入哈希和训练词表/IDF指纹。
ConvergenceWarning 或其他拟合错误保留为失败；此前完成折的案例保留，部分成功
不计算完整验证分数。_text_diagnostics 只在成功拟合后记录词表及验证零向量比例。
折后汇总或序列化失败也保留全部已完成折和OOF；序列化失败时清除可重算的评分
与文本诊断，返回带stage的内存失败记录，供外层保存，不重新拟合。
代码库关系：复用 experiment 的价格流水线、日期校验、范围、指纹、逐例输出与
评分；通过相邻只读旧驱动复用 classes_ 显式概率映射；不改生产模型或数据接口。
输入输出与副作用：无文件/网络/账本/模型导出入口，除导入旧代码外不读取外部
资料；输入为带 daily_text 和严格 source_row_present=True 的开发 DataFrame。
返回 JSON 可序列化诊断对象，不返回已拟合模型。原型尚无真实来源时间核验、
冻结或晋升能力，不能直接作为真实档案实验入口；真实接入缺口见同目录设计文档。
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from fund_research import experiment

SPEC = importlib.util.spec_from_file_location(
    "text_baseline_prior_probability", Path(__file__).with_name("run_recent_prior_research.py")
)
prior = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prior)

TEXT_COLUMN = "daily_text"
SOURCE_COLUMN = "source_row_present"
TEXT_PARAMETERS = {
    "analyzer": "char",
    "ngram_range": (2, 4),
    "min_df": 0.01,
    "max_df": 1.0,
    "max_features": 5000,
    "lowercase": False,
    "norm": "l2",
    "use_idf": True,
    "smooth_idf": True,
    "sublinear_tf": False,
}
REQUIRED = [
    "fund_code",
    "base_nav_date",
    "target_nav_date",
    "y_up",
    "target_return",
    *experiment.PRICE_FEATURES,
    TEXT_COLUMN,
    SOURCE_COLUMN,
]


def _check_estimator(estimator: str, include_text: bool) -> None:
    if estimator not in ("logistic", "hist_gradient_boosting"):
        raise ValueError("estimator 必须为 logistic 或 hist_gradient_boosting")
    if include_text and estimator != "logistic":
        raise ValueError("树模型仅允许 include_text=False")


def _check_text_c(value: float, include_text: bool) -> None:
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        raise ValueError("text_logistic_c 必须为有限正数")
    if not include_text and value != 1.0:
        raise ValueError("text_logistic_c 非默认值仅用于文本组合模型")


def build_pipeline(
    *, include_text: bool = True, estimator: str = "logistic", text_logistic_c: float = 1.0
) -> Pipeline:
    """创建固定候选；logistic 保持原标准化，HGB 使用既有填补器且不读取文本。"""
    if type(include_text) is not bool:
        raise ValueError("include_text 必须是布尔值")
    _check_estimator(estimator, include_text)
    _check_text_c(text_logistic_c, include_text)
    price = experiment._pipeline(estimator)
    if estimator == "hist_gradient_boosting":
        return price
    classifier = clone(price.named_steps["classifier"]).set_params(solver="lbfgs", l1_ratio=0.0)
    if not include_text:
        return Pipeline([*price.steps[:-1], ("classifier", classifier)])
    classifier.set_params(C=float(text_logistic_c))
    columns = ColumnTransformer(
        [
            ("price", price[:-1], experiment.PRICE_FEATURES.copy()),
            ("text", TfidfVectorizer(**TEXT_PARAMETERS), TEXT_COLUMN),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
    return Pipeline([("features", columns), ("classifier", classifier)])


def validate_samples(
    samples: pd.DataFrame, *, extra_numeric_columns: tuple[str, ...] = ()
) -> pd.DataFrame:
    """只接收有显式来源行的原文字符串；空原文可保留，缺来源不能替换成空原文。"""
    if not isinstance(samples, pd.DataFrame) or samples.empty:
        raise ValueError("开发样本必须是非空 DataFrame")
    if (
        not isinstance(extra_numeric_columns, tuple)
        or any(
            not isinstance(name, str)
            or not name.startswith(("lex_", "expression_"))
            or name in REQUIRED
            for name in extra_numeric_columns
        )
        or len(set(extra_numeric_columns)) != len(extra_numeric_columns)
    ):
        raise ValueError("额外数值特征须为不重复的 lex_ 或 expression_ 列名元组")
    missing = set(REQUIRED + list(extra_numeric_columns)) - set(samples.columns)
    if missing:
        raise ValueError(f"开发样本缺少字段: {sorted(missing)}")
    frame = samples[REQUIRED + list(extra_numeric_columns)].copy(deep=True)
    if not frame["fund_code"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("fund_code 必须是非空字符串")
    for column in ("base_nav_date", "target_nav_date"):
        frame[column] = experiment._date_column(frame[column], column)
    if frame.duplicated(["fund_code", "base_nav_date"]).any():
        raise ValueError("基金基础日期重复")
    if frame.duplicated(["fund_code", "target_nav_date"]).any():
        raise ValueError("基金目标日期重复")
    if (frame["target_nav_date"] <= frame["base_nav_date"]).any():
        raise ValueError("目标日期必须晚于基础日期")
    if not frame[SOURCE_COLUMN].map(lambda x: isinstance(x, (bool, np.bool_)) and bool(x)).all():
        raise ValueError("每条文本必须有严格为 True 的 source_row_present")
    if not frame[TEXT_COLUMN].map(lambda x: isinstance(x, str)).all():
        raise ValueError("daily_text 必须是原文字符串，缺文本不默认空")
    for value in frame[TEXT_COLUMN]:
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise ValueError("daily_text 包含无效 Unicode") from error
    for column in [*experiment.PRICE_FEATURES, "target_return"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"{column} 必须为有限数值")
    if (
        not frame["y_up"]
        .map(
            lambda x: (
                isinstance(x, (int, np.integer))
                and not isinstance(x, (bool, np.bool_))
                and x in (0, 1)
            )
        )
        .all()
    ):
        raise ValueError("y_up 必须为整数0或1")
    if not (frame["y_up"].to_numpy() == (frame["target_return"] > 0).astype(int).to_numpy()).all():
        raise ValueError("y_up 与原单位净值涨跌目标不一致")
    for column in extra_numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        if np.isinf(frame[column]).any():
            raise ValueError(f"{column} 不能含无穷值")
    return frame.sort_values(["base_nav_date", "fund_code"]).reset_index(drop=True)


def make_folds(
    samples: pd.DataFrame,
    *,
    n_splits: int = 3,
    min_train_dates: int = 20,
    validation_dates: int | None = None,
    extra_numeric_columns: tuple[str, ...] = (),
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """复用现有日期分组与 purge 规则；传入集合全部为开发资料，不重做80/20。"""
    frame = validate_samples(samples, extra_numeric_columns=extra_numeric_columns)
    if type(n_splits) is not int or n_splits < 2:
        raise ValueError("n_splits 必须为不小于2的整数")
    if type(min_train_dates) is not int or min_train_dates < 1:
        raise ValueError("min_train_dates 必须为正整数")
    if validation_dates is not None and (type(validation_dates) is not int or validation_dates < 1):
        raise ValueError("validation_dates 必须为正整数或None")
    dates = np.sort(frame["base_nav_date"].unique())
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=1, test_size=validation_dates)
    folds = []
    for train_indices, validation_indices in splitter.split(dates):
        validation_start = pd.Timestamp(dates[validation_indices[0]])
        train = frame.loc[
            frame["base_nav_date"].isin(dates[train_indices])
            & (frame["target_nav_date"] < validation_start)
        ].copy()
        validation = frame.loc[frame["base_nav_date"].isin(dates[validation_indices])].copy()
        if train["base_nav_date"].nunique() < min_train_dates:
            raise ValueError("purge后训练日期不足")
        folds.append((train, validation))
    return folds


def _text_diagnostics(pipeline: Pipeline, validation: pd.DataFrame) -> dict:
    """记录训练词表、IDF身份和验证零向量；transform 不更新词表或IDF。"""
    vectorizer = pipeline.named_steps["features"].named_transformers_["text"]
    vocabulary = sorted((word, int(index)) for word, index in vectorizer.vocabulary_.items())
    idf = vectorizer.idf_.tolist()
    transformed = vectorizer.transform(validation[TEXT_COLUMN])
    return {
        "vocabulary_size": len(vocabulary),
        "vocabulary_sha256": sha256(
            json.dumps(vocabulary, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest(),
        "idf_sha256": sha256(
            json.dumps(idf, allow_nan=False, separators=(",", ":")).encode()
        ).hexdigest(),
        "zero_text_validation_rows": int(np.count_nonzero(transformed.getnnz(axis=1) == 0)),
        "training_document_unit": "fund/base_nav_date case row; shared daily text is repeated across funds, not independent source text",
    }


def evaluate_development(
    samples: pd.DataFrame,
    *,
    n_splits: int = 3,
    min_train_dates: int = 20,
    validation_dates: int | None = None,
    include_text: bool = True,
    extra_numeric_columns: tuple[str, ...] = (),
    estimator: str = "logistic",
    text_logistic_c: float = 1.0,
) -> dict:
    """只运行内存原型；失败保留已完成OOF且整体评分为None，不返回或保存模型。"""
    if type(include_text) is not bool or (include_text and extra_numeric_columns):
        raise ValueError("额外数值特征仅允许 include_text=False")
    _check_estimator(estimator, include_text)
    _check_text_c(text_logistic_c, include_text)
    frame = validate_samples(samples, extra_numeric_columns=extra_numeric_columns)
    folds = make_folds(
        frame,
        n_splits=n_splits,
        min_train_dates=min_train_dates,
        validation_dates=validation_dates,
        extra_numeric_columns=extra_numeric_columns,
    )
    input_columns = (
        experiment.PRICE_FEATURES
        + ([TEXT_COLUMN] if include_text else [])
        + list(extra_numeric_columns)
    )
    result = {
        "status": "running",
        "evaluation_mode": "development_only",
        "evaluation_role": "unfrozen_prototype_development",
        "usage_restriction": "prototype_not_validated_for_real_data",
        "promotion": "no_auto_promotion",
        "input_sha256": experiment._frame_hash(frame),
        "candidate": "price_plus_char_tfidf"
        if include_text
        else "price_plus_numeric"
        if extra_numeric_columns
        else "price_only",
        "extra_numeric_columns": list(extra_numeric_columns),
        "estimator": estimator,
        "classifier_parameters": deepcopy(experiment.TREE_PARAMETERS)
        if estimator == "hist_gradient_boosting"
        else {
            "C": float(text_logistic_c),
            "max_iter": 2000,
            "random_state": 0,
            "solver": "lbfgs",
            "l1_ratio": 0.0,
        },
        "text_parameters": deepcopy(TEXT_PARAMETERS) if include_text else None,
        "split": {
            "group_by": "base_nav_date",
            "gap": 1,
            "n_splits": n_splits,
            "validation_dates": validation_dates,
            "purge_rule": "train.target_nav_date < validation.first_base_nav_date",
            "new_holdout_created": False,
        },
        "folds": [],
        "oof_predictions": [],
        "validation_metrics": None,
        "references": None,
        "error": None,
    }
    completed_frames, predictions, baseline_predictions = [], [], []
    with threadpool_limits(limits=1):
        for fold_id, (train, validation) in enumerate(folds, 1):
            baseline = float(train.groupby("target_nav_date")["y_up"].mean().mean())
            record = {
                "fold_id": fold_id,
                "status": "running",
                "train": experiment._range(train),
                "validation": experiment._range(validation),
                "baseline_p_up": baseline,
                "metrics": None,
                "text_diagnostics": None,
                "error": None,
            }
            result["folds"].append(record)
            try:
                pipeline = build_pipeline(
                    include_text=include_text, estimator=estimator, text_logistic_c=text_logistic_c
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    pipeline.fit(train[input_columns], train["y_up"])
                    probabilities = prior.up_probability(pipeline, validation[input_columns])
                if include_text:
                    record["text_diagnostics"] = _text_diagnostics(pipeline, validation)
                record["metrics"] = experiment._metrics(
                    validation["y_up"], probabilities, validation["target_nav_date"]
                )
                cases = experiment._prediction_rows(
                    validation,
                    probabilities,
                    fold_id=fold_id,
                    training_range=record["train"],
                    baseline_p_up=baseline,
                )
            except Exception as error:
                failure = {
                    "fold_id": fold_id,
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "convergence_warning": isinstance(error, ConvergenceWarning),
                }
                record.update(status="failed", error=failure)
                result.update(
                    status="partial" if result["oof_predictions"] else "failed", error=failure
                )
                break
            record["status"] = "completed"
            result["oof_predictions"].extend(cases)
            completed_frames.append(validation)
            predictions.append(probabilities)
            baseline_predictions.append(np.full(len(validation), baseline))
        else:
            try:
                combined = pd.concat(completed_frames)
                result["validation_metrics"] = experiment._metrics(
                    combined["y_up"], np.concatenate(predictions), combined["target_nav_date"]
                )
                result["references"] = {
                    "training_up_frequency": experiment._metrics(
                        combined["y_up"],
                        np.concatenate(baseline_predictions),
                        combined["target_nav_date"],
                    ),
                    "constant_half": experiment._metrics(
                        combined["y_up"], np.full(len(combined), 0.5), combined["target_nav_date"]
                    ),
                }
                result["status"] = "completed"
            except Exception as error:
                result.update(
                    status="partial",
                    validation_metrics=None,
                    references=None,
                    error={
                        "stage": "aggregation",
                        "error_type": type(error).__name__,
                        "message": str(error),
                    },
                )
    try:
        return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as error:
        result.update(
            status="partial" if result["oof_predictions"] else "failed",
            validation_metrics=None,
            references=None,
            error={
                "stage": "serialization",
                "error_type": type(error).__name__,
                "message": str(error),
            },
        )
        for fold in result["folds"]:
            fold["metrics"] = None
            fold["text_diagnostics"] = None
        return result
