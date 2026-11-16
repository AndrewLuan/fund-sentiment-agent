"""在内存中拟合开发阶段的交易净盈利候选。

fit_candidate 重建 trade_learning 的案例投影与时间隔离折，校验显式训练截止，
复用 trade_training 使用的 sklearn 数值或文本构造器及相同特征顺序。返回内存
模型和可序列化训练清单；调用方负责认证案例归档、选择结果及其最新状态。
本模块不写文件、不序列化模型、不执行未来推理，也不推广交易策略。
"""

import hashlib
import json

import pandas as pd

from .attitude import build_candidate
from .experiment import _pipeline
from .paper import _instant
from .trade_learning import prepare_trade_learning


def fit_candidate(case_output, *, candidate, cutoff, n_splits=2, min_train_samples=4):
    """以截止前可用的已完成正负标签拟合，并返回模型和开发清单。"""
    if candidate not in ("numeric_logistic", "char_tfidf_logistic"):
        raise ValueError("unsupported candidate")
    instant = _instant(cutoff)
    if _instant(case_output["generated_at"]) > instant:
        raise ValueError("case input generated after training cutoff")
    prepared = prepare_trade_learning(
        case_output, n_splits=n_splits, min_train_samples=min_train_samples
    )
    if prepared["status"] != "ready":
        raise ValueError("insufficient development data")
    samples = prepared["samples"]
    if any(
        _instant(row["label_available_at"]) > instant
        or _instant(row["information_cutoff"]) > instant
        for row in samples
    ):
        raise ValueError("training data unavailable at cutoff")
    labels = [row["label"] for row in samples]
    if set(labels) != {0, 1}:
        raise ValueError("training requires both classes")
    if candidate == "numeric_logistic":
        model = _pipeline("logistic")
        features = pd.DataFrame({"p_up": [row["features"]["p_up"] for row in samples]})
    else:
        model = build_candidate("char_tfidf_logistic")
        features = [
            "\n".join(item["content"] for item in row["features"]["evidence"]) for row in samples
        ]
    model.fit(features, labels)
    classes = [int(value) for value in model.classes_]
    if classes != [0, 1]:
        raise ValueError("unexpected model classes")
    rows = [
        dict(
            account_id=row["account_id"],
            buy_order_id=row["buy_order_id"],
            target_nav_date=row["target_nav_date"],
            label=row["label"],
            label_available_at=row["label_available_at"],
        )
        for row in samples
    ]
    feature_json = features.to_dict(orient="list") if candidate == "numeric_logistic" else features
    feature_sha = hashlib.sha256(
        json.dumps(
            feature_json, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    manifest = dict(
        evaluation_mode="development_only",
        status="provisional",
        candidate=candidate,
        cutoff=instant.isoformat(),
        input_sha256=prepared["input_sha256"],
        split_sha256=prepared["split_sha256"],
        feature_sha256=feature_sha,
        target="positive_final_net_profit_among_completed_nonzero_cases",
        classes=classes,
        cases=rows,
        excluded=prepared["excluded"],
    )
    return model, manifest
