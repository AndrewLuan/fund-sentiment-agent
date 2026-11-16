"""在隔离开发折上评价已认证交易案例的候选模型。

evaluate_trade_candidates 接收由 trade_cases 构建的案例，内部调用
prepare_trade_learning 生成时间、共享来源和持仓区间隔离折；只从预测概率、预测
所引证据正文构造特征，保留重复原文。每折分别拟合 experiment._pipeline 的数值
逻辑回归、attitude.build_candidate 的字符模型和按目标日等权拟合的 sklearn 频率基线；输出逐案例
折外概率、日期等权指标、输入与切分哈希及失败原因。模型失败和无数据明确保留，
不写文件、不选择策略、不使用零收益或未知标签，也不代表独立测试。
调用者负责提供经过 trade_cases 认证的输入；本模块不重新读取账户或认证账本。
"""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from .attitude import build_candidate
from .experiment import _metrics, _pipeline
from .trade_learning import prepare_trade_learning


def evaluate_trade_candidates(case_output, *, n_splits=2, min_train_samples=4):
    """按内部生成的开发折返回候选和同案例频率基线的折外评价。"""
    prepared = prepare_trade_learning(
        case_output, n_splits=n_splits, min_train_samples=min_train_samples
    )
    samples = prepared["samples"]
    results = {
        name: {"folds": [], "oof": []} for name in ("numeric_logistic", "char_tfidf_logistic")
    }
    baseline = {"folds": [], "oof": [], "training_weighting": "equal_target_dates"}
    for fold in prepared["folds"]:
        train, validation = fold["train_indices"], fold["validation_indices"]
        fold_id = fold["fold"]
        if not fold["usable"] or not validation:
            reason = "unusable_training_fold" if not fold["usable"] else "empty_validation_fold"
            baseline["folds"].append(dict(fold=fold_id, status="failed", reason=reason))
            for result in results.values():
                result["folds"].append(dict(fold=fold_id, status="failed", reason=reason))
            continue
        y_train = np.asarray([samples[i]["label"] for i in train], dtype=int)
        try:
            model = DummyClassifier(strategy="prior")
            date_counts = Counter(samples[i]["target_nav_date"] for i in train)
            weights = np.asarray([1.0 / date_counts[samples[i]["target_nav_date"]] for i in train])
            model.fit(np.zeros((len(train), 1)), y_train, sample_weight=weights)
            baseline_probs = model.predict_proba(np.zeros((len(validation), 1)))[
                :, list(model.classes_).index(1)
            ]
            if not np.isfinite(baseline_probs).all():
                raise ValueError("nonfinite baseline probabilities")
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            baseline["folds"].append(dict(fold=fold_id, status="failed", reason=reason))
            for result in results.values():
                result["folds"].append(
                    dict(fold=fold_id, status="failed", reason="baseline_failed: " + reason)
                )
            continue

        def row(i, probability, base):
            item = samples[i]
            return dict(
                fold=fold_id,
                account_id=item["account_id"],
                buy_order_id=item["buy_order_id"],
                fund_code=item["fund_code"],
                target_nav_date=item["target_nav_date"],
                label=item["label"],
                probability=float(probability),
                baseline_probability=float(base),
            )

        baseline["oof"].extend(
            row(i, p, p) for i, p in zip(validation, baseline_probs, strict=True)
        )
        baseline["folds"].append(
            dict(
                fold=fold_id,
                status="ok",
                n_train=len(train),
                n_validation=len(validation),
                training_weighting="equal_target_dates",
            )
        )
        for name, result in results.items():
            try:
                if name == "numeric_logistic":
                    candidate = _pipeline("logistic")
                    training = pd.DataFrame(
                        {"p_up": [samples[i]["features"]["p_up"] for i in train]}
                    )
                    testing = pd.DataFrame(
                        {"p_up": [samples[i]["features"]["p_up"] for i in validation]}
                    )
                else:
                    candidate = build_candidate("char_tfidf_logistic")

                    def text(i):
                        return "\n".join(e["content"] for e in samples[i]["features"]["evidence"])

                    training, testing = [text(i) for i in train], [text(i) for i in validation]
                candidate.fit(training, y_train)
                probabilities = candidate.predict_proba(testing)[
                    :, list(candidate.classes_).index(1)
                ]
                if (
                    len(probabilities) != len(validation)
                    or not np.isfinite(probabilities).all()
                    or np.any((probabilities < 0) | (probabilities > 1))
                ):
                    raise ValueError("invalid candidate probabilities")
                result["oof"].extend(
                    row(i, p, b)
                    for i, p, b in zip(validation, probabilities, baseline_probs, strict=True)
                )
                result["folds"].append(
                    dict(
                        fold=fold_id, status="ok", n_train=len(train), n_validation=len(validation)
                    )
                )
            except Exception as exc:
                result["folds"].append(
                    dict(fold=fold_id, status="failed", reason=f"{type(exc).__name__}: {exc}")
                )

    def summarize(result):
        rows = result["oof"]
        failed = any(item["status"] != "ok" for item in result["folds"])
        result["status"] = "no_result" if not rows else "partial" if failed else "ok"
        if rows:
            labels = pd.Series([r["label"] for r in rows])
            dates = pd.Series([r["target_nav_date"] for r in rows])
            result["metrics"] = _metrics(
                labels, np.asarray([r["probability"] for r in rows]), dates
            )
            result["paired_baseline_metrics"] = _metrics(
                labels, np.asarray([r["baseline_probability"] for r in rows]), dates
            )
        else:
            result["metrics"] = None
            result["paired_baseline_metrics"] = None

    summarize(baseline)
    for result in results.values():
        summarize(result)
    return dict(
        evaluation_mode="development_only",
        input_sha256=prepared["input_sha256"],
        split_sha256=prepared["split_sha256"],
        preparation_status=prepared["status"],
        preparation_reasons=prepared["reasons"],
        excluded=prepared["excluded"],
        groups=prepared["groups"],
        folds=prepared["folds"],
        baseline=baseline,
        candidates=results,
    )
