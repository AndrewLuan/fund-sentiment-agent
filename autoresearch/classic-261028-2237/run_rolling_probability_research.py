"""用已保存的逐日价格概率及此前结果研究滚动概率修正。

load 核对源码、协议与旧结果哈希，并沿用 comparison 的案例检查；不读取净值。
windows 按基础日期选择严格更早结束的最近252个完整目标日期，预热不足时跳过。
predict_window 复用 scipy.logit 与 sklearn LogisticRegression，只拟合两个参数；
同窗口的 DummyClassifier 提供频率对照，单类别时也用该包处理，不手写训练器。
evaluate 留存每次训练截止、系数、输入案例及概率，复用 experiment._metrics 和
comparison 的日期块比较。main 复用独占运行器与 JSON 检查，失败不重试或覆盖。
所有日期均为已见开发资料；旧预测的历史可用性是假设，不能称为独立验证。
本脚本不调整采集样本、不调用模型API、不导出或自动采用模型、不启用日程。
"""

import json
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import run_recent_prior_research as prior
from scipy.special import logit
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from fund_research import comparison, experiment
from fund_research.research_output import json_checked_evaluator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/rolling-probability"
CONFIG = "config/rolling-probability-research.toml"
CANDIDATE = "rolling252_logistic_probability"
REFERENCE = "matched252_prediction_prior"
INPUT = "daily_recent252_price"


def load():
    freeze = prior.strict_json((DATA / "run-freeze.json").read_bytes())
    files = {name: prior.checked_bytes(ROOT / name, h) for name, h in freeze["files"].items()}
    protocol = tomllib.loads(files[CONFIG].decode())
    source = protocol["source"]
    prior.require(freeze["files"][source["result"]] == source["sha256"], "原结果绑定改变")
    original = prior.strict_json(files[source["result"]])
    prior.require(
        original["status"] == "completed" and original["evaluation_status"] == "development_reuse",
        "原结果状态不符",
    )
    frame = pd.DataFrame(original["development_predictions"])
    paired = frame[["fund_code", "target_nav_date", "y_up"]].assign(
        p_up=frame[INPUT], baseline_p_up=frame.daily_recent252_prior
    )
    comparison._paired_frame({"status": "completed", "test_predictions": paired.to_dict("records")})
    prior.require(len(frame) == source["expected_cases"], "案例数量改变")
    prior.require(frame.target_nav_date.nunique() == source["expected_target_dates"], "日期数改变")
    prior.require(set(frame.fund_code) == set(source["fund_codes"]), "基金集合改变")
    prior.require(frame.groupby("target_nav_date").fund_code.nunique().eq(4).all(), "日期缺基金")
    prior.require(
        frame.groupby("target_nav_date").base_nav_date.nunique().eq(1).all(), "基础日不齐"
    )
    prior.require(
        frame.groupby("base_nav_date").target_nav_date.nunique().eq(1).all(), "目标日不齐"
    )
    prior.require(frame.base_nav_date.lt(frame.target_nav_date).all(), "基础日期错误")
    prior.require(frame.target_nav_date.max() < "2026-01-01", "禁止2026年结果")
    prior.require(frame.constant_half.eq(0.5).all(), "常数参照改变")
    old_windows = {w["base_nav_date"]: w for w in original["windows"]}
    prior.require(set(old_windows) == set(frame.base_nav_date), "原窗口缺失")
    for day, window in old_windows.items():
        prior.require(window["recent"]["last_target_date"] < day, "原价格训练越过截止")
    return (frame, protocol), freeze


def windows(frame, recent_target_dates):
    """只用日期选择，不依据结果筛选；基础日当天的结束标签也排除。"""
    dates = np.sort(frame.target_nav_date.unique())
    for day, current in frame.groupby("base_nav_date", sort=True):
        eligible = dates[dates < day]
        if len(eligible) < recent_target_dates:
            continue
        selected = eligible[-recent_target_dates:]
        train = frame.loc[frame.target_nav_date.isin(selected)].copy()
        yield day, train, current.copy()


def predict_window(train, current, settings):
    """当前或未来标签不参与拟合；返回候选/频率概率与拟合参数供核验。"""
    weights = 1 / train.groupby("target_nav_date").target_nav_date.transform("size").to_numpy()
    epsilon = settings["clip_epsilon"]
    x_train = logit(np.clip(train[[INPUT]].to_numpy(), epsilon, 1 - epsilon))
    x_current = logit(np.clip(current[[INPUT]].to_numpy(), epsilon, 1 - epsilon))
    baseline = DummyClassifier(strategy="prior").fit(x_train, train.y_up, sample_weight=weights)
    if len(baseline.classes_) == 1:
        model = baseline
        coefficients = {"single_class_fallback": True, "slope": None, "intercept": None}
    else:
        model = LogisticRegression(
            C=settings["C"],
            solver=settings["solver"],
            max_iter=settings["max_iter"],
            random_state=settings["random_state"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x_train, train.y_up, sample_weight=weights)
        coefficients = {
            "single_class_fallback": False,
            "slope": float(model.coef_[0, 0]),
            "intercept": float(model.intercept_[0]),
        }

    def positive(estimator):
        if 1 not in estimator.classes_:
            return np.zeros(len(current))
        index = list(estimator.classes_).index(1)
        return estimator.predict_proba(x_current)[:, index]

    return positive(model), positive(baseline), coefficients


def evaluate(inputs):
    frame, protocol = inputs
    output, audit = [], []
    for day, train, current in windows(frame, protocol["candidate"]["recent_target_dates"]):
        p, baseline, coefficients = predict_window(train, current, protocol["candidate"])
        current[CANDIDATE], current[REFERENCE] = p, baseline
        output.append(current)
        audit.append(
            {
                "base_nav_date": day,
                "last_target_date": train.target_nav_date.max(),
                "first_target_date": train.target_nav_date.min(),
                "train_rows": len(train),
                "train_dates": int(train.target_nav_date.nunique()),
                **coefficients,
            }
        )
    prior.require(bool(output), "预热后没有可评分日期")
    scored = pd.concat(output, ignore_index=True)
    names = [CANDIDATE, REFERENCE, *protocol["evaluation"]["other_references"]]

    def metrics(rows):
        return {
            n: experiment._metrics(rows.y_up, rows[n].to_numpy(), rows.target_nav_date)
            for n in names
        }

    paired = scored[["fund_code", "target_nav_date", "y_up"]].assign(
        p_up=scored[CANDIDATE], baseline_p_up=scored[REFERENCE]
    )
    params = {
        k: protocol["evaluation"][k] for k in ["block_size", "reps", "seed", "confidence_level"]
    }
    compared = comparison.compare_result(
        {"status": "completed", "test_predictions": paired.to_dict("records")}, **params
    )
    return {
        "status": "completed",
        "evaluation_mode": "development_only",
        "evaluation_status": "development_reuse",
        "protocol": protocol,
        "usage_restriction": "archival_research_only",
        "metrics": metrics(scored),
        "by_original_fold": {str(k): metrics(v) for k, v in scored.groupby("fold_id")},
        "by_fund": {k: metrics(v) for k, v in scored.groupby("fund_code")},
        "comparison_to_prior": compared,
        "windows": audit,
        "development_predictions": scored.to_dict("records"),
        "source_cases": len(frame),
        "warmup_cases": len(frame) - len(scored),
        "models_fit": sum(not x["single_class_fallback"] for x in audit),
        "frequency_models_fit": len(audit),
        "parameters_tuned": 0,
        "auto_adoption": False,
        "model_exported": False,
        "independent_validation": False,
        "note": "Sequential logistic postprocessing of already exposed predictions; no new NAV, text or live validation. Each input probability was fit using prior labels; method chosen now. Brier is not calibration alone.",
    }


if __name__ == "__main__":
    import run_attitude_research as runner

    result = runner.main(
        data_dir=DATA,
        loader=load,
        evaluator=json_checked_evaluator(evaluate),
        task_name="rolling_saved_probability_logistic",
        max_seconds=120,
    )
    print(json.dumps({k: result[k] for k in ["metrics", "comparison_to_prior", "models_fit"]}))
