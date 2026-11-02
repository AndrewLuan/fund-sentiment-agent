"""按日更新价格模型的固定开发研究；不实现新的训练器或调度服务。

load_samples 复用 recent-price 的冻结加载和原开发案例核验，另绑定本轮协议与代码。
training_for_day 按目标日期严格早于预测基础日选择扩展训练集，再复用252日选择器。
evaluate 每个已有评价日重建原 sklearn Pipeline，参照使用 DummyClassifier 和日期
等权频率。仅早期已结束标签可用于后续训练，预处理随每次训练拟合；不调参或导出模型。
运行外壳复用 run_attitude_research 的独占文件锁和300秒硬时限。可选进度文件以独占
jsonlines 记录完整完成的日期，失败时保留此前行；不从部分结果恢复或自动重试。
输出是已见历史开发资料的顺序演练，不是独立验证折或真实前向成绩；不联网或调用LLM。
"""

import json
import tomllib
import warnings
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
import run_attitude_research as runner
import run_recent_price_research as fixed
import run_recent_prior_research as prior
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from fund_research import experiment

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/daily-price"
PROTOCOL = "config/daily-price-research.toml"
NAMES = [
    "daily_expanding_price",
    "daily_recent252_price",
    "daily_recent252_prior",
    "daily_expanding_prior",
    "constant_half",
]


def training_for_day(samples, day):
    train = samples.loc[samples.target_nav_date.lt(day)].copy()
    recent = fixed.recent_training(train, pd.DataFrame({"base_nav_date": [day]}))
    return train, recent


def load_samples():
    freeze = prior.strict_json((DATA / "run-freeze.json").read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    required = {
        PROTOCOL,
        str(Path(__file__).relative_to(ROOT)),
        "data/research/recent-price/run-freeze.json",
        "data/research/recent-price/fit-result.json",
    }
    prior.require(required <= files.keys(), "缺少本轮代码或原实验绑定")
    old_freeze = prior.strict_json(files["data/research/recent-price/run-freeze.json"])
    prior.require(
        all(freeze["files"].get(k) == v for k, v in old_freeze["files"].items()),
        "原实验绑定缺失或改变",
    )
    protocol = tomllib.loads(files[PROTOCOL].decode())
    prior.require(protocol["candidate"]["names"] == NAMES[:3], "候选改变")
    prior.require(protocol["candidate"]["recent_target_dates"] == 252, "窗口改变")
    prior.require(
        protocol["candidate"]["update_cadence"] == "each_existing_evaluation_base_date",
        "更新频率改变",
    )
    prior.require(
        protocol["candidate"]["label_available_rule"]
        == "training.target_nav_date < prediction.base_nav_date",
        "标签截止改变",
    )
    prior.require(protocol["candidate"]["features"] == experiment.PRICE_FEATURES, "输入特征改变")
    for name in ["window_search", "hyperparameter_search"]:
        prior.require(protocol["candidate"][name] is False, "禁止搜索参数")
    for name in ["promote_automatically", "create_model_artifact", "test_predictions"]:
        prior.require(protocol["evaluation"][name] is False, "研究用途改变")
    prior.require(protocol["evaluation"]["max_seconds"] == 300, "预算改变")
    (folds, _, old_protocol), _ = fixed.load_samples()
    previous = prior.strict_json(files["data/research/recent-price/fit-result.json"])
    history = pd.read_csv(BytesIO(files[old_protocol["source"]["nav"]]), dtype={"fund_code": str})
    prior.require(history.nav_date.lt(protocol["source"]["reserved_from"]).all(), "净值含保留年份")
    history = history.loc[
        history.nav_date.le(protocol["source"]["development_last_target_date"])
    ].copy()
    prior.require(set(history.fund_code) == set(protocol["source"]["fund_codes"]), "基金集合改变")
    samples = experiment.build_features(history)
    cases = pd.concat([v.assign(fold_id=i) for i, (_, v) in enumerate(folds, 1)], ignore_index=True)
    prior.require(len(cases) == protocol["source"]["expected_cases"] == 6408, "案例数改变")
    prior.require(
        cases.target_nav_date.nunique() == protocol["source"]["expected_target_dates"] == 1602,
        "日期数改变",
    )
    return (samples, cases, previous, protocol), freeze


def evaluate(inputs, *, progress_path=None):
    samples, cases, previous, protocol = inputs
    completed, windows = [], []
    context = (
        jsonlines.open(progress_path, mode="x", flush=True) if progress_path else nullcontext()
    )
    with context as progress, threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for day, rows in cases.groupby("base_nav_date", sort=True):
            train, recent = training_for_day(samples, day)
            frame = rows[
                [
                    "fund_code",
                    "base_nav_date",
                    "target_nav_date",
                    "y_up",
                    "target_return",
                    "fold_id",
                ]
            ].copy()
            for name, fit in [(NAMES[0], train), (NAMES[1], recent)]:
                model = experiment._pipeline()
                model.fit(fit[experiment.PRICE_FEATURES], fit.y_up)
                frame[name] = model.predict_proba(rows[experiment.PRICE_FEATURES])[:, 1]
            weights = 1 / recent.groupby("target_nav_date").y_up.transform("size").to_numpy()
            model = DummyClassifier(strategy="prior").fit(
                np.zeros((len(recent), 1)), recent.y_up, sample_weight=weights
            )
            frame[NAMES[2]] = prior.up_probability(model, np.zeros((len(rows), 1)))
            frame[NAMES[3]] = float(train.groupby("target_nav_date").y_up.mean().mean())
            frame[NAMES[4]] = 0.5
            window = {
                "base_nav_date": str(day.date()),
                "expanding": experiment._range(train),
                "recent": experiment._range(recent),
                "recent_target_dates": int(recent.target_nav_date.nunique()),
            }
            windows.append(window)
            completed.append(frame)
            if progress:
                serial = frame.copy()
                for field in ["base_nav_date", "target_nav_date"]:
                    serial[field] = serial[field].dt.strftime("%Y-%m-%d")
                progress.write({"window": window, "predictions": serial.to_dict(orient="records")})
    frame = pd.concat(completed, ignore_index=True)
    metrics = {
        name: experiment._metrics(frame.y_up, frame[name].to_numpy(), frame.target_nav_date)
        for name in NAMES
    }
    by_fold = {
        str(fold): {
            name: experiment._metrics(rows.y_up, rows[name].to_numpy(), rows.target_nav_date)
            for name in NAMES
        }
        for fold, rows in frame.groupby("fold_id")
    }
    for field in ["base_nav_date", "target_nav_date"]:
        frame[field] = frame[field].dt.strftime("%Y-%m-%d")
    return {
        "status": "completed",
        "evaluation_status": "development_reuse",
        "evaluation_mode": "development_only",
        "usage_restriction": "archival_research_only",
        "protocol": protocol,
        "metrics": metrics,
        "by_fold": by_fold,
        "windows": windows,
        "development_predictions": frame.to_dict(orient="records"),
        "fixed_fold_references": previous["metrics"],
        "model_exported": False,
        "auto_adoption": False,
        "feedback_role": "sequential_development_with_prior_labels_only_not_independent_oof",
    }


if __name__ == "__main__":
    result = runner.main(
        data_dir=DATA,
        loader=load_samples,
        evaluator=lambda inputs: evaluate(inputs, progress_path=DATA / "daily-progress.jsonl"),
        task_name="daily_price_update_development",
        max_seconds=300,
    )
    print(json.dumps(result["metrics"], ensure_ascii=False))
