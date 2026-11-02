"""固定近期价格窗口的开发研究，复用原分折、模型、评分和独占运行器。

load_samples 校验运行清单后投影既有事件研究的原价格开发反馈，裁剪净值到开发截止，
再用 run_recent_prior_research.reconstruct_folds 核对所有案例、特征和标签边界。
recent_training 仅选训练折末尾252个目标日期，不在验证折内用新标签更新。
evaluate 比较扩展价格、近期价格和近期频率，使用已有 sklearn Pipeline 与
DummyClassifier；保留逐例概率、窗口身份和全部失败，不导出或晋升模型。
入口沿用 run_attitude_research 的120秒硬时限、文件锁和独占结果；不重跑已有结果，
不访问网络或LLM。旧开发资料已被查看，结果不是独立测试或真实前向成绩。
"""

import json
import tomllib
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import run_attitude_research as runner
import run_recent_prior_research as prior
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from fund_research import experiment

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/recent-price"
PROTOCOL = "config/recent-price-research.toml"
WINDOW = 252


def recent_training(train, validation):
    dates = np.sort(train.target_nav_date.unique())
    prior.require(len(dates) >= WINDOW, "训练折不足252个目标日期")
    prior.require(train.target_nav_date.max() < validation.base_nav_date.min(), "训练标签跨界")
    recent = train.loc[train.target_nav_date.isin(dates[-WINDOW:])].copy()
    prior.require(recent.y_up.nunique() == 2, "近期训练缺少涨／不涨类别")
    return recent


def load_samples():
    freeze = prior.strict_json((DATA / "run-freeze.json").read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    required = {
        PROTOCOL,
        str(Path(__file__).relative_to(ROOT)),
        "src/fund_research/experiment.py",
        "src/fund_research/feedback.py",
        "autoresearch/classic-261028-2237/run_recent_prior_research.py",
        "autoresearch/classic-261028-2237/run_attitude_research.py",
        "autoresearch/classic-261028-2237/run_text_baseline_research.py",
        "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
        "uv.lock",
    }
    prior.require(required <= files.keys(), "缺少代码或协议冻结")
    protocol = tomllib.loads(files[PROTOCOL].decode())
    prior.require(protocol["candidate"]["recent_target_dates"] == WINDOW, "窗口改变")
    prior.require(
        protocol["candidate"]["names"] == ["expanding_price", "recent252_price", "recent252_prior"],
        "候选改变",
    )
    for key in ("within_fold_updates", "window_search"):
        prior.require(protocol["candidate"][key] is False, "禁止窗口搜索或折内更新")
    for key in ("promote_automatically", "create_model_artifact", "test_predictions"):
        prior.require(protocol["evaluation"][key] is False, "研究边界改变")
    source = protocol["source"]
    prior.require(freeze["files"][source["nav"]] == source["nav_sha256"], "净值绑定改变")
    previous = prior.development_projection(prior.strict_json(files[source["previous_result"]]))
    previous["candidates"] = [c for c in previous["candidates"] if c["name"] == "price_only"]
    history = pd.read_csv(BytesIO(files[source["nav"]]), dtype={"fund_code": str})
    prior.require(history.nav_date.lt(source["reserved_from"]).all(), "不允许保留年份")
    history = history.loc[history.nav_date.le(source["development_last_target_date"])].copy()
    prior.require(set(history.fund_code) == set(source["fund_codes"]), "基金集合改变")
    folds = prior.reconstruct_folds(history, previous, protocol)
    for train, validation in folds:
        recent_training(train, validation)
    return (folds, previous, protocol), freeze


def evaluate(inputs):
    folds, previous, protocol = inputs
    all_cases, windows = [], []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for fold_id, (train, validation) in enumerate(folds, 1):
            recent = recent_training(train, validation)
            dates = [str(pd.Timestamp(d).date()) for d in sorted(recent.target_nav_date.unique())]
            windows.append(
                {"fold_id": fold_id, "range": experiment._range(recent), "target_dates": dates}
            )
            frame = validation[
                ["fund_code", "base_nav_date", "target_nav_date", "y_up", "target_return"]
            ].copy()
            frame["fold_id"] = fold_id
            for name, fit in [("expanding_price", train), ("recent252_price", recent)]:
                model = experiment._pipeline()
                model.fit(fit[experiment.PRICE_FEATURES], fit.y_up)
                frame[name] = model.predict_proba(validation[experiment.PRICE_FEATURES])[:, 1]
            weights = 1 / recent.groupby("target_nav_date").y_up.transform("size").to_numpy()
            prior_model = DummyClassifier(strategy="prior").fit(
                np.zeros((len(recent), 1)), recent.y_up, sample_weight=weights
            )
            frame["recent252_prior"] = prior.up_probability(
                prior_model, np.zeros((len(validation), 1))
            )
            frame["expanding_prior"] = previous["validation_folds"][fold_id - 1]["baseline_p_up"]
            frame["constant_half"] = 0.5
            all_cases.append(frame)
    cases = pd.concat(all_cases, ignore_index=True)
    old = previous["candidates"][0]["oof_predictions"]
    prior.require(
        np.allclose(cases.expanding_price, [r["p_up"] for r in old], rtol=0, atol=1e-12),
        "原价格概率未复现",
    )
    names = [*protocol["candidate"]["names"], "expanding_prior", "constant_half"]
    metrics = {
        name: experiment._metrics(cases.y_up, cases[name].to_numpy(), cases.target_nav_date)
        for name in names
    }
    by_fold = {
        str(fold): {
            name: experiment._metrics(rows.y_up, rows[name].to_numpy(), rows.target_nav_date)
            for name in names
        }
        for fold, rows in cases.groupby("fold_id")
    }
    for field in ("base_nav_date", "target_nav_date"):
        cases[field] = cases[field].dt.strftime("%Y-%m-%d")
    return {
        "status": "completed",
        "evaluation_status": "development_reuse",
        "evaluation_mode": "development_only",
        "usage_restriction": "archival_research_only",
        "protocol": protocol,
        "windows": windows,
        "metrics": metrics,
        "by_fold": by_fold,
        "development_predictions": cases.to_dict(orient="records"),
        "expanding_probabilities_reproduced": True,
        "model_exported": False,
        "auto_adoption": False,
    }


if __name__ == "__main__":
    result = runner.main(
        data_dir=DATA,
        loader=load_samples,
        evaluator=evaluate,
        task_name="recent_price_window_development",
        max_seconds=120,
    )
    print(json.dumps(result["metrics"], ensure_ascii=False))
