"""用基准净值日星期特征检验固定价格模型的增量效果。

features 只读取基准日与原价格列；pipeline 复用现有数值预处理和分类器，
以 sklearn ColumnTransformer/OneHotEncoder 加入星期，不实现训练器。
prepare 对齐旧逐日案例与归档净值，拒绝标签、基金、日期或行数变化；load
检查新冻结文件，不执行已过时的旧加载器。evaluate 复用原252日训练选择、
评分和日期块比较；逐日重算价格/频率参照，偏离旧结果即失败。
运行器使用已有独占锁、硬时限和失败记录；不覆盖历史记录、不调参、不导出模型。
输入仅限已有2026年前净值，输出为已见开发资料，不能解释为前向预测效果。
"""

import json
import tomllib
import warnings
from io import BytesIO
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
import run_daily_price_research as daily
import run_recent_prior_research as prior
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from fund_research import comparison, experiment
from fund_research.research_output import json_checked_evaluator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/weekday-price"
CONFIG = "config/weekday-price-research.toml"
CANDIDATE = "recent252_price_base_weekday"
PRICE = "daily_recent252_price"
PRIOR = "daily_recent252_prior"
KEYS = ["fund_code", "base_nav_date", "target_nav_date"]


def features(frame):
    result = frame[experiment.PRICE_FEATURES].copy()
    result["base_weekday"] = experiment._date_column(
        frame.base_nav_date, "base_nav_date"
    ).dt.dayofweek
    return result


def pipeline():
    original = experiment._pipeline()
    transform = ColumnTransformer(
        [
            ("price", original[:-1], experiment.PRICE_FEATURES),
            (
                "weekday",
                OneHotEncoder(categories=[list(range(7))], sparse_output=False),
                ["base_weekday"],
            ),
        ]
    )
    return Pipeline([("features", transform), ("classifier", original[-1])])


def prepare(history, original, source):
    prior.require(original["status"] == "completed", "原研究未完成")
    prior.require(original["evaluation_status"] == "development_reuse", "原研究范围改变")
    history = history.copy()
    history["nav_date"] = experiment._date_column(history.nav_date, "nav_date")
    prior.require(history.nav_date.lt("2026-01-01").all(), "禁止2026年净值")
    prior.require(set(history.fund_code) == set(source["fund_codes"]), "净值基金改变")
    samples = experiment.build_features(
        history.loc[history.nav_date.le(source["development_last_target_date"])]
    )
    cases = pd.DataFrame(original["development_predictions"])
    for name in KEYS[1:]:
        cases[name] = experiment._date_column(cases[name], name)
    prior.require(len(cases) == source["expected_cases"], "案例数改变")
    prior.require(cases.target_nav_date.nunique() == source["expected_target_dates"], "日期数改变")
    prior.require(
        cases.target_nav_date.max() <= pd.Timestamp(source["development_last_target_date"]),
        "日期越界",
    )
    prior.require(set(cases.fund_code) == set(source["fund_codes"]), "案例基金改变")
    prior.require(
        cases.groupby("target_nav_date").fund_code.nunique().eq(len(source["fund_codes"])).all(),
        "日期缺基金",
    )
    joined = cases.merge(
        samples,
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_rebuilt"),
        indicator=True,
    )
    prior.require(joined._merge.eq("both").all(), "旧案例缺少重建输入")
    prior.require(joined.y_up.eq(joined.y_up_rebuilt).all(), "标签改变")
    np.testing.assert_allclose(
        joined.target_return, joined.target_return_rebuilt, rtol=0, atol=1e-14
    )
    old_windows = {w["base_nav_date"]: w for w in original["windows"]}
    prior.require(
        len(old_windows) == len(original["windows"]) == source["expected_target_dates"],
        "旧窗口重复或缺失",
    )
    prior.require(
        set(old_windows) == set(cases.base_nav_date.dt.strftime("%Y-%m-%d")), "窗口日期不符"
    )
    return (
        samples,
        joined.drop(columns=["_merge", "y_up_rebuilt", "target_return_rebuilt"]),
        old_windows,
    )


def load():
    freeze = prior.strict_json((DATA / "run-freeze.json").read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    protocol = tomllib.loads(files[CONFIG].decode())
    source = protocol["source"]
    for kind in ["nav", "result"]:
        prior.require(freeze["files"][source[kind]] == source[kind + "_sha256"], "来源绑定改变")
    prior.require(protocol["candidate"]["name"] == CANDIDATE, "候选改变")
    prior.require(
        protocol["candidate"]["recent_target_dates"] == daily.fixed.WINDOW == 252, "窗口改变"
    )
    prior.require(protocol["candidate"]["categories"] == list(range(7)), "编码改变")
    original = prior.strict_json(files[source["result"]])
    history = pd.read_csv(BytesIO(files[source["nav"]]), dtype={"fund_code": str})
    return (*prepare(history, original, source), protocol), freeze


def evaluate(inputs, *, progress_path):
    samples, cases, old_windows, protocol = inputs
    completed, audit = [], []
    with (
        jsonlines.open(progress_path, mode="x", flush=True) as progress,
        threadpool_limits(limits=1),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", ConvergenceWarning)
        for day, rows in cases.groupby("base_nav_date", sort=True):
            _, train = daily.training_for_day(samples, day)
            window = experiment._range(train)
            prior.require(
                window == old_windows[str(day.date())]["recent"], "训练窗口与原研究不一致"
            )
            x_train, x_current = features(train), features(rows)
            candidate = pipeline().fit(x_train, train.y_up)
            baseline = experiment._pipeline().fit(train[experiment.PRICE_FEATURES], train.y_up)
            baseline_p = baseline.predict_proba(rows[experiment.PRICE_FEATURES])[:, 1]
            weights = 1 / train.groupby("target_nav_date").y_up.transform("size").to_numpy()
            frequency = DummyClassifier(strategy="prior").fit(
                np.zeros((len(train), 1)), train.y_up, sample_weight=weights
            )
            frequency_p = prior.up_probability(frequency, np.zeros((len(rows), 1)))
            tolerance = protocol["evaluation"]["baseline_reproduction_atol"]
            np.testing.assert_allclose(baseline_p, rows[PRICE], rtol=0, atol=tolerance)
            np.testing.assert_allclose(frequency_p, rows[PRIOR], rtol=0, atol=tolerance)
            frame = rows[
                KEYS + ["y_up", "target_return", "fold_id", PRICE, PRIOR, "constant_half"]
            ].copy()
            frame[CANDIDATE] = candidate.predict_proba(x_current)[:, 1]
            frame["base_weekday"] = x_current.base_weekday
            for field in KEYS[1:]:
                frame[field] = frame[field].dt.strftime("%Y-%m-%d")
            record = {
                "base_nav_date": str(day.date()),
                "train": window,
                "recent_target_dates": int(train.target_nav_date.nunique()),
                "baseline_max_difference": float(np.max(np.abs(baseline_p - rows[PRICE]))),
            }
            progress.write({"window": record, "predictions": frame.to_dict("records")})
            audit.append(record)
            completed.append(frame)
    scored = pd.concat(completed, ignore_index=True)
    names = [CANDIDATE, PRICE, PRIOR, "constant_half"]

    def metrics(frame):
        return {
            name: experiment._metrics(frame.y_up, frame[name].to_numpy(), frame.target_nav_date)
            for name in names
        }

    paired = scored[["fund_code", "target_nav_date", "y_up"]].assign(
        p_up=scored[CANDIDATE], baseline_p_up=scored[PRIOR]
    )
    params = {
        k: protocol["evaluation"][k] for k in ["block_size", "reps", "seed", "confidence_level"]
    }
    scores = metrics(scored)
    passed = all(scores[CANDIDATE]["brier_score"] < scores[n]["brier_score"] for n in names[1:])
    return {
        "status": "completed",
        "evaluation_mode": "development_only",
        "evaluation_status": "development_reuse",
        "protocol": protocol,
        "usage_restriction": "archival_research_only",
        "metrics": scores,
        "by_original_fold": {str(k): metrics(v) for k, v in scored.groupby("fold_id")},
        "by_fund": {k: metrics(v) for k, v in scored.groupby("fund_code")},
        "comparison_to_prior": comparison.compare_result(
            {"status": "completed", "test_predictions": paired.to_dict("records")}, **params
        ),
        "windows": audit,
        "development_predictions": scored.to_dict("records"),
        "models_fit": len(audit) * 3,
        "parameters_tuned": 0,
        "auto_adoption": False,
        "model_exported": False,
        "independent_validation": False,
        "decision": "eligible_for_future_validation_only"
        if passed
        else "reject_candidate_on_development_brier",
    }


if __name__ == "__main__":
    import run_attitude_research as runner

    result = runner.main(
        data_dir=DATA,
        loader=load,
        evaluator=json_checked_evaluator(
            lambda inputs: evaluate(inputs, progress_path=DATA / "progress.jsonl")
        ),
        task_name="base_weekday_price_development",
        max_seconds=300,
    )
    print(json.dumps({k: result[k] for k in ["metrics", "decision", "elapsed_seconds"]}))
