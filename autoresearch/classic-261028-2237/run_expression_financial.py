"""固定投资表达特征的档案收益研究，复用分类器、价格样本和数值评估器。

load_common 校验协议、来源及代码哈希和当前归档判断。prepare 只加载既定训练
标签与截止后的main原文，复用 expression_features 生成日频数值，不读净值。
build_samples 复用 experiment.build_features，与有来源的日频记录精确内连接，
保留四基金共有日期；检查可用时间和分类训练截止，不补舆情空白日。
load_financial 重建冻结样本和两折哈希。evaluate_financial 将三组固定数值列交给
原 text_baseline.evaluate_development；保留完整或部分OOF，不另写训练与评分。
prepare/main 均用 run_attitude_research.main 的独占记录、文件锁、时限和失败保存，
分别使用新目录，特征结果须先冻结再拟合收益模型。无网络、LLM、正式预测或导出。
"""

import tomllib
from pathlib import Path

import pandas as pd
import run_attitude_research as runner
import run_recent_prior_research as prior
import text_baseline as baseline
from pydantic import TypeAdapter

from fund_research import experiment, expression_features

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "config/expression-financial-protocol.toml"
CANDIDATES = {
    "price_only": (),
    "price_plus_activity": ("expression_log_posts",),
    "price_plus_activity_and_expression": (
        "expression_log_posts",
        "expression_probability_mean",
    ),
}
COLUMNS = CANDIDATES["price_plus_activity_and_expression"]
FOLDS = dict(n_splits=2, min_train_dates=120, validation_dates=60)


def load_common(data, stage):
    data = Path(data).resolve()
    freeze = prior.strict_json((data / "run-freeze.json").read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, value) for name, value in freeze["files"].items()
    }
    required = {
        PROTOCOL,
        str(Path(__file__).resolve().relative_to(ROOT)),
        "src/fund_research/expression_features.py",
        "src/fund_research/attitude.py",
        "src/fund_research/expression.py",
        "src/fund_research/forum_archive.py",
        "src/fund_research/experiment.py",
        "autoresearch/classic-261028-2237/text_baseline.py",
        "autoresearch/classic-261028-2237/run_attitude_research.py",
        "autoresearch/classic-261028-2237/run_recent_prior_research.py",
        "autoresearch/classic-261028-2237/run_text_baseline_research.py",
        "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
    }
    prior.require(required <= files.keys() and freeze["stage"] == stage, "冻结阶段或代码缺失")
    protocol = tomllib.loads(files[PROTOCOL].decode())
    prior.require(protocol["evaluation"]["folds"] == FOLDS, "固定日期折改变")
    prior.require(
        protocol["evaluation"]["candidates"] == {n: list(c) for n, c in CANDIDATES.items()},
        "候选列改变",
    )
    source = protocol["source"]
    for key in ("training", "events", "assessment"):
        prior.require(
            source[key] in files and freeze["files"][source[key]] == source[key + "_sha256"],
            "来源绑定改变",
        )
    assessment = prior.strict_json(files[source["assessment"]])
    prior.require(assessment["temporal_integrity"]["status"] == "unverified", "归档时间判断改变")
    return freeze, protocol, files


def prepare(data):
    def load():
        freeze, protocol, files = load_common(data, "features")
        source = protocol["source"]
        train = pd.DataFrame(
            TypeAdapter(list[dict]).validate_json(files[source["training"]], strict=True)
        )
        events = pd.read_json(ROOT / source["events"], lines=True, convert_dates=False)
        events["assumed_source_available_at"] = pd.to_datetime(
            events.assumed_source_available_at, utc=True
        )
        dates = events.assumed_source_available_at.dt.tz_convert("Asia/Shanghai").dt.strftime(
            "%Y-%m-%d"
        )
        events = events.loc[events.part.eq("main") & dates.gt(source["last_training_date"])].copy()
        prior.require(
            train.source_date.max() == source["last_training_date"]
            and len(events) == source["post_cutoff_main_rows"],
            "分类日期或范围改变",
        )
        return (train, events), freeze

    return runner.main(
        data_dir=data,
        loader=load,
        evaluator=lambda pair: expression_features.prepare_daily(*pair),
        task_name="archival_expression_features",
    )


def build_samples(nav, daily, protocol):
    cohort = protocol["cohort"]
    dates = experiment._date_column(nav.nav_date, "nav_date")
    prior.require(dates.lt(cohort["reserved_from"]).all(), "含保留年份净值")
    nav = nav.loc[dates.le(cohort["last_target_date"]) & nav.fund_code.isin(cohort["fund_codes"])]
    prices = experiment.build_features(nav)
    daily = daily.copy()
    daily["base_nav_date"] = pd.to_datetime(daily.base_nav_date)
    dates = pd.to_datetime(daily.source_date)
    prior.require(
        dates.gt(protocol["source"]["last_training_date"]).all(), "日频来源越过分类训练边界"
    )
    prior.require(daily.base_nav_date.eq(dates + pd.Timedelta(days=1)).all(), "不是来源次自然日")
    available = pd.to_datetime(daily.assumed_available_at, utc=True)
    cutoff = (daily.base_nav_date + pd.Timedelta(hours=23)).dt.tz_localize("Asia/Shanghai")
    prior.require(available.le(cutoff).all(), "特征晚于截止")
    prior.require(daily.event_count.gt(0).all(), "无来源日期不能填零")
    joined = prices.merge(daily, on="base_nav_date", how="inner", validate="many_to_one")
    complete = (
        joined.groupby("base_nav_date").fund_code.transform("nunique").eq(len(cohort["fund_codes"]))
    )
    return baseline.validate_samples(joined.loc[complete], extra_numeric_columns=COLUMNS)


def load_financial(data):
    freeze, protocol, files = load_common(data, "financial")
    cohort = protocol["cohort"]
    prefix = str(Path(data).resolve().relative_to(ROOT))
    needed = {cohort["nav"], freeze["features_result"], f"{prefix}/preflight.json"}
    prior.require(needed <= files.keys(), "缺少特征、净值或预检冻结")
    prior.require(freeze["files"][cohort["nav"]] == cohort["nav_sha256"], "净值身份改变")
    prepared = prior.strict_json(files[freeze["features_result"]])
    prior.require(
        prepared["status"] == "completed" and prepared["method_id"] == freeze["features_method_id"],
        "特征准备未完成或方法不符",
    )
    samples = build_samples(
        pd.read_csv(ROOT / cohort["nav"], dtype={"fund_code": str}),
        pd.DataFrame(prepared["daily"]),
        protocol,
    )
    preflight = prior.strict_json(files[f"{prefix}/preflight.json"])
    prior.require(experiment._frame_hash(samples) == preflight["samples_sha256"], "收益样本改变")
    folds = baseline.make_folds(samples, **FOLDS, extra_numeric_columns=COLUMNS)
    actual = [
        {"train_sha256": experiment._frame_hash(t), "validation_sha256": experiment._frame_hash(v)}
        for t, v in folds
    ]
    prior.require(actual == preflight["folds"], "收益折身份改变")
    return samples, freeze


def evaluate_financial(samples):
    result = dict(
        status="running",
        task="expression_feature_financial_development",
        evaluation_status="development_reuse",
        evaluation_mode="development_only",
        source_chronology="unverified_archive_assumption",
        auto_adoption=False,
        model_exported=False,
        heldout_scored=False,
        candidates=[],
    )
    for name, columns in CANDIDATES.items():
        try:
            output = baseline.evaluate_development(
                samples, **FOLDS, include_text=False, extra_numeric_columns=columns
            )
            output["name"] = name
            result["candidates"].append(output)
            if output["status"] != "completed":
                result["status"] = "failed"
                return result
        except Exception as error:
            result.update(
                status="failed", error={"type": type(error).__name__, "message": str(error)}
            )
            return result
    identities = [
        [
            (r["fund_code"], r["base_nav_date"], r["target_nav_date"], r["y_up"], r["fold_id"])
            for r in c["oof_predictions"]
        ]
        for c in result["candidates"]
    ]
    if not all(x == identities[0] for x in identities):
        result.update(status="failed", error="候选案例身份不一致")
    else:
        result["status"] = "completed"
    return result


def main(data):
    return runner.main(
        data_dir=data,
        loader=lambda: load_financial(data),
        evaluator=evaluate_financial,
        task_name="expression_feature_financial_development",
    )
