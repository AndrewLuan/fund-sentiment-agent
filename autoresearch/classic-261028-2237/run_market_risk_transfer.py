"""广义风险跨社区研究的冻结交接，计算与执行均复用现有入口。

load_samples 通过 checked_bytes 核对代码、显式协议、原样本/标注和预检；_frame
只做两种既有记录Schema的字段投影，绑定逐条ID、日期、标签和正文哈希。参数与
集合身份改变在 fit-started 前拒绝。main 调用原独占运行器及 market_risk，保留
文件锁、1200秒硬时限和失败，不重选样本、调整阈值、重跑或导出模型。
_training_frame 可按协议拼接多个已冻结批次，核对各批和总行数、确定标签数、
主题交叉与最终日期；不去除重复原文。protocol_path 缺省仍使用原单批协议。
ROOT/DATA/PROTOCOL 定位唯一checkout与本次忽略目录；无网络、净值输入或LLM。
candidate_set须同时由调用参数与冻结协议声明；可比较原逻辑回归和balanced候选，
不读取评价标签来决定权重，也不改变旧协议的固定候选默认行为。
"""

import json
import tomllib
from hashlib import sha256
from pathlib import Path

import pandas as pd
import run_attitude_research as runner
import run_recent_prior_research as prior
from pydantic import TypeAdapter

from fund_research import attitude, market_risk

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/market-risk-transfer"
PROTOCOL = "config/market-risk-transfer-protocol.toml"
CODE_FILES = {
    "src/fund_research/market_risk.py",
    "src/fund_research/expression.py",
    "src/fund_research/attitude.py",
    "autoresearch/classic-261028-2237/run_market_risk_transfer.py",
    "autoresearch/classic-261028-2237/run_attitude_research.py",
    "autoresearch/classic-261028-2237/run_recent_prior_research.py",
    "autoresearch/classic-261028-2237/run_text_baseline_research.py",
    "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
}


def _frame(files, spec, role):
    for key in ("samples", "annotations"):
        prior.require(
            spec[key] in files and sha256(files[spec[key]]).hexdigest() == spec[key + "_sha256"],
            "跨社区来源哈希不符",
        )
    samples = TypeAdapter(list[dict]).validate_json(files[spec["samples"]], strict=True)
    annotations = TypeAdapter(list[dict]).validate_json(files[spec["annotations"]], strict=True)
    prior.require(len(samples) == len(annotations) == spec["rows"], "跨社区来源行数改变")
    id_key, date_key, index_key, label_key = (
        ("topic_id", "source_date", "source_index", "market_risk_expression")
        if role == "train"
        else ("post_id", "displayed_date_for_sampling", "sample_index", "label")
    )
    rows = []
    for sample, annotation in zip(samples, annotations, strict=True):
        prior.require(
            all(sample[k] == annotation[k] for k in (id_key, date_key, index_key))
            and sha256(sample["text"].encode()).hexdigest()
            == sample["text_sha256"]
            == annotation["text_sha256"],
            "跨社区标注与原文身份不符",
        )
        identifier = sample[id_key]
        if role == "later":
            prior.require(
                isinstance(identifier, str) and identifier.isascii() and identifier.isdecimal(),
                "后续来源帖子ID无效",
            )
            identifier = int(identifier)
        rows.append(
            dict(
                topic_id=identifier,
                source_date=sample[date_key],
                text=sample["text"],
                label=annotation[label_key],
            )
        )
    return pd.DataFrame(rows)


def _training_frame(files, spec):
    if "cohorts" not in spec:
        return _frame(files, spec, "train")
    prior.require(
        isinstance(spec["cohorts"], list)
        and bool(spec["cohorts"])
        and not {"samples", "annotations"} & spec.keys(),
        "训练批次声明为空或混用单批来源",
    )
    frames, seen = [], set()
    for cohort in spec["cohorts"]:
        frame = _frame(files, cohort, "train")
        prior.require(
            int(frame.label.ne("unresolved").sum()) == cohort["resolved_rows"],
            "训练批次确定标签数改变",
        )
        ids = set(frame.topic_id)
        prior.require(not seen & ids, "训练批次主题重叠")
        seen.update(ids)
        frames.append(frame)
    train = pd.concat(frames, ignore_index=True)
    prior.require(len(train) == spec["rows"], "训练批次合计行数改变")
    prior.require(train.source_date.max() == spec["last_training_date"], "训练批次截止日期改变")
    return train


def load_samples(data_dir=None, *, protocol_path=PROTOCOL, candidate_set="fixed"):
    data = DATA if data_dir is None else Path(data_dir).resolve()
    freeze = prior.strict_json((data / "run-freeze.json").read_bytes())
    files = {name: prior.checked_bytes(ROOT / name, h) for name, h in freeze["files"].items()}
    preflight_path = str(data.relative_to(ROOT) / "preflight.json")
    prior.require(
        CODE_FILES | {protocol_path, preflight_path} <= files.keys(), "跨社区冻结缺少必要文件"
    )
    protocol = tomllib.loads(files[protocol_path].decode())
    diagnostic = protocol["diagnostic"]
    prior.require(
        candidate_set in market_risk.CANDIDATE_SETS
        and diagnostic.get("candidate_set", "fixed") == candidate_set
        and diagnostic["labels"] == market_risk.LABELS
        and diagnostic["candidates"] == list(market_risk.CANDIDATE_SETS[candidate_set])
        and diagnostic["class_weight"] == "none"
        and diagnostic["minimum_train_per_class"] == 3
        and diagnostic["max_seconds"] == 1200
        and all(
            diagnostic[k] is False
            for k in (
                "parameter_search",
                "threshold_search",
                "financial_outcomes",
                "model_export",
                "auto_adoption",
                "retry_failed_fit",
            )
        )
        and protocol["interpretation"]["evaluation_status"] == "development_reuse",
        "跨社区评估约定改变",
    )
    frames, audit = market_risk.prepare_split(
        _training_frame(files, protocol["train"]), _frame(files, protocol["later"], "later")
    )
    for role, frame in zip(("train", "later"), frames, strict=True):
        prior.require(
            int(frame.label.ne("unresolved").sum()) == protocol[role]["resolved_rows"],
            "跨社区确定标签数改变",
        )
    preflight = prior.strict_json(files[preflight_path])
    prior.require(preflight["split"] == audit, "跨社区固定切分身份改变")
    prior.require(
        preflight["text_parameters"] == json.loads(json.dumps(attitude.TEXT_PARAMETERS))
        and preflight["classifier_parameters"] == attitude.CLASSIFIER_PARAMETERS
        and preflight["complement_parameters"]
        == attitude.build_candidate("char_tfidf_complement").named_steps["classifier"].get_params(),
        "跨社区分类参数改变",
    )
    return frames, freeze


def main(data_dir=None, *, protocol_path=PROTOCOL, candidate_set="fixed"):
    data = DATA if data_dir is None else Path(data_dir).resolve()
    return runner.main(
        data_dir=data,
        loader=lambda: load_samples(data, protocol_path=protocol_path, candidate_set=candidate_set),
        evaluator=lambda frames: market_risk.evaluate_transfer(
            *frames, candidate_set=candidate_set
        ),
        task_name=market_risk.TASK,
    )


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False))
