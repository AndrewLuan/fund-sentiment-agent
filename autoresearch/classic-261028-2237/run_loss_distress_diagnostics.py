"""亏损焦虑二分类的冻结研究适配，不增加训练框架或执行器。

load_training 用既有 checked_bytes 验证源文件和代码冻结，核对独立标签与原文哈希、
协议参数、输入范围及日期折身份。无效冻结在 fit-started 写入前拒绝；只读取既定
训练资料与标签，不读基金收益或后续评价集。main 复用 run_attitude_research 的
文件锁、独占输出及1200秒时限，计算委托 loss_distress.evaluate_training。
失败保留原结果，不修改来源、自动重跑、导出模型或进行额外LLM调用。
"""

import json
import tomllib
from hashlib import sha256
from pathlib import Path

import pandas as pd
import run_attitude_research as runner
import run_recent_prior_research as prior
from pydantic import TypeAdapter

from fund_research import attitude, loss_distress

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/loss-distress-diagnostics"
PROTOCOL = "config/loss-distress-diagnostics-protocol.toml"
CODE_FILES = {
    "src/fund_research/loss_distress.py",
    "src/fund_research/expression_diagnostics.py",
    "src/fund_research/expression.py",
    "src/fund_research/attitude.py",
    "autoresearch/classic-261028-2237/run_loss_distress_diagnostics.py",
    "autoresearch/classic-261028-2237/run_attitude_research.py",
    "autoresearch/classic-261028-2237/run_recent_prior_research.py",
    "autoresearch/classic-261028-2237/run_text_baseline_research.py",
    "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
}


def load_training(data_dir=None):
    data = DATA if data_dir is None else Path(data_dir).resolve()
    freeze = prior.strict_json((data / "run-freeze.json").read_bytes())
    files = {n: prior.checked_bytes(ROOT / n, digest) for n, digest in freeze["files"].items()}
    prefix = str(data.relative_to(ROOT))
    required = CODE_FILES | {PROTOCOL, f"{prefix}/train.json", f"{prefix}/preflight.json"}
    prior.require(required <= files.keys(), "二分类冻结缺少必要文件")
    protocol = tomllib.loads(files[PROTOCOL].decode())
    source, diagnostic = protocol["source"], protocol["diagnostic"]
    prior.require(
        source["path"] == f"{prefix}/train.json"
        and freeze["files"][source["path"]] == source["sha256"]
        and source["labels"] == loss_distress.LABELS,
        "二分类输入或标签身份不符",
    )
    prior.require(
        source["annotation_path"] in files
        and freeze["files"][source["annotation_path"]] == source["annotation_sha256"],
        "二分类标签冻结不符",
    )
    prior.require(
        diagnostic["n_splits"] == 2
        and diagnostic["gap_dates"] == 1
        and diagnostic["minimum_train_per_class"] == 3
        and diagnostic["candidates"] == list(loss_distress.CANDIDATES)
        and diagnostic["max_seconds"] == 1200
        and all(
            diagnostic[k] is False
            for k in (
                "parameter_search",
                "financial_outcomes",
                "later_evaluation_labels",
                "model_export",
                "auto_adoption",
            )
        ),
        "二分类评估约定不符",
    )
    frame = pd.DataFrame(TypeAdapter(list[dict]).validate_json(files[source["path"]], strict=True))
    resolved, _, audit = loss_distress.prepare_training(frame)
    prior.require(
        len(frame) == source["rows"]
        and len(resolved) == source["resolved_rows"]
        and frame.source_date.max() <= source["last_training_date"],
        "二分类训练范围改变",
    )
    annotations = TypeAdapter(list[dict]).validate_json(
        files[source["annotation_path"]], strict=True
    )
    prior.require(len(annotations) == len(frame), "二分类标注行数不符")
    for row, annotation in zip(frame.itertuples(), annotations, strict=True):
        prior.require(
            row.topic_id == annotation["topic_id"]
            and row.source_date == annotation["source_date"]
            and row.label == annotation["loss_distress"]
            and sha256(row.text.encode()).hexdigest() == annotation["text_sha256"],
            "二分类标注与输入原文不符",
        )
    preflight = prior.strict_json(files[f"{prefix}/preflight.json"])
    prior.require(
        preflight["folds"] == audit and preflight["resolved_ids"] == resolved.topic_id.tolist(),
        "二分类日期折身份改变",
    )
    prior.require(
        preflight["text_parameters"] == json.loads(json.dumps(attitude.TEXT_PARAMETERS))
        and preflight["classifier_parameters"] == attitude.CLASSIFIER_PARAMETERS
        and preflight["complement_parameters"]
        == attitude.build_candidate("char_tfidf_complement").named_steps["classifier"].get_params(),
        "二分类模型参数改变",
    )
    return frame, freeze


def main(data_dir=None):
    data = DATA if data_dir is None else Path(data_dir).resolve()
    return runner.main(
        data_dir=data,
        loader=lambda: load_training(data),
        evaluator=loss_distress.evaluate_training,
        task_name="provisional_own_loss_distress_diagnostics",
    )


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False))
