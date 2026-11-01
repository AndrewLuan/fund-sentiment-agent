"""冻结的训练范围诊断入口，复用既有研究运行器而不读取后续评价输入。

load_training 核对运行清单、纯训练JSON、协议、固定参数及两折身份，拒绝越过
声明训练截止日。evaluate_training 委托 expression_diagnostics 的 sklearn 诊断。
main 复用 run_attitude_research.main 的文件锁、独占记录、硬时限和失败留存；
输入仅为事先投影的训练资料，原始来源哈希在准备清单中留存，不加载后续标签。
没有下载、LLM、模型导出、阈值选择或正式基金预测。
data_dir/protocol_path 支持独立的冻结比较运行；evaluation_options 必须与协议一致，
且仅允许增加固定的单字或ComplementNB对照，两种变更不能隐式组合。
旧协议默认仍运行原两项候选。
"""

import json
import tomllib
from pathlib import Path

import pandas as pd
import run_attitude_research as runner
import run_recent_prior_research as prior
from pydantic import TypeAdapter

from fund_research import attitude, expression_diagnostics

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/expression-training-diagnostics"
PROTOCOL = "config/expression-training-diagnostics-protocol.toml"


def load_training(data_dir=None, protocol_path=PROTOCOL):
    data = DATA if data_dir is None else Path(data_dir).resolve()
    freeze = prior.strict_json((data / "run-freeze.json").read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    prefix = str(data.relative_to(ROOT))
    required = {
        protocol_path,
        f"{prefix}/train.json",
        f"{prefix}/preflight.json",
        "src/fund_research/expression_diagnostics.py",
        "src/fund_research/expression.py",
        "src/fund_research/attitude.py",
        "autoresearch/classic-261028-2237/run_expression_diagnostics.py",
        "autoresearch/classic-261028-2237/run_attitude_research.py",
        "autoresearch/classic-261028-2237/run_recent_prior_research.py",
        "autoresearch/classic-261028-2237/run_text_baseline_research.py",
        "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
    }
    prior.require(required <= files.keys(), "诊断冻结缺少必要文件")
    protocol = tomllib.loads(files[protocol_path].decode())
    options = protocol.get("evaluation_options", {})
    prior.require(
        options
        in ({}, {"candidate_set": "include_unigrams"}, {"candidate_set": "include_complement"})
        and freeze.get("evaluation_options", {}) == options,
        "诊断候选选项与协议不符",
    )
    source = protocol["source"]
    diagnostic = protocol["diagnostic"]
    prior.require(
        diagnostic["n_splits"] == 2
        and diagnostic["gap_dates"] == 1
        and diagnostic["minimum_train_per_class"] == 3,
        "诊断切分约定不符",
    )
    prior.require(
        source["path"] == f"{prefix}/train.json"
        and freeze["files"][source["path"]] == source["sha256"],
        "纯训练输入身份不符",
    )
    frame = pd.DataFrame(TypeAdapter(list[dict]).validate_json(files[source["path"]], strict=True))
    resolved, _, audit = expression_diagnostics.prepare_training(frame)
    prior.require(
        len(frame) == source["rows"]
        and len(resolved) == source["resolved_rows"]
        and frame.source_date.max() <= source["last_training_date"],
        "训练范围改变",
    )
    preflight = prior.strict_json(files[f"{prefix}/preflight.json"])
    prior.require(
        preflight["folds"] == audit and preflight["resolved_ids"] == resolved.topic_id.tolist(),
        "诊断折身份改变",
    )
    prior.require(
        preflight["text_parameters"] == json.loads(json.dumps(attitude.TEXT_PARAMETERS))
        and preflight["classifier_parameters"] == attitude.CLASSIFIER_PARAMETERS,
        "诊断参数改变",
    )
    return frame, freeze


def main(data_dir=None, protocol_path=PROTOCOL):
    data = DATA if data_dir is None else Path(data_dir).resolve()
    options = {}

    def load():
        frame, freeze = load_training(data, protocol_path)
        options.update(freeze.get("evaluation_options", {}))
        return frame, freeze

    return runner.main(
        data_dir=data,
        loader=load,
        evaluator=lambda frame: expression_diagnostics.evaluate_training(frame, **options),
        task_name="provisional_expression_training_diagnostics",
    )


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False))
