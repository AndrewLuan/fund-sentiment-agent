"""暂定投资表达标签的来源交接，复用现有分类研究运行器。

load_samples 核对冻结文件、采样前协议、逐条原文/标签身份及事先固定的日期划分；
返回训练/测试 DataFrame，仍包含 unresolved 供计算模块报告覆盖。理由、分层和
身份不作特征。main 将该加载器及 expression.evaluate_expression_split 交给
run_attitude_research.main，复用独占记录、文件锁、硬时限和失败保存。
不下载、重选样本、补标注、读取净值或调用 LLM；真实材料和标注留在忽略目录。
"""

import json
import tomllib
from hashlib import sha256
from pathlib import Path

import pandas as pd
import run_attitude_research as runner
import run_recent_prior_research as prior
from pydantic import TypeAdapter

from fund_research import attitude, expression

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/expression-pilot"
PROTOCOL = "config/expression-pilot-protocol.toml"


def load_samples(freeze_path=None):
    freeze_path = DATA / "run-freeze.json" if freeze_path is None else Path(freeze_path)
    freeze = prior.strict_json(freeze_path.read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    prefix = str(DATA.relative_to(ROOT))
    required = {
        PROTOCOL,
        "src/fund_research/expression.py",
        "src/fund_research/attitude.py",
        "autoresearch/classic-261028-2237/run_expression_research.py",
        "autoresearch/classic-261028-2237/run_attitude_research.py",
        "autoresearch/classic-261028-2237/run_recent_prior_research.py",
        "autoresearch/classic-261028-2237/run_text_baseline_research.py",
        "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
        *(
            f"{prefix}/{p}"
            for p in ("samples.json", "sample-freeze.json", "annotations.json", "preflight.json")
        ),
    }
    prior.require(required <= files.keys(), "缺少试标注分类冻结绑定")
    protocol = tomllib.loads(files[PROTOCOL].decode())
    before = prior.strict_json(files[f"{prefix}/sample-freeze.json"])
    prior.require(
        before["protocol_sha256"] == sha256(files[PROTOCOL]).hexdigest(), "采样前协议改变"
    )
    prior.require(
        before["samples_sha256"] == sha256(files[f"{prefix}/samples.json"]).hexdigest(),
        "预选样本改变",
    )
    preflight = prior.strict_json(files[f"{prefix}/preflight.json"])
    prior.require(
        preflight["text_parameters"] == json.loads(json.dumps(attitude.TEXT_PARAMETERS))
        and preflight["classifier_parameters"] == attitude.CLASSIFIER_PARAMETERS,
        "模型参数改变",
    )
    prior.require(protocol["annotation"]["labels"] == expression.LABELS, "类别语义或顺序改变")
    samples = TypeAdapter(list[dict]).validate_json(files[f"{prefix}/samples.json"], strict=True)
    labels = TypeAdapter(list[dict]).validate_json(files[f"{prefix}/annotations.json"], strict=True)
    prior.require(len(samples) == len(labels) == before["rows"], "标注或样本缺行")
    rows = []
    for sample, label in zip(samples, labels, strict=True):
        prior.require(
            sample["topic_id"] == label["topic_id"]
            and sample["sample_index"] == label["sample_index"],
            "标注身份不符",
        )
        prior.require(
            sha256(sample["text"].encode()).hexdigest()
            == sample["text_sha256"]
            == label["text_sha256"],
            "原文与标注哈希不符",
        )
        prior.require(
            label["annotator"] == "current_codex_session" and label["provisional"] is True,
            "不是声明的暂定标注",
        )
        rows.append({**sample, "label": label["label"]})
    frame = pd.DataFrame(rows)
    train, test = (frame.loc[frame.split == name].copy() for name in ("train", "test"))
    prior.require(
        len(train) == before["train_rows"] and len(test) == before["test_rows"], "固定划分改变"
    )
    prior.require(
        train.topic_id.tolist() == preflight["train_ids"]
        and test.topic_id.tolist() == preflight["test_ids"],
        "日期划分身份改变",
    )
    return (train, test), freeze


def main(data_dir=None):
    data = DATA if data_dir is None else Path(data_dir)
    return runner.main(
        data_dir=data,
        loader=lambda: load_samples(data / "run-freeze.json"),
        evaluator=lambda frames: expression.evaluate_expression_split(*frames),
        task_name="provisional_investor_expression_classification",
    )


if __name__ == "__main__":
    print(json.dumps({c["name"]: c["metrics"] for c in main()["candidates"]}, ensure_ascii=False))
