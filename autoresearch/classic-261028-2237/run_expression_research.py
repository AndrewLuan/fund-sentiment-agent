"""暂定投资表达标签的来源交接，复用现有分类研究运行器。

load_samples 核对冻结文件、采样前协议、逐条原文/标签身份及事先固定的日期划分；
返回训练/测试 DataFrame，仍包含 unresolved 供计算模块报告覆盖。理由、分层和
身份不作特征。main 将该加载器及 expression.evaluate_expression_split 交给
run_attitude_research.main，复用独占记录、文件锁、硬时限和失败保存。
不下载、重选样本、补标注、读取净值或调用 LLM；真实材料和标注留在忽略目录。
可由冻结清单引用独立 variant_protocol 声明 balanced 权重或固定ComplementNB候选；
两种变更不能组合，均复用原评分入口。核对基础协议、
样本/标签和旧结果后才传递冻结选项，不改写基础协议或默认分类设置。
source_dir/protocol_path 可显式选择新标注集合；运行目录与输入目录分别指定，
每个集合仍以自己的采样前冻结、标注哈希和预检身份校验，默认保持原试验。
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


def load_samples(freeze_path=None, *, source_dir=None, protocol_path=PROTOCOL):
    source = DATA if source_dir is None else Path(source_dir)
    freeze_path = source / "run-freeze.json" if freeze_path is None else Path(freeze_path)
    freeze = prior.strict_json(freeze_path.read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    prefix = str(source.resolve().relative_to(ROOT))
    required = {
        protocol_path,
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
    protocol = tomllib.loads(files[protocol_path].decode())
    before = prior.strict_json(files[f"{prefix}/sample-freeze.json"])
    prior.require(
        before["protocol_sha256"] == sha256(files[protocol_path]).hexdigest(), "采样前协议改变"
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
    variant_name = freeze.get("variant_protocol")
    if variant_name is not None:
        prior.require(variant_name in files, "变更协议未冻结")
        variant = tomllib.loads(files[variant_name].decode())
        prior.require(
            variant["base_protocol_sha256"] == before["protocol_sha256"]
            and variant["classifier"]
            in ({"class_weight": "balanced"}, {"candidate_set": "include_complement"})
            and freeze.get("expression_options") == variant["classifier"],
            "变更协议或分类选项不符",
        )
        for name, digest in [
            (f"{prefix}/samples.json", variant["source"]["samples_sha256"]),
            (f"{prefix}/annotations.json", variant["source"]["annotations_sha256"]),
            (variant["source"]["previous_result"], variant["source"]["previous_result_sha256"]),
        ]:
            prior.require(
                name in files and sha256(files[name]).hexdigest() == digest, "变更来源身份不符"
            )
    else:
        prior.require("expression_options" not in freeze, "未声明变更协议，不能改变分类选项")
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


def main(data_dir=None, *, source_dir=None, protocol_path=PROTOCOL):
    data = DATA if data_dir is None else Path(data_dir)
    options = {}
    provenance = {}

    def load():
        frames, freeze = load_samples(
            data / "run-freeze.json", source_dir=source_dir, protocol_path=protocol_path
        )
        options.update(freeze.get("expression_options", {}))
        provenance["development_reuse"] = freeze.get("evaluation_status") == "development_reuse"
        return frames, freeze

    def evaluate(frames):
        result = expression.evaluate_expression_split(*frames, **options)
        if options or provenance.get("development_reuse"):
            result["evaluation_status"] = "development_reuse"
        return result

    return runner.main(
        data_dir=data,
        loader=load,
        evaluator=evaluate,
        task_name="provisional_investor_expression_classification",
    )


if __name__ == "__main__":
    print(json.dumps({c["name"]: c["metrics"] for c in main()["candidates"]}, ensure_ascii=False))
