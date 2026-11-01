"""固定发布者测试集的适配入口；复用现有分类计算与独占研究运行器。

load_samples 先核验运行冻结的全部字节、下载前协议、来源回执与训练 SHA，再读取
两个 CSV，核对原始行数和标签列；模型参数须等于旧开发候选，没有参数搜索。
main 将输入交给 attitude.evaluate_publisher_test，并复用 run_attitude_research.main
的锁、1200秒时限、独占记录和失败保存。不下载、不执行远程代码或调用 LLM；
不导出模型、不写预测账本。官方划分没有日期/作者信息，不称为时间外基金预测。
"""

import json
import tomllib
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import run_attitude_research as development
import run_recent_prior_research as prior

from fund_research import attitude

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/attitude-official-test"
PROTOCOL = "config/attitude-test-protocol.toml"


def load_samples():
    freeze = prior.strict_json((DATA / "run-freeze.json").read_bytes())
    files = {
        name: prior.checked_bytes(ROOT / name, digest) for name, digest in freeze["files"].items()
    }
    prefix = str(DATA.relative_to(ROOT))
    required = [
        PROTOCOL,
        "src/fund_research/attitude.py",
        "autoresearch/classic-261028-2237/run_attitude_research.py",
        "autoresearch/classic-261028-2237/run_attitude_test_research.py",
        f"{prefix}/protocol-before-download.json",
        f"{prefix}/source-receipt.json",
        f"{prefix}/preflight.json",
    ]
    prior.require(all(name in files for name in required), "缺少测试冻结绑定")
    protocol = tomllib.loads(files[PROTOCOL].decode())
    before = prior.strict_json(files[f"{prefix}/protocol-before-download.json"])
    receipt = prior.strict_json(files[f"{prefix}/source-receipt.json"])
    preflight = prior.strict_json(files[f"{prefix}/preflight.json"])
    prior.require(
        before["protocol_sha256"] == sha256(files[PROTOCOL]).hexdigest()
        and before["protocol_text"] == files[PROTOCOL].decode()
        and before["official_test_downloaded_or_read"] is False,
        "下载前协议绑定不一致",
    )
    source, candidate = protocol["source"], protocol["candidate"]
    prior.require(
        tuple(candidate["names"]) == attitude.CANDIDATES
        and all(
            candidate[k] == json.loads(json.dumps(v))
            for k, v in {**attitude.TEXT_PARAMETERS, **attitude.CLASSIFIER_PARAMETERS}.items()
        ),
        "测试候选或参数改变",
    )
    train_path, test_path = source["train_path"], source["test_path"]
    prior.require(train_path in files and test_path in files, "缺少训练或测试原文件")
    expected_url = (
        f"https://huggingface.co/datasets/{source['repository']}/resolve/"
        f"{source['revision']}/{source['test_filename']}"
    )
    prior.require(
        sha256(files[train_path]).hexdigest() == source["train_sha256"]
        and receipt["url"] == expected_url
        and receipt["http_status"] == 200
        and receipt["sha256"] == sha256(files[test_path]).hexdigest()
        and receipt["bytes"] == len(files[test_path]),
        "训练来源或测试回执不一致",
    )
    frames = tuple(
        pd.read_csv(BytesIO(files[path]), keep_default_na=False) for path in (train_path, test_path)
    )
    for name, frame in zip(("train", "test"), frames, strict=True):
        prior.require(
            list(frame.columns) == ["title", "label"] and len(frame) == preflight[f"{name}_rows"],
            "测试范围改变",
        )
    return frames, freeze


def main():
    return development.main(
        data_dir=DATA,
        loader=load_samples,
        evaluator=lambda frames: attitude.evaluate_publisher_test(*frames),
    )


if __name__ == "__main__":
    print(json.dumps({c["name"]: c["metrics"] for c in main()["candidates"]}, ensure_ascii=False))
