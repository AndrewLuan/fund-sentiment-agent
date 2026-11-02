"""EMM多工作簿研究的冻结交接，不复制训练、评分或运行管理框架。

load_contract核对协议、当前来源判断、原工作簿及准备产物哈希，要求完整来源审计，
再复用forum.build_samples构造四基金共同样本；固定日期及各折身份必须与预检一致。
main向run_forum_text_research注入此核验器，复用锁、一次运行、失败保留、预算及
shared.evaluate两个固定候选。原文准备使用fund_research.emm_archive另行完成并
冻结，不在这里重新采集/解析/选择样本。输入是本地冻结目录，无网络、LLM、模型
导出或正式预测。来源结构通过不认证历史可用性，只允许显式档案开发研究。
"""

import json
import tomllib
from hashlib import sha256
from pathlib import Path

import run_forum_text_research as forum

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/emm-text"
PROTOCOL = "config/emm-text-research-protocol.toml"
SHARED_FILES = {
    "src/fund_research/emm_archive.py",
    "src/fund_research/experiment.py",
    "src/fund_research/feedback.py",
    "src/fund_research/models.py",
    "autoresearch/classic-261028-2237/run_emm_text_research.py",
    "autoresearch/classic-261028-2237/run_forum_text_research.py",
    "autoresearch/classic-261028-2237/run_text_baseline_research.py",
    "autoresearch/classic-261028-2237/text_baseline.py",
    "autoresearch/classic-261028-2237/run_recent_prior_research.py",
    "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
    "pyproject.toml",
    "uv.lock",
}


def load_contract(data: Path = DATA, *, protocol_path: str = PROTOCOL):
    contract = json.loads((data / "run-freeze.json").read_text())
    protocol = tomllib.loads((ROOT / protocol_path).read_text())
    protocol["cohort"]["existing_reserved_first_base_date"] = protocol["cohort"]["reserved_from"]
    require = forum.shared.require
    require(protocol == contract["protocol"], "协议与冻结不一致")
    source = protocol["source"]
    local_files = {
        str((data / name).relative_to(ROOT))
        for name in (
            "daily.jsonl",
            "events.jsonl",
            "preparation-result.json",
            "preparation-freeze.json",
            "dates.json",
        )
    }
    required = (
        SHARED_FILES
        | local_files
        | {
            protocol_path,
            source["contract"],
            source["assessment"],
            source["local_manifest"],
            source["calendar_counts"],
            protocol["cohort"]["nav"],
        }
    )
    manifest = json.loads((ROOT / source["local_manifest"]).read_text())
    raw_paths = {item["local_path"] for item in manifest["files"]}
    require(required | raw_paths <= contract["frozen_sha256"].keys(), "冻结缺少关键来源或代码")
    for name, expected in contract["frozen_sha256"].items():
        require(sha256((ROOT / name).read_bytes()).hexdigest() == expected, f"冻结输入改变: {name}")
    require(
        sha256((ROOT / source["contract"]).read_bytes()).hexdigest() == source["contract_sha256"],
        "来源契约身份不符",
    )
    require(
        sha256((ROOT / source["calendar_counts"]).read_bytes()).hexdigest()
        == source["calendar_counts_sha256"],
        "日期清单身份不符",
    )
    source_contract = tomllib.loads((ROOT / source["contract"]).read_text())
    require(
        source_contract["source"]["historical_version_status"] == "unverified_archive_assumption",
        "来源契约不允许研究",
    )
    require(
        sorted(Path(item["path"]).stem for item in source_contract["files"]) == source["stocks"],
        "来源股票集合不符",
    )
    require(
        len(manifest["files"]) == len(source_contract["files"])
        and {item["path"]: item["sha256"] for item in manifest["files"]}
        == {item["path"]: item["sha256"] for item in source_contract["files"]},
        "采集清单与来源契约不符",
    )
    for item in manifest["files"]:
        require(contract["frozen_sha256"][item["local_path"]] == item["sha256"], "原表冻结身份不符")
    assessment = json.loads((ROOT / source["assessment"]).read_text())
    require(
        source["temporal_integrity"] == assessment["temporal_integrity"]["status"] == "unverified",
        "来源判断不允许研究",
    )
    require(
        protocol["availability"]["mode"] == "archive_assumption"
        and protocol["evaluation"]["mode"] == "development_only",
        "必须为档案开发研究",
    )
    prepared = json.loads((data / "preparation-result.json").read_text())
    require(
        prepared["status"] == "prepared_no_fit" and prepared["audit"]["complete_stream"] is True,
        "来源准备不完整",
    )
    require(
        prepared["protocol_sha256"] == sha256((ROOT / protocol_path).read_bytes()).hexdigest(),
        "准备协议不符",
    )
    require(prepared["source_contract_sha256"] == source["contract_sha256"], "准备来源不符")
    actual = [
        {key: item[key] for key in ("path", "sha256", "git_blob_sha1", "bytes", "rows")}
        for item in prepared["audit"]["files"]
    ]
    require(actual == source_contract["files"], "准备工作簿集合不符")
    require(
        set(prepared["outputs"]) == {"daily.jsonl", "events.jsonl", "dates.json"},
        "准备产物集合不符",
    )
    for name, expected in prepared["outputs"].items():
        require(sha256((data / name).read_bytes()).hexdigest() == expected, "准备产物改变")
    dates = json.loads((data / "dates.json").read_text())
    counts = json.loads((ROOT / source["calendar_counts"]).read_text())
    require(
        dates
        == sorted(
            item["proposed_base_date"] for item in counts if item["stocks"] == len(source["stocks"])
        ),
        "日期选择改变",
    )
    require(len(dates) == source["expected_base_dates"], "日期数量改变")
    samples = forum.build_samples(data, protocol)
    require(
        sorted(samples.base_nav_date.dt.strftime("%Y-%m-%d").unique()) == dates,
        "共同金融日期不完整",
    )
    require(
        forum.shared.experiment._frame_hash(samples) == contract["model_samples_sha256"],
        "模型样本改变",
    )
    folds = forum.shared.prototype.make_folds(
        samples,
        **{
            key: protocol["evaluation"][key]
            for key in ("n_splits", "min_train_dates", "validation_dates")
        },
    )
    for (train, val), expected in zip(folds, contract["preflight"]["folds"], strict=True):
        for key, frame in (("train", train), ("validation", val)):
            require(
                forum.shared.experiment._frame_hash(frame) == expected[key + "_sha256"],
                "日期折改变",
            )
    return samples, contract


def main(data: Path = DATA, *, protocol_path: str = PROTOCOL):
    return forum.main(data, protocol_path=protocol_path, contract_loader=load_contract)


if __name__ == "__main__":
    result = main()
    print(json.dumps({"status": result["status"], "comparison": result["comparison"]}))
