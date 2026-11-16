"""当前三基金历史概率的模拟交易研究运行器。

load_inputs核对运行冻结、协议和三个来源的字节哈希，先以字符串裁出评价区间NAV，
再把原paired_cases投影为ReplayProbability；真实获取时间保留。样本数、日期、基金、
候选列、初始资金和晚间时间均按冻结协议检查。输入与脚本身份使用同一冻结文件映射。
evaluate只调用paper_replay的现有交易引擎适配；main复用run_attitude_research的
文件锁、独占结果、计算硬时限与失败留存，json_checked_evaluator保护结果可保存性。
运行需要事先创建研究目录及run-freeze.json；method_id为冻结files字典按标准JSON
sort_keys=True编码后的SHA256，标明local_freeze而不登记正式方法。所有本地源码、
协议、行情、概率和配置均先校验；结果为已见开发样本的单位NAV交易假设场景。
导入只准备函数与依赖，实际执行由main触发；研究账户写入该次run/replay的新目录。
"""

import json
import tomllib
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import run_attitude_research as runner
import run_recent_prior_research as prior

from fund_research.live import LiveSettings
from fund_research.paper_replay import ReplayProbability, replay_saved_probabilities
from fund_research.research_output import json_checked_evaluator

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path("config/current-cohort-paper.toml")
DATA = ROOT / "data/research/current-cohort-paper/run"


def load_inputs():
    freeze = prior.strict_json((DATA / "run-freeze.json").read_bytes())
    files = freeze["files"]
    prior.require(
        freeze["method_id"] == sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "本地研究冻结身份不一致",
    )
    required = [PROTOCOL, Path("uv.lock"), Path(__file__).relative_to(ROOT)]
    required += [path.relative_to(ROOT) for path in (ROOT / "src/fund_research").glob("*.py")]
    required += [
        path.relative_to(ROOT)
        for path in Path(__file__).parent.rglob("*.py")
        if "__pycache__" not in path.parts
    ]
    prior.require(all(str(path) in files for path in required), "缺少源码、协议或依赖冻结")
    snapshots = {name: prior.checked_bytes(ROOT / name, digest) for name, digest in files.items()}
    protocol = tomllib.loads(snapshots[str(PROTOCOL)].decode())
    source = protocol["source"]
    prior.require(protocol["execution"]["max_seconds"] == 120, "本轮计算预算须为120秒")
    for key in ("probabilities", "nav", "settings"):
        prior.require(source[key] in snapshots, f"缺少{key}冻结")
        prior.require(files[source[key]] == source[f"{key}_sha256"], f"{key}与协议哈希不同")
    prior.require(ROOT / protocol["simulation"]["output"] == DATA, "研究输出目录与协议不同")
    settings = LiveSettings.model_validate_json(snapshots[source["settings"]])
    prior.require(
        [fund.code for fund in settings.fund_codes] == source["fund_codes"]
        and settings.initial_cash == protocol["simulation"]["starting_cash_each"]
        and settings.forecast_time == "20:30",
        "模拟配置与协议不同",
    )
    prior.require(protocol["simulation"]["controls"] == ["cash", "buy_hold"], "对照账户改变")
    columns = protocol["columns"]
    prior.require(
        columns
        == {
            "pooled_frequency": "pooled_p_up",
            "fund_frequency": "fund_p_up",
            "constant_half": "constant_half",
        },
        "须复用已冻结的三组概率列",
    )
    saved = prior.strict_json(snapshots[source["probabilities"]])
    rows = [
        ReplayProbability(
            fund_code=row["fund_code"],
            base_nav_date=row["base_nav_date"],
            target_nav_date=row["target_nav_date"],
            probabilities={name: row[column] for name, column in columns.items()},
        )
        for row in saved["paired_cases"]
    ]
    prior.require(
        len(rows) == source["expected_cases"]
        and len({row.target_nav_date for row in rows}) == source["expected_target_dates"]
        and min(row.base_nav_date for row in rows) == date.fromisoformat(source["base_start"])
        and max(row.target_nav_date for row in rows) == date.fromisoformat(source["last_target"]),
        "原概率的案例数或日期范围不同",
    )
    history = pd.read_csv(BytesIO(snapshots[source["nav"]]), dtype=str, keep_default_na=False)
    history = history.loc[
        history.nav_date.between(source["base_start"], source["last_target"])
    ].copy()
    return (history, rows, settings, protocol), freeze


def evaluate(inputs):
    history, rows, settings, protocol = inputs
    result = replay_saved_probabilities(
        history,
        rows,
        settings=settings,
        destination=DATA / "replay",
        development_target_before=date.fromisoformat(
            protocol["source"]["development_target_before"]
        ),
    )
    result["protocol"] = protocol
    result["method_status"] = "local_freeze"
    result["source_hashes"] = {
        key: protocol["source"][f"{key}_sha256"] for key in ("probabilities", "nav", "settings")
    }
    return result


def main():
    return runner.main(
        data_dir=DATA,
        loader=load_inputs,
        evaluator=json_checked_evaluator(evaluate),
        task_name="saved_probability_paper_replay",
        max_seconds=120,
    )


if __name__ == "__main__":
    result = main()
    print(json.dumps({a["account_id"]: a["total_return"] for a in result["accounts"]}))
