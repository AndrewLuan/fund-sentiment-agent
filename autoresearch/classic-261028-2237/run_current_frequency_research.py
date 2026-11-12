"""当前基金队列的档案频率研究，逐基础日复用项目频率推理与日期等权评分。

evaluate 接收历史表及协议，在目标日上界裁剪后生成标签；每个基础日分别计算
合并频率与逐基金频率，严格核对共同窗口、完整面板和标签截止，返回案例、窗口、
指标及配对区间。load 验证独占运行冻结的协议、源码、依赖及输入哈希；main 复用
run_attitude_research 的锁、失败记录和120秒预算，并检查结果可序列化。真实获取
时间只与本次运行截止比较，历史使用明确档案假设；本模块不写正式预测或模型。
"""

from __future__ import annotations

import argparse
import json
import tomllib
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from fund_research import comparison, experiment, frequency, ledger
from fund_research.research_output import json_checked_evaluator

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = str(Path(__file__).resolve().relative_to(ROOT))
REQUIRED = {
    SCRIPT,
    "src/fund_research/frequency.py",
    "src/fund_research/experiment.py",
    "src/fund_research/ledger.py",
    "src/fund_research/models.py",
    "src/fund_research/comparison.py",
    "src/fund_research/research_output.py",
    "uv.lock",
    "autoresearch/classic-261028-2237/run_attitude_research.py",
    "autoresearch/classic-261028-2237/run_recent_prior_research.py",
    "autoresearch/classic-261028-2237/run_text_baseline_research.py",
    "autoresearch/classic-261028-2237/zenodo-collection-plan/driver.py",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def evaluate(history, protocol, expected_target_dates=None):
    """按目标日期闭区间评价，逐日使用仅截至基准日的行情和实际运行截止。"""
    src, ev, candidate, boot = (
        protocol[k] for k in ("source", "evaluation", "candidate", "bootstrap")
    )
    funds = src["fund_codes"]
    _require(isinstance(funds, list) and funds and len(set(funds)) == len(funds), "基金列表无效")
    _require(
        ev["mode"] == "development_only"
        and ev["time_mode"] == "archive_assumption"
        and ev["auto_adoption"] is False,
        "仅允许档案开发研究",
    )
    cutoff = experiment._aware_timestamp(ev["run_cutoff"], "run_cutoff")
    start, end = experiment._date_column(
        pd.Series([ev["evaluation_start"], ev["evaluation_end"]]), "evaluation_date"
    )
    _require(start <= end, "评价日期范围无效")
    dates = experiment._date_column(history.nav_date, "nav_date")
    frame = ledger.validate_history(history.loc[dates.le(end)].copy(), cutoff)
    _require(not frame.empty and set(frame.fund_code) == set(funds), "基金集合不完整")
    _require(not (frame.observed_at > cutoff).any(), "observed_at 晚于运行截止")
    frame["nav_date"] = pd.to_datetime(frame.nav_date)
    samples = experiment.build_features(frame)
    cases = samples.loc[samples.target_nav_date.between(start, end)].copy()
    _require(
        not cases.empty and not cases.duplicated(["fund_code", "target_nav_date"]).any(),
        "评价案例无效",
    )
    _require(
        len(cases) == ev["expected_cases"]
        and cases.target_nav_date.nunique() == ev["expected_dates"],
        "评价案例或日期数不符",
    )
    actual_dates = sorted(cases.target_nav_date.dt.strftime("%Y-%m-%d").unique().tolist())
    if expected_target_dates is not None:
        _require(actual_dates == expected_target_dates, "评价目标日期与准备清单不符")
    groups = list(cases.groupby("base_nav_date", sort=True))
    for _, group in groups:
        _require(
            len(group) == len(funds)
            and set(group.fund_code) == set(funds)
            and group.target_nav_date.nunique() == 1,
            "基础日期面板不完整或目标日期不唯一",
        )
    rows, windows = [], []
    for base, group in groups:
        _require(
            len(group) == len(funds)
            and set(group.fund_code) == set(funds)
            and group.target_nav_date.nunique() == 1,
            "基础日期面板不完整或目标日期不唯一",
        )
        past = frame.loc[frame.nav_date.le(base)]
        pooled = frequency.predict_frequency(
            past, lookback_dates=candidate["lookback_dates"], information_cutoff=cutoff
        )
        dates = pooled["training_target_dates"]
        _require(all(pd.Timestamp(d) < base for d in dates), "训练标签未在基准日前结束")
        each = {}
        ids = {"pooled": pooled["calculation_id"], "by_fund": {}}
        for code in funds:
            result = frequency.predict_frequency(
                past.loc[past.fund_code.eq(code)],
                lookback_dates=candidate["lookback_dates"],
                information_cutoff=cutoff,
            )
            _require(result["training_target_dates"] == dates, "逐基金训练日期与合并窗口不一致")
            each[code] = result["predictions"][0]["p_up"]
            ids["by_fund"][code] = result["calculation_id"]
        pp = pooled["predictions"][0]["p_up"]
        windows.append(
            {
                "base_nav_date": base.date().isoformat(),
                "target_nav_date": group.target_nav_date.iloc[0].date().isoformat(),
                "training_target_dates": dates,
                "calculation_ids": ids,
            }
        )
        for row in group.itertuples(index=False):
            rows.append(
                {
                    "fund_code": row.fund_code,
                    "base_nav_date": base.date().isoformat(),
                    "target_nav_date": row.target_nav_date.date().isoformat(),
                    "y_up": int(row.y_up),
                    "target_return": float(row.target_return),
                    "pooled_p_up": pp,
                    "fund_p_up": each[row.fund_code],
                    "constant_half": 0.5,
                }
            )
    data = pd.DataFrame(rows)
    _require(
        len(data) == ev["expected_cases"]
        and data.target_nav_date.nunique() == ev["expected_dates"],
        "评价案例或日期数不符",
    )

    def metrics(part):
        dates = pd.to_datetime(part.target_nav_date)
        return {
            name: experiment._metrics(part.y_up, part[col].to_numpy(), dates)
            for name, col in [
                ("pooled_frequency", "pooled_p_up"),
                ("fund_frequency", "fund_p_up"),
                ("constant_half", "constant_half"),
            ]
        }

    minimum = max(20, 2 * boot["block_size"])
    if data.target_nav_date.nunique() < minimum:
        paired = {
            "status": "insufficient_target_dates",
            "min_dates_required": minimum,
            "n_dates": int(data.target_nav_date.nunique()),
        }
    else:
        records = [
            {
                "fund_code": r["fund_code"],
                "target_nav_date": r["target_nav_date"],
                "y_up": r["y_up"],
                "p_up": r["fund_p_up"],
                "baseline_p_up": r["pooled_p_up"],
            }
            for r in rows
        ]
        paired = comparison.compare_result(
            {"status": "completed", "test_predictions": records},
            block_size=boot["block_size"],
            reps=boot["reps"],
            seed=boot["seed"],
            confidence_level=boot["confidence_level"],
        )
        paired["status"] = "completed"
    return {
        "status": "completed",
        "evaluation_mode": "development_only",
        "method_identity_status": "caller_supplied_research_manifest_id",
        "formal_method_registered": False,
        "time_mode": "archive_assumption",
        "usage_restriction": "archival_research_only",
        "auto_adoption": False,
        "model_exported": False,
        "protocol": deepcopy(protocol),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics(data),
        "by_fund": {code: metrics(data.loc[data.fund_code.eq(code)]) for code in funds},
        "paired_comparison": paired,
        "paired_cases": rows,
        "windows": windows,
    }


def load(data_dir, protocol_path):
    """核验冻结哈希并加载原行情；执行前绑定真实运行截止和协议预期。"""
    data_dir, protocol_path = Path(data_dir), Path(protocol_path)
    freeze = json.loads((data_dir / "run-freeze.json").read_text())
    _require(isinstance(freeze.get("method_id"), str) and bool(freeze["method_id"]), "缺少方法身份")
    protocol_rel = str(protocol_path.resolve().relative_to(ROOT))
    raw = protocol_path.read_bytes()
    protocol = tomllib.loads(raw.decode("utf-8"))
    files = freeze["files"]
    nav = protocol["source"]["nav"]
    preparation = protocol["source"]["preparation"]
    _require(REQUIRED | {protocol_rel, nav, preparation} <= set(files), "冻结文件不完整")
    bound = {name: (ROOT / name).read_bytes() for name in files}
    for name, payload in bound.items():
        _require(sha256(payload).hexdigest() == files[name], f"冻结哈希不一致: {name}")
    _require(
        sha256(raw).hexdigest() == files[protocol_rel]
        and files[nav] == protocol["source"]["sha256"]
        and files[preparation] == protocol["source"]["preparation_sha256"],
        "来源或协议哈希不一致",
    )
    ev, ca, boot = protocol["evaluation"], protocol["candidate"], protocol["bootstrap"]
    _require(
        ev["mode"] == "development_only"
        and ev["time_mode"] == "archive_assumption"
        and ev["auto_adoption"] is False,
        "研究模式无效",
    )
    _require(
        ca["lookback_dates"] == 252
        and boot == {"block_size": 20, "reps": 2000, "seed": 0, "confidence_level": 0.95},
        "窗口或比较参数改变",
    )
    _require(
        ca["names"] == ["pooled_frequency", "fund_frequency", "constant_half"]
        and ca["window_search"] is False
        and ca["probability_blending"] is False
        and ev["independent_validation"] is False
        and ev["primary_metric"] == "brier_score"
        and ev["weighting"] == "equal_target_dates"
        and ev["max_seconds"] == 120,
        "候选或评价声明不符",
    )
    _require(
        type(ev["expected_cases"]) is int
        and ev["expected_cases"] > 0
        and type(ev["expected_dates"]) is int
        and ev["expected_dates"] > 0,
        "预期样本数无效",
    )
    _require(
        experiment._aware_timestamp(ev["run_cutoff"], "run_cutoff") <= pd.Timestamp.now(tz="UTC"),
        "运行截止晚于当前时刻",
    )
    end, reserved = experiment._date_column(
        pd.Series([ev["evaluation_end"], ev["reserved_from"]]), "reservation_date"
    )
    _require(end < reserved, "评价终点必须早于保留日期")
    prepared = json.loads(bound[preparation])
    expected = prepared["all_evaluation_dates"]
    _require(
        isinstance(expected, list)
        and all(
            isinstance(x, str) and len(x) == 10 and x[4] == "-" and x[7] == "-" for x in expected
        ),
        "准备清单日期格式无效",
    )
    normalized = experiment._date_column(pd.Series(expected), "expected_target_dates")
    _require(
        expected == sorted(set(expected))
        and normalized.dt.strftime("%Y-%m-%d").tolist() == expected
        and len(expected) == ev["expected_dates"]
        and prepared["eligible_target_dates_count"] == ev["expected_dates"]
        and prepared["eligible_cases"] == ev["expected_cases"]
        and prepared["evaluation_target_range"] == [ev["evaluation_start"], ev["evaluation_end"]]
        and prepared["source_snapshot"] == nav
        and prepared["source_sha256_before"] == protocol["source"]["sha256"]
        and prepared["source_sha256_after"] == protocol["source"]["sha256"]
        and all(pd.Timestamp(ev["evaluation_start"]) <= x <= end for x in normalized),
        "准备清单身份或日期不符",
    )
    history = pd.read_csv(BytesIO(bound[nav]), dtype={"fund_code": str})
    return (history, protocol, expected), freeze


def main(data_dir, protocol_path):
    """复用独占运行器和有限 JSON 结果检查，不自动重试。"""
    import run_attitude_research as runner

    return runner.main(
        data_dir=Path(data_dir),
        loader=lambda: load(data_dir, protocol_path),
        evaluator=json_checked_evaluator(lambda inputs: evaluate(*inputs)),
        task_name="current_cohort_frequency_development",
        max_seconds=120,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--protocol", required=True)
    args = parser.parse_args()
    print(json.dumps(main(args.data_dir, args.protocol)["metrics"], ensure_ascii=False))
