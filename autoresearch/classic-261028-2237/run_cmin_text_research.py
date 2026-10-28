"""功能概述：CMIN 原始标题的薄研究入口，导入不运行，不修改既有 Zenodo 入口。

主要职责：load_frozen_contract 核验新协议、预检、方法、已加载代码及旧标题来源；
load_daily_text 复用 titles.read_cmin_titles/_checked_archive 校验全部 XLSX，按保存的
来源顺序和 Excel 行序拼接开发日期标题，保留重复。完整归档日历中的零标题日有显式
空字符串和计数，其 source_row_present 表示准备后的日历行存在，不冒称原始标题存在。
main 只补独占运行、来源适配和失败留存；原价格预处理、日期折、TF-IDF、两个候选、
评分及 OOF 全部调用 run_text_baseline_research 与 text_baseline，不再实现训练器。
关系与边界：使用 config/cmin-text-research-protocol.toml、新 preflight/freeze、原
title-sources.json 与 prior provenance。先裁净值到既有开发截止再 build_features；
标题全文件读取只用于来源完整性，聚合只取开发样本所需日期。不计算已保留测试成绩。
输入输出：无网络或额外 LLM，非前向证明；实际运行需独立冻结且不允许覆盖/自动重跑。
预算复用已审查 hard_deadline，失败保留已完成 OOF 并清除比较结论，不生成模型产物。
"""

from __future__ import annotations

import importlib.util
import json
import time
import tomllib
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
from filelock import FileLock

from fund_research import epu, experiment, models, titles

SPEC = importlib.util.spec_from_file_location(
    "cmin_generic_text_research", Path(__file__).with_name("run_text_baseline_research.py")
)
generic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generic)
prior, require = generic.prior, generic.require
RUN_REL = generic.RUN_REL
SCRIPT_REL = RUN_REL / "run_cmin_text_research.py"
PROTOCOL_REL = Path("config/cmin-text-research-protocol.toml")
PREFLIGHT_REL = RUN_REL / "cmin-text-date-preflight.json"
FREEZE_REL = RUN_REL / "cmin-text-freeze.json"
MAX_SECONDS = generic.MAX_SECONDS
CODE_PATHS = {
    **generic.CODE_PATHS,
    generic.SCRIPT_REL: "generic_script_sha256",
    SCRIPT_REL: "script_sha256",
    Path("src/fund_research/titles.py"): "titles_code_sha256",
    Path("src/fund_research/epu.py"): "epu_code_sha256",
}
RUNTIME_HASHES = {
    **generic.RUNTIME_HASHES,
    SCRIPT_REL: sha256(Path(__file__).read_bytes()).hexdigest(),
    Path("src/fund_research/titles.py"): sha256(Path(titles.__file__).read_bytes()).hexdigest(),
    Path("src/fund_research/epu.py"): sha256(Path(epu.__file__).read_bytes()).hexdigest(),
}


def verify_protocol(protocol: dict) -> None:
    """核对固定 CMIN 输入及现有通用函数实际支持的模型、折和时间参数。"""
    cohort, source = protocol["cohort"], protocol["source"]
    evaluation, text = protocol["evaluation"], protocol["text"]
    require(cohort["fund_codes"] == generic.FUNDS, "基金集合改变")
    require(cohort["nav"] == "data/research/title-panel/nav.csv", "NAV路径改变")
    require(
        tuple(
            cohort[key]
            for key in (
                "first_base_date",
                "last_target_date",
                "existing_reserved_first_base_date",
                "reserved_from",
            )
        )
        == ("2018-01-09", "2021-03-17", "2021-03-18", "2026-01-01"),
        "开发或保留边界改变",
    )
    require(
        tuple(
            cohort[key]
            for key in (
                "expected_samples",
                "expected_base_dates",
                "expected_validation_cases",
                "expected_validation_base_dates",
            )
        )
        == (3100, 775, 2316, 579),
        "CMIN固定样本数量改变",
    )
    require(
        source["file_count"] == 30 and source["require_all_files"] is True, "必须使用全部30来源"
    )
    require(
        (source["declared_start_date"], source["declared_end_date"])
        == ("2018-01-01", "2021-12-31"),
        "来源日历改变",
    )
    require(
        tuple(
            evaluation[key]
            for key in (
                "mode",
                "status",
                "group_by",
                "n_splits",
                "gap",
                "min_train_dates",
                "max_seconds",
            )
        )
        == ("development_only", "development_reuse", "base_nav_date", 3, 1, 120, MAX_SECONDS),
        "分折、角色或预算改变",
    )
    require(evaluation["candidates"] == ["price_only", "price_plus_char_tfidf"], "候选改变")
    require(
        (evaluation["primary_metric"], evaluation["weighting"])
        == ("brier_score", "equal_target_dates"),
        "评分改变",
    )
    for key in (
        "new_test_split",
        "test_scores_requested",
        "promote_automatically",
        "search_parameters",
        "create_model_artifact",
        "include_raw_text_in_oof",
    ):
        require(evaluation[key] is False, f"协议禁止 {key}")
    for key in ("deduplicate", "allow_partial_parse", "allow_file_substitution"):
        require(source[key] is False, f"来源禁止 {key}")
    require(text["truncate_text"] is False and text["column"] == "daily_text", "原文处理改变")
    require((text["ngram_min"], text["ngram_max"]) == (2, 4), "字符范围改变")
    require(
        all(
            text[key] == value
            for key, value in generic.prototype.TEXT_PARAMETERS.items()
            if key != "ngram_range"
        ),
        "TF-IDF参数改变",
    )
    classifier = generic.prototype.build_pipeline(include_text=False).named_steps["classifier"]
    require(
        all(
            protocol["candidate"][key] == classifier.get_params()[key]
            for key in ("C", "solver", "max_iter", "random_state")
        ),
        "分类器参数改变",
    )
    require(protocol["candidate"]["direction_threshold"] == 0.5, "阈值改变")
    require(
        tuple(
            protocol["availability_assumption"][key]
            for key in ("lag_calendar_days", "available_hour", "cutoff_hour", "timezone")
        )
        == (1, 12, 23, "Asia/Shanghai"),
        "档案时间假设改变",
    )


def load_frozen_contract(project: Path) -> dict:
    """只读冻结元数据；原工作簿由后续来源函数完整验证，未通过前不能拟合。"""
    freeze_raw = (project / FREEZE_REL).read_bytes()
    freeze = prior.strict_json(freeze_raw)
    require(
        freeze["kind"] == "cmin-text-research-freeze" and freeze["status"] == "frozen",
        "必须冻结CMIN协议",
    )
    require(
        freeze["protocol_path"] == PROTOCOL_REL.as_posix()
        and freeze["preflight_path"] == PREFLIGHT_REL.as_posix(),
        "冻结路径改变",
    )
    stamp = experiment._aware_timestamp(freeze["frozen_at"], "frozen_at")
    require(stamp <= pd.Timestamp.now(tz="UTC"), "冻结时间在未来")
    paths = {PROTOCOL_REL: "protocol_sha256", PREFLIGHT_REL: "preflight_sha256", **CODE_PATHS}
    snapshots = {
        path.as_posix(): prior.checked_bytes(project / path, freeze[key]).decode("utf-8")
        for path, key in paths.items()
    }
    require(
        all(RUNTIME_HASHES[path] == freeze[key] for path, key in CODE_PATHS.items()),
        "已载入模块与冻结代码不同",
    )
    protocol = tomllib.loads(snapshots[PROTOCOL_REL.as_posix()])
    verify_protocol(protocol)
    preflight = prior.strict_json(snapshots[PREFLIGHT_REL.as_posix()].encode())
    require(
        preflight["experiment_code_sha256"] == freeze["experiment_code_sha256"]
        and preflight["nav_sha256"] == protocol["cohort"]["nav_sha256"],
        "预检算法或NAV身份改变",
    )
    require(
        preflight["samples_sha256"] == protocol["cohort"]["prefit_sample_sha256"],
        "预检样本指纹不同",
    )
    require(
        preflight["fit_executed"] is False and preflight["outcome_metrics_calculated"] is False,
        "预检不是事前身份核验",
    )
    with jsonlines.open(project / "data/research/ledger/methods.jsonl") as reader:
        methods = [
            models.Method.model_validate(row)
            for row in reader
            if row.get("method_id") == freeze["method_id"]
        ]
    require(len(methods) == 1, "方法未登记或重复")
    method = methods[0]
    require(pd.Timestamp(method.recorded_at) <= stamp, "方法登记晚于冻结")
    require(
        all(method.files.get(key) == value for key, value in snapshots.items()),
        "方法代码/协议/预检快照不同",
    )
    identity = {
        key: getattr(method, key) for key in ("name", "hypothesis", "files", "parent_method_id")
    }
    require(
        sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        == method.method_id,
        "方法身份不同",
    )
    require(
        sha256(prior.json_bytes(method.model_dump(mode="json"))).hexdigest()
        == freeze["method_snapshot_sha256"],
        "方法完整快照不同",
    )
    loaded = {}
    for key in ("source_manifest", "prior_provenance"):
        ref = freeze["artifacts"][key]
        require(
            ref["path"] == protocol["source"][key + "_path"]
            and ref["sha256"] == protocol["source"][key + "_sha256"],
            "冻结来源与协议不同",
        )
        loaded[key] = prior.strict_json(
            prior.checked_bytes(generic._path(project, ref["path"]), ref["sha256"])
        )
        models.check_temporal_integrity(loaded[key], location=key)
    manifest, previous = loaded["source_manifest"], loaded["prior_provenance"]
    require(
        manifest["format"] == "fund-research-cmin-source-manifest"
        and manifest["status"] == "completed"
        and len(manifest["sources"]) == 30,
        "原标题集合不完整",
    )
    require(previous["manifest"]["collection_manifest"] == manifest, "原标题来源与provenance不一致")
    experiment._archive_context(previous)
    old_audit = previous["manifest"]["title_archive_audit"]
    require(
        old_audit["row_count"] == protocol["source"]["expected_rows"]
        and old_audit["rows_sha256"] == protocol["source"]["expected_rows_sha256"]
        and len(old_audit["files"]) == 30,
        "原标题审计身份不同",
    )
    if "collection_manifest_path" in manifest:
        collection_manifest = prior.strict_json(
            prior.checked_bytes(
                generic._path(project, manifest["collection_manifest_path"]),
                manifest["collection_manifest_sha256"],
            )
        )
        models.check_temporal_integrity(collection_manifest, location="original_collection")
    for source in manifest["sources"]:
        require(source["commit_sha"] == protocol["source"]["commit_sha"], "来源commit不同")
        generic._path(project, source["xlsx_path"])
        require(
            experiment._aware_timestamp(source["retrieved_at"], "retrieved_at") <= stamp,
            "来源取得晚于冻结",
        )
    provenance = {
        "kind": "historical_archive",
        "retrieved_at": max(
            pd.Timestamp(item["retrieved_at"]) for item in manifest["sources"]
        ).isoformat(),
        "availability_assumption": {
            key: protocol["availability_assumption"][key]
            for key in ("lag_calendar_days", "available_hour", "timezone")
        },
        "manifest": {
            "artifacts": deepcopy(freeze["artifacts"]),
            "collection_manifest": deepcopy(manifest),
            "prior_provenance": deepcopy(previous),
        },
        "method_id": method.method_id,
        "method_snapshot_sha256": freeze["method_snapshot_sha256"],
        "freeze_sha256": sha256(freeze_raw).hexdigest(),
        "frozen_at": freeze["frozen_at"],
        **{key: freeze[key] for key in paths.values()},
        "nav_sha256": protocol["cohort"]["nav_sha256"],
    }
    experiment._archive_context(provenance)
    return {
        "protocol": protocol,
        "preflight": preflight,
        "freeze": freeze,
        "provenance": provenance,
        **loaded,
    }


def load_daily_text(project: Path, contract: dict, base_dates: pd.Series, deadline: float) -> dict:
    """全30来源通过后才准备开发日期日历行；零标题日不等于缺文件或全网无新闻。"""
    generic.collection.check_time(deadline)
    manifest = contract["source_manifest"]
    models.check_temporal_integrity(manifest, location="source_manifest")
    models.check_temporal_integrity(contract["prior_provenance"], location="prior_provenance")
    sources = [
        {**source, "xlsx_path": str(generic._path(project, source["xlsx_path"]))}
        for source in manifest["sources"]
    ]
    require(len(sources) == 30, "标题文件缺失")
    archive = titles.read_cmin_titles(sources)
    rows, audit = titles._checked_archive(archive)
    expected = contract["protocol"]["source"]
    require(
        audit["row_count"] == expected["expected_rows"]
        and audit["rows_sha256"] == expected["expected_rows_sha256"],
        "标题原行身份改变",
    )
    require(
        audit["files"] == contract["prior_provenance"]["manifest"]["title_archive_audit"]["files"],
        "标题逐源审计改变",
    )
    needed = pd.DatetimeIndex(
        experiment._date_column(base_dates, "base_nav_date").unique()
    ) - np.timedelta64(1, "D")
    require(
        len(needed) > 0
        and needed.min() >= pd.Timestamp("2018-01-01")
        and needed.max() <= pd.Timestamp("2021-12-31"),
        "来源日期超出归档日历",
    )
    needed = needed.sort_values()
    selected = rows.loc[rows.source_date.isin(needed)].copy()
    grouped = selected.groupby("source_date", sort=False)
    daily_frame = grouped.title.agg("\n".join).reindex(needed, fill_value="").to_frame("daily_text")
    daily_frame["title_count"] = grouped.size().reindex(needed, fill_value=0)
    daily_frame.index.name = "source_date"
    daily = {day.date().isoformat(): row.daily_text for day, row in daily_frame.iterrows()}
    summary = {
        "title_archive_audit": audit,
        "selected_original_rows_sha256": titles._rows_hash(selected),
        "daily_frame_sha256": experiment._frame_hash(daily_frame.reset_index()),
        "source_order": [source["repository_path"] for source in sources],
        "aggregation": contract["protocol"]["text"]["aggregation"],
        "source_row_present_semantics": expected["source_row_present"],
        "zero_day_semantics": expected["zero_record_days"],
        "days": [
            {
                "source_date": day.date().isoformat(),
                "title_count": int(row.title_count),
                "day_status": "observed_title_rows"
                if row.title_count
                else "calendar_empty_after_complete_archive",
                "text_sha256": sha256(row.daily_text.encode("utf-8")).hexdigest(),
            }
            for day, row in daily_frame.iterrows()
        ],
    }
    generic.collection.check_time(deadline)
    return {"daily": daily, "summary": summary}


def main(project: Path | None = None) -> dict:
    """只创建本轮独占结果；共用已测评估函数，失败不覆盖原研究或保留测试。"""
    project = (project or Path(__file__).resolve().parents[2]).resolve()
    run = project / RUN_REL
    output, failure, started = (
        run / f"cmin-text-{name}.json" for name in ("development", "failure", "started")
    )
    with FileLock(str(run / "cmin-text-run.lock"), timeout=0):
        require(
            not any(path.exists() for path in (output, failure, started)),
            "本轮已有运行痕迹，拒绝重跑",
        )
        began = time.monotonic()
        prior.write_exclusive(
            started,
            {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "script_sha256": RUNTIME_HASHES[SCRIPT_REL],
                "max_seconds": MAX_SECONDS,
            },
        )
        stage, contract, result = "freeze_and_sources", None, None
        try:
            with generic.collection.hard_deadline(began + MAX_SECONDS):
                contract = load_frozen_contract(project)
                stage = "price_and_fold_identity"
                prices = generic.load_price_samples(project, contract)
                stage = "all30_titles_and_archive_join"
                prepared = load_daily_text(
                    project, contract, prices.base_nav_date, began + MAX_SECONDS
                )
                contract["provenance"]["manifest"]["daily_title_text"] = prepared["summary"]
                samples = generic.attach_text(prices, prepared["daily"], contract["provenance"])
                stage = "matched_candidates"
                result = {}
                generic.evaluate(samples, contract, began + MAX_SECONDS, result_state=result)
                require(result["status"] == "completed", f"研究失败: {result['error']}")
                generic.collection.check_time(began + MAX_SECONDS)
            stage = "persist_result"
            result["elapsed_seconds"] = time.monotonic() - began
            prior.write_exclusive(output, result)
        except Exception as error:
            if result is not None:
                result.update(status="failed", comparison=None)
                if not result.get("error"):
                    result["error"] = {
                        "stage": stage,
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                if "development_feedback" in result:
                    result["development_feedback"]["status"] = (
                        "partial"
                        if any(item["oof_predictions"] for item in result.get("candidates", []))
                        else "not_started"
                    )
            prior.write_exclusive(
                failure,
                {
                    "status": "failed",
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                    "stage": stage,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "elapsed_seconds": time.monotonic() - began,
                    "provenance": contract["provenance"] if contract else None,
                    "partial_result": result,
                    "evaluation_status": "development_reuse",
                    "promotion": "no_auto_promotion",
                },
            )
            raise
    return result


if __name__ == "__main__":
    completed = main()
    print(
        json.dumps(
            {"status": completed["status"], "comparison": completed["comparison"]},
            ensure_ascii=False,
            allow_nan=False,
        )
    )
