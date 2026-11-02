"""功能概述：在冻结后比较同案例价格与字符 TF-IDF，默认导入不执行真实研究。

主要职责：核验方法、代码、预检、来源及逐文件哈希；仅在开发截止前构造价格，
用现有档案时间守卫检查每日原文映射，再调用 text_baseline 的两个固定候选。
代码库关系：复用旧研究驱动的严格 JSON、字节核验与独占写入，复用 collection
驱动的 deadline，复用 experiment/feedback/models；没有新模型、评分或分折框架。
输入输出与副作用：main 只读冻结的44份CSV及既有NAV，独占写 started/result/failure；
无下载、方法登记、模型导出、全量重拟合或留出评分。任一已有运行痕迹阻止重跑。
时间边界：先裁NAV再构造特征，原文按前一自然日严格连接，缺任一来源失败；重复
保留、不截断。预算覆盖预检和两个候选；原型吞入失败记录的超时也阻止后续拟合。
来源结构完整和 unverified 时间判断仅允许 archive_assumption/development_reuse。
evaluate 从显式协议读取 n_splits/min_train_dates/validation_dates，缺省保持3折/120日
和 sklearn 默认等长验证窗口；显式窗口交给同一底层分折器，计划与实际
两个候选使用相同参数，日期分组、gap和purge仍由原 text_baseline.make_folds 实现。
candidate.text_logistic_c 可显式改变文本组合模型的整体正则强度，缺省1.0；
价格对照仍为1.0。结果保留底层返回的分类器和文本参数，不自行调参或校准。
"""

from __future__ import annotations

import csv
import importlib.util
import json
import time
import tomllib
from copy import deepcopy
from datetime import date, datetime, timezone
from hashlib import md5, sha256
from importlib.metadata import version
from io import BytesIO, StringIO
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
from filelock import FileLock

from fund_research import experiment, feedback, models

RUN_REL = Path("autoresearch/classic-261028-2237")
PROTOCOL_REL = Path("config/text-research-protocol.toml")
PREFLIGHT_REL = RUN_REL / "text-baseline-date-preflight.json"
SCRIPT_REL = RUN_REL / "run_text_baseline_research.py"
PROTOTYPE_REL = RUN_REL / "text_baseline.py"
HELPER_REL = RUN_REL / "run_recent_prior_research.py"
COLLECTION_REL = RUN_REL / "zenodo-collection-plan/driver.py"
CODE_PATHS = {
    SCRIPT_REL: "script_sha256",
    PROTOTYPE_REL: "prototype_sha256",
    HELPER_REL: "helper_sha256",
    COLLECTION_REL: "collection_driver_sha256",
    Path("src/fund_research/experiment.py"): "experiment_code_sha256",
    Path("src/fund_research/feedback.py"): "feedback_code_sha256",
    Path("src/fund_research/models.py"): "models_code_sha256",
}
FUNDS = ["000001", "000051", "110022", "161725"]
PRICE_COLUMNS = [
    "fund_code",
    "base_nav_date",
    "unit_nav",
    *experiment.PRICE_FEATURES,
    "target_nav_date",
    "target_return",
    "y_up",
]
MAX_SECONDS = 1800
CSV_FIELD_LIMIT = 36107933


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prototype = _module("text_research_prototype", Path(__file__).with_name(PROTOTYPE_REL.name))
prior = prototype.prior
collection = _module(
    "text_research_deadline", Path(__file__).parent / "zenodo-collection-plan/driver.py"
)
require = prior.require
RUNTIME_HASHES = dict(
    zip(
        CODE_PATHS,
        (
            sha256(Path(path).read_bytes()).hexdigest()
            for path in (
                __file__,
                prototype.__file__,
                prior.__file__,
                collection.__file__,
                experiment.__file__,
                feedback.__file__,
                models.__file__,
            )
        ),
        strict=True,
    )
)


def verify_protocol(protocol: dict) -> None:
    """检查唯一候选及时间/计算边界，文件内容与数据身份另由冻结哈希绑定。"""
    cohort, evaluation, text = protocol["cohort"], protocol["evaluation"], protocol["text"]
    require(
        cohort["fund_codes"] == FUNDS and cohort["nav"] == "data/research/title-panel/nav.csv",
        "基金或NAV路径改变",
    )
    require(
        (
            cohort["first_base_date"],
            cohort["last_target_date"],
            cohort["existing_reserved_first_base_date"],
            cohort["reserved_from"],
        )
        == ("2019-01-02", "2021-03-17", "2021-03-18", "2026-01-01"),
        "开发或保留边界改变",
    )
    require(
        (
            cohort["expected_samples"],
            cohort["expected_base_dates"],
            cohort["expected_validation_cases"],
            cohort["expected_validation_base_dates"],
        )
        == (2140, 535, 1596, 399),
        "固定案例数量改变",
    )
    require(
        protocol["source"]["file_count"] == 44 and protocol["source"]["require_all_files"] is True,
        "必须使用全部44文件",
    )
    require(
        (
            evaluation["mode"],
            evaluation["status"],
            evaluation["group_by"],
            evaluation["n_splits"],
            evaluation["gap"],
            evaluation["min_train_dates"],
            evaluation["max_seconds"],
        )
        == ("development_only", "development_reuse", "base_nav_date", 3, 1, 120, MAX_SECONDS),
        "分折、角色或预算改变",
    )
    require(evaluation["candidates"] == ["price_only", "price_plus_char_tfidf"], "候选集合改变")
    require(
        evaluation["primary_metric"] == "brier_score"
        and evaluation["weighting"] == "equal_target_dates",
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
        require(protocol["source"][key] is False, f"来源禁止 {key}")
    require(
        text["truncate_text"] is False and text["column"] == prototype.TEXT_COLUMN, "原文处理改变"
    )
    expected = {**prototype.TEXT_PARAMETERS, "ngram_range": (text["ngram_min"], text["ngram_max"])}
    require(
        expected["ngram_range"] == (2, 4)
        and all(text[key] == value for key, value in expected.items() if key != "ngram_range"),
        "TF-IDF参数改变",
    )
    classifier = prototype.build_pipeline(include_text=False).named_steps["classifier"]
    require(
        all(
            protocol["candidate"][key] == classifier.get_params()[key]
            for key in ("C", "solver", "max_iter", "random_state")
        ),
        "价格分类器参数改变",
    )
    require(protocol["candidate"]["direction_threshold"] == 0.5, "阈值改变")
    assumption = protocol["availability_assumption"]
    require(
        tuple(
            assumption[key]
            for key in ("lag_calendar_days", "available_hour", "cutoff_hour", "timezone")
        )
        == (1, 12, 23, "Asia/Shanghai"),
        "档案时间假设改变",
    )


def _path(project: Path, value: str) -> Path:
    path = Path(value)
    resolved = (path if path.is_absolute() else project / path).resolve()
    require(resolved.is_relative_to(project.resolve()), "冻结文件必须位于当前项目")
    return resolved


def load_frozen_contract(project: Path) -> dict:
    """核验冻结与方法，读取元数据但不读真实CSV或NAV。"""
    freeze_raw = (project / RUN_REL / "text-baseline-freeze.json").read_bytes()
    freeze = prior.strict_json(freeze_raw)
    require(
        freeze["kind"] == "text-baseline-research-freeze" and freeze["status"] == "frozen",
        "必须有已冻结文本协议",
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
        "日期预检算法或NAV身份改变",
    )
    require(
        preflight["samples_sha256"] == protocol["cohort"]["prefit_sample_sha256"],
        "协议样本指纹不同",
    )
    require(
        preflight["fit_executed"] is False and preflight["outcome_metrics_calculated"] is False,
        "预检不是事前身份检查",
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
        "方法代码/协议/预检快照不一致",
    )
    identity = {
        key: getattr(method, key) for key in ("name", "hypothesis", "files", "parent_method_id")
    }
    require(
        sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        == method.method_id,
        "方法身份不一致",
    )
    require(
        sha256(prior.json_bytes(method.model_dump(mode="json"))).hexdigest()
        == freeze["method_snapshot_sha256"],
        "方法完整快照改变",
    )
    artifacts = freeze["artifacts"]
    loaded = {}
    for key in ("metadata", "inventory", "source", "audit"):
        ref = artifacts[key]
        loaded[key] = prior.strict_json(
            prior.checked_bytes(_path(project, ref["path"]), ref["sha256"])
        )
        models.check_temporal_integrity(loaded[key], location=key)
    require(
        artifacts["metadata"]["sha256"] == protocol["source"]["metadata_sha256"]
        and artifacts["inventory"]["sha256"] == protocol["source"]["inventory_sha256"],
        "固定官方元数据或44清单改变",
    )
    inventory, source, audit = loaded["inventory"], loaded["source"], loaded["audit"]
    require(
        inventory["record_id"] == 17769344
        and inventory["raw_metadata_sha256"] == artifacts["metadata"]["sha256"]
        and len(inventory["files"]) == 44,
        "清单来源或数量无效",
    )
    require(
        source["status"] == "downloaded_unparsed"
        and audit["status"] == "completed_structural_audit_only"
        and audit["source_manifest_unchanged"] is True,
        "44来源未完成结构审计",
    )
    require(
        audit["source_manifest_sha256"] == artifacts["source"]["sha256"]
        and source["protocol_sha256"] == audit["protocol_sha256"],
        "来源与审计身份不同",
    )
    require(
        isinstance(artifacts["assessments"], list) and artifacts["assessments"], "缺少最终来源评估"
    )
    final_assessments = []
    for ref in artifacts["assessments"]:
        assessment = prior.strict_json(
            prior.checked_bytes(_path(project, ref["path"]), ref["sha256"])
        )
        models.check_temporal_integrity(assessment, location="source_assessment")
        if assessment.get("kind") == "zenodo-collection-research-assessment":
            require(
                assessment["record_id"] == 17769344
                and assessment["source_manifest_sha256"] == artifacts["source"]["sha256"]
                and assessment["audit_manifest_sha256"] == artifacts["audit"]["sha256"],
                "最终来源评估绑定不一致",
            )
            assessed = experiment._aware_timestamp(assessment["assessed_at"], "assessed_at")
            require(
                assessed <= stamp and assessment["archive_research_permitted"] is True,
                "来源评估未允许本次档案研究",
            )
            require(
                assessment["temporal_integrity"]["status"] == "unverified"
                and isinstance(assessment["limitations"], list)
                and assessment["limitations"]
                and isinstance(assessment["bounded_review_refs"], list)
                and assessment["bounded_review_refs"],
                "最终评估缺少限制或审阅引用",
            )
            final_assessments.append(assessment)
    require(final_assessments, "至少需要一份最终来源研究评估")
    provenance = {
        "kind": "historical_archive",
        "retrieved_at": source["completed_at"],
        "availability_assumption": {
            key: protocol["availability_assumption"][key]
            for key in ("lag_calendar_days", "available_hour", "timezone")
        },
        "manifest": {
            "artifacts": deepcopy(artifacts),
            "temporal_integrity": deepcopy(final_assessments[-1]["temporal_integrity"]),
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


def load_price_samples(project: Path, contract: dict) -> pd.DataFrame:
    """NAV先裁剪再构造特征，原完整价格/标签列逐折与事前指纹核对。"""
    protocol, preflight = contract["protocol"], contract["preflight"]
    cohort = protocol["cohort"]
    raw = prior.checked_bytes(project / cohort["nav"], cohort["nav_sha256"])
    nav = pd.read_csv(BytesIO(raw), dtype={"fund_code": str}, usecols=experiment.HISTORY_COLUMNS)
    nav = nav[experiment.HISTORY_COLUMNS]
    dates = experiment._date_column(nav["nav_date"], "nav_date")
    require((dates < pd.Timestamp(cohort["reserved_from"])).all(), "NAV包含保留年份")
    nav = nav.loc[dates <= pd.Timestamp(cohort["last_target_date"])].copy()
    require(set(nav.fund_code) == set(FUNDS), "NAV基金集合不同")
    samples = experiment.build_features(nav)
    samples = (
        samples.loc[samples.base_nav_date >= pd.Timestamp(cohort["first_base_date"])]
        .copy()
        .reset_index(drop=True)
    )
    require(list(samples.columns) == PRICE_COLUMNS, "原价格列发生改变")
    require(
        experiment._frame_hash(samples) == preflight["samples_sha256"], "完整价格/标签样本指纹改变"
    )
    require(experiment._range(samples) == preflight["sample_range"], "开发样本范围改变")
    require(
        len(samples) == cohort["expected_samples"]
        and samples.base_nav_date.nunique() == cohort["expected_base_dates"],
        "开发案例数量改变",
    )
    require((samples.groupby("base_nav_date").fund_code.nunique() == 4).all(), "不是完整四基金面板")
    # 来源标记只供日期分折函数校验；实际来源随后全44文件严格连接，不能据此拟合。
    placeholder = samples.assign(daily_text="", source_row_present=True)
    folds = prototype.make_folds(placeholder, n_splits=3, min_train_dates=120)
    require(len(preflight["folds"]) == len(folds) == 3, "计划折数不同")
    for index, ((train, validation), saved) in enumerate(
        zip(folds, preflight["folds"], strict=True), 1
    ):
        require(saved["fold_id"] == index, "折顺序改变")
        for kind, frame in (("train", train), ("validation", validation)):
            original = samples.loc[frame.index, PRICE_COLUMNS]
            require(
                experiment._range(original) == saved[kind]
                and experiment._frame_hash(original) == saved[kind + "_sha256"],
                f"第{index}折{kind}价格/标签身份改变",
            )
    require(
        sum(len(val) for _, val in folds) == cohort["expected_validation_cases"]
        and sum(val.base_nav_date.nunique() for _, val in folds)
        == cohort["expected_validation_base_dates"],
        "OOF数量改变",
    )
    return samples


def load_daily_text(project: Path, contract: dict, base_dates: pd.Series, deadline: float) -> dict:
    """核验全部原始字节及逐文件审计，严格CSV读取并只保留所需来源日原文。"""
    inventory, source, audit, freeze = (
        contract[key] for key in ("inventory", "source", "audit", "freeze")
    )
    ordered = sorted(inventory["files"], key=lambda item: item["filename"])
    names = [item["filename"] for item in ordered]
    records = {item["filename"]: item for item in source["records"]}
    reports = {item["filename"]: item for item in audit["files"]}
    pinned = {item["filename"]: item for item in freeze["raw_files"]}
    require(
        len(set(names))
        == len(source["records"])
        == len(audit["files"])
        == len(freeze["raw_files"])
        == 44
        and set(names) == set(records) == set(reports) == set(pinned),
        "固定44文件不完整或重复",
    )
    needed = {
        stamp.date().isoformat()
        for stamp in pd.to_datetime(base_dates).drop_duplicates() - np.timedelta64(1, "D")
    }
    pieces = {day: [] for day in sorted(needed)}
    expected_dates = {day.date().isoformat() for day in pd.date_range("2019-01-01", "2023-12-31")}
    old_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(CSV_FIELD_LIMIT)
        for item in ordered:
            collection.check_time(deadline)
            name = item["filename"]
            record, report_ref, pin = records[name], reports[name], pinned[name]
            require(record["status"] in {"downloaded_unparsed", "reused_unparsed"}, "来源未完成")
            require(
                _path(project, record["path"])
                == _path(project, pin["path"])
                == _path(project, report_ref["source_path"]),
                "原文路径改变",
            )
            require(
                record["sha256"] == pin["sha256"] == report_ref["source_sha256"]
                and report_ref["status"] == "completed_structural_audit_only",
                "原文或审计身份不同",
            )
            require(
                report_ref["audit_sha256"] == pin["audit_sha256"]
                and _path(project, report_ref["audit_path"]) == _path(project, pin["audit_path"]),
                "逐文件审计冻结不同",
            )
            report = prior.strict_json(
                prior.checked_bytes(_path(project, pin["audit_path"]), pin["audit_sha256"])
            )
            models.check_temporal_integrity(report, location=name)
            require(
                report["status"] == "completed_structural_audit_only"
                and report["scan_complete"] is True
                and report["source_unchanged"] is True
                and not report["errors"]
                and not report["invalid_record_count"]
                and not report["missing_dates"],
                "逐文件审计不完整",
            )
            raw = prior.checked_bytes(_path(project, pin["path"]), pin["sha256"])
            fingerprint = {"bytes": len(raw), "md5": md5(raw).hexdigest(), "sha256": pin["sha256"]}
            require(
                fingerprint == report["source_before"] == report["source_after"],
                "原文与审计字节不同",
            )
            require(
                len(raw) == record["bytes"] == item["declared_bytes"]
                and fingerprint["md5"] == record["md5"] == item["declared_md5"],
                "发布者MD5或字节数不同",
            )
            reader = csv.reader(
                StringIO(raw.decode("utf-8-sig", errors="strict"), newline=""), strict=True
            )
            require(next(reader) == ["Date", "Text"], "CSV必须严格为Date,Text")
            seen = set()
            for fields in reader:
                require(len(fields) == 2, "CSV列数不为2")
                day, text = fields
                require(
                    date.fromisoformat(day).isoformat() == day
                    and day in expected_dates
                    and day not in seen,
                    "CSV日期非法、重复或越界",
                )
                require(bool(text) and not text.isspace(), "已审计CSV出现空文本")
                seen.add(day)
                if day in needed:
                    pieces[day].append(text)
            require(
                seen == expected_dates and report["data_records"] == len(seen),
                "CSV缺失日期或审计行数不同",
            )
    finally:
        csv.field_size_limit(old_limit)
    require(all(len(values) == 44 for values in pieces.values()), "所需来源日缺少至少一份文本")
    collection.check_time(deadline)
    return {day: "\n".join(values) for day, values in pieces.items()}


def attach_text(samples: pd.DataFrame, daily: dict, provenance: dict) -> pd.DataFrame:
    """presence经原档案时间守卫检查，原文另连接，marker不进入候选特征。"""
    assumption = experiment._archive_context(provenance)
    sidecar = samples[["fund_code", "base_nav_date"]].copy()
    sidecar["source_date"] = sidecar.base_nav_date - np.timedelta64(1, "D")
    source_keys = sidecar.source_date.dt.strftime("%Y-%m-%d")
    require(set(source_keys).issubset(daily), "严格前一自然日来源缺行")
    require(all(isinstance(daily[key], str) for key in source_keys), "原文必须是字符串")
    sidecar["assumed_available_at"] = (
        sidecar.base_nav_date + np.timedelta64(12, "h")
    ).dt.tz_localize("Asia/Shanghai")
    sidecar["cutoff_at"] = (sidecar.base_nav_date + np.timedelta64(23, "h")).dt.tz_localize(
        "Asia/Shanghai"
    )
    sidecar["source_row_present"] = 1
    joined, features = experiment._add_sentiment(
        samples, sidecar, time_mode="archive_assumption", availability_assumption=assumption
    )
    require(
        features == ["source_row_present"]
        and joined.source_row_present.eq(1).all()
        and joined[["source_date", "assumed_available_at", "cutoff_at"]].notna().all().all(),
        "档案连接未完整覆盖",
    )
    joined["daily_text"] = joined.source_date.dt.strftime("%Y-%m-%d").map(daily)
    joined["source_row_present"] = True
    return prototype.validate_samples(joined)


def evaluate(
    samples: pd.DataFrame, contract: dict, deadline: float, *, result_state: dict | None = None
) -> dict:
    """两个候选使用同样本；外层可持有共享结果，以保留返回前异常时的OOF。"""
    protocol = contract["protocol"]
    n_splits = protocol["evaluation"].get("n_splits", 3)
    min_train_dates = protocol["evaluation"].get("min_train_dates", 120)
    validation_dates = protocol["evaluation"].get("validation_dates")
    folds = prototype.make_folds(
        samples,
        n_splits=n_splits,
        min_train_dates=min_train_dates,
        validation_dates=validation_dates,
    )
    planned = [
        {
            "train": experiment._range(train),
            "validation": experiment._range(val),
            "baseline_p_up": float(train.groupby("target_nav_date").y_up.mean().mean()),
        }
        for train, val in folds
    ]
    result = result_state if result_state is not None else {}
    result.update(
        {
            "status": "failed",
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "evaluation_mode": "development_only",
            "evaluation_status": "development_reuse",
            "promotion": "no_auto_promotion",
            "heldout_status": "reserved_not_evaluated",
            "sentiment_time_mode": "archive_assumption",
            "point_in_time_status": "historical_assumptions_unverified",
            "usage_restriction": "archival_research_only",
            "method_id": contract["provenance"]["method_id"],
            "code_hash": contract["provenance"]["script_sha256"],
            "provenance": deepcopy(contract["provenance"]),
            "protocol": deepcopy(protocol),
            "data_hashes": {
                "price_samples": contract["preflight"]["samples_sha256"],
                "model_samples": experiment._frame_hash(samples),
            },
            "split": {
                "development": experiment._range(samples),
                "test": {
                    "first_base_date": protocol["cohort"]["existing_reserved_first_base_date"]
                },
                "new_test_split": False,
            },
            "validation_folds": planned,
            "development_feedback": {
                "evaluation_role": "out_of_fold_development",
                "independent_test": False,
                "direction_threshold": 0.5,
                "status": "not_started",
                "features_included": False,
                "feature_stage": None,
            },
            "candidates": [],
            "references": None,
            "comparison": None,
            "error": None,
            "versions": {
                name: version(name) for name in ("scikit-learn", "numpy", "pandas", "scipy")
            },
        }
    )
    try:
        for include_text in (False, True):
            collection.check_time(deadline)
            output = prototype.evaluate_development(
                samples,
                n_splits=n_splits,
                min_train_dates=min_train_dates,
                validation_dates=validation_dates,
                include_text=include_text,
                text_logistic_c=protocol.get("candidate", {}).get("text_logistic_c", 1.0)
                if include_text
                else 1.0,
            )
            complete = output["status"] == "completed"
            candidate = {
                "name": output["candidate"],
                "status": "completed" if complete else "failed",
                "feedback_status": "completed"
                if complete
                else "partial"
                if output["oof_predictions"]
                else "not_started",
                "feature_columns": experiment.PRICE_FEATURES
                + (["daily_text"] if include_text else []),
                "oof_predictions": output["oof_predictions"],
                "folds": output["folds"],
                "validation_metrics": output["validation_metrics"],
                "classifier_parameters": output["classifier_parameters"],
                "text_parameters": output["text_parameters"],
                "error": output["error"],
            }
            result["candidates"].append(candidate)
            result["development_feedback"]["status"] = (
                "partial"
                if any(item["oof_predictions"] for item in result["candidates"])
                else "not_started"
            )
            collection.check_time(deadline)
            require(complete, f"{candidate['name']}候选失败: {output['error']}")
            require(
                [
                    {key: fold[key] for key in ("train", "validation", "baseline_p_up")}
                    for fold in output["folds"]
                ]
                == planned,
                "原型折与预检不同",
            )
            if result["references"] is None:
                result["references"] = output["references"]
            else:
                require(result["references"] == output["references"], "候选参照不同")
        first, second = result["candidates"]
        keys = ("fund_code", "base_nav_date", "target_nav_date", "y_up", "target_return", "fold_id")
        require(
            [[row[key] for key in keys] for row in first["oof_predictions"]]
            == [[row[key] for key in keys] for row in second["oof_predictions"]],
            "两个候选案例/标签不一致",
        )
        result["status"] = "completed"
        result["development_feedback"]["status"] = "completed"
        summary = feedback.summarize_development_cases(result)
        require(summary["status"] == "completed" and not summary["partial"], "开发反馈不完整")
        for candidate, report in zip(result["candidates"], summary["candidates"], strict=True):
            candidate["per_fund_validation_metrics"] = report["by_fund"]
        score = second["validation_metrics"]["brier_score"]
        result["comparison"] = {
            "brier_minus_price_only": score - first["validation_metrics"]["brier_score"],
            "brier_minus_training_frequency": score
            - result["references"]["training_up_frequency"]["brier_score"],
            "brier_minus_constant_half": score
            - result["references"]["constant_half"]["brier_score"],
            "independent_evidence": False,
            "auto_adoption": False,
        }
        collection.check_time(deadline)
    except Exception as error:
        result["status"] = "failed"
        result["comparison"] = None
        result["development_feedback"]["status"] = (
            "partial"
            if any(item["oof_predictions"] for item in result["candidates"])
            else "not_started"
        )
        result["error"] = {"error_type": type(error).__name__, "message": str(error)}
    try:
        return prior.strict_json(prior.json_bytes(result))
    except Exception as error:
        result.update(
            status="failed",
            comparison=None,
            error={
                "stage": "serialization",
                "error_type": type(error).__name__,
                "message": str(error),
            },
        )
        result["development_feedback"]["status"] = (
            "partial"
            if any(item["oof_predictions"] for item in result["candidates"])
            else "not_started"
        )
        return result


def main(project: Path | None = None) -> dict:
    """运行痕迹独占；任何预检/拟合失败另存证据，未有真实冻结时禁止执行。"""
    project = (project or Path(__file__).resolve().parents[2]).resolve()
    run = project / RUN_REL
    output, failure, started = (
        run / name
        for name in (
            "text-baseline-development.json",
            "text-baseline-failure.json",
            "text-baseline-started.json",
        )
    )
    with FileLock(str(run / "text-baseline-run.lock"), timeout=0):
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
            with collection.hard_deadline(began + MAX_SECONDS):
                contract = load_frozen_contract(project)
                stage = "price_and_fold_identity"
                prices = load_price_samples(project, contract)
                stage = "all44_raw_text_and_archive_join"
                daily = load_daily_text(
                    project, contract, prices.base_nav_date, began + MAX_SECONDS
                )
                samples = attach_text(prices, daily, contract["provenance"])
                stage = "matched_candidates"
                result = {}
                evaluate(samples, contract, began + MAX_SECONDS, result_state=result)
                require(result["status"] == "completed", f"研究失败: {result['error']}")
                collection.check_time(began + MAX_SECONDS)
            stage = "persist_result"
            result["elapsed_seconds"] = time.monotonic() - began
            prior.write_exclusive(output, result)
        except Exception as error:
            if result is not None:
                result["status"] = "failed"
                result["comparison"] = None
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
