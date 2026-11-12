"""汇总已保存的动作与观点案例，供 Codex 将多批小样本交给同一评分入口。

HashedFile、ReviewInput、ReviewRequest 用 Pydantic 固定文件引用、执行说明和比较步长。
review_action_files 从请求文件所在目录解析引用并核对原字节哈希，保存各例原协议、
案例与执行来源。expected_method_id 是调用者审核原执行绑定后提供的标识。
_case 核对结果身份、训练日期声明、动作符号、五列概率与原单例评分；历史来源和
旧执行指纹的认证由引用的审阅材料说明。_scores 复用 experiment._metrics，
按目标日等权评分；同日多个基金共同分享当日权重。
_action_context 核对动作对象、依据与时间口径；结果携带上下文时与案例逐字段比较。
_outlook_context 复用 AnnotationInput 核对观点身份、连续方向、语境和范围；结果须
保存完整上下文及实际使用的polarity字段。signal_kind在案例行及分组评分中保留，
同类案例按目标日重新等权；同日跨类共享的日期在各组中分别出现。
旧观点协议的relation_basis文字按说明材料保留并标明身份；结构化列表继续与案例
核对，结果中的观点上下文始终使用完整结构化列表。
_cutoff 将缺省或null解释为基准日，显式日期继续采用原日期校验。
ArchiveCaseWindow复核案例、协议及结果的开发目标上限，缺省沿用2026年前范围。
gold_asset_proxy保留黄金资产代理身份，与其他代理使用相同的对象和依据校验。
summarize_action_cases 保留逐例得失、逐目标日移除结果及恒定加减步长对照；概率列
比较复用 probability_contrast。相同基金目标日重复时要求调用者先明确比较单位。
CLI action-case-review 仅输出严格 JSON。输入文件与源码指纹只读，现有预测、模型、
净值与账本保持原状态。所有结果定位为 development_reuse，方法采用由后续研究决定。
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import Field, StringConstraints

from .experiment import _metrics
from .feedback import _day, _number
from .models import ArchiveCaseWindow, Record
from .probability_contrast import summarize_probability_contrasts
from .sentiment import AnnotationInput

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
SAVED = (
    "price_only",
    "price_plus_directional",
    "price_plus_contrarian",
    "training_up_frequency",
    "constant_half",
)
CONTROLS = ("constant_shift_down", "constant_shift_up")
TOLERANCE = 1e-8


class HashedFile(Record):
    path: Text
    sha256: Digest


class ReviewInput(Record):
    name: Text
    result: HashedFile
    case: HashedFile
    protocol: HashedFile
    provenance: list[HashedFile] = Field(min_length=1)
    expected_method_id: Text
    execution_history: Text


class ReviewRequest(Record):
    evaluation_status: Literal["development_reuse"]
    selection_basis: Text
    probability_step: float = Field(strict=True, gt=0, le=1, allow_inf_nan=False)
    inputs: list[ReviewInput] = Field(min_length=1)


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是对象")
    return value


def _scores(rows):
    return {
        name: _metrics(
            pd.Series([row["y_up"] for row in rows]),
            np.array([row[name] for row in rows]),
            pd.Series([row["target_nav_date"] for row in rows]),
        )
        for name in (*SAVED, *CONTROLS)
    }


def _cutoff(value, base):
    return base if value is None else _day(value, "cutoff_date")


def _action_context(value, base):
    _object(value, "action_context")
    action = value.get("action")
    if action not in ("buy", "sell"):
        raise ValueError("动作须为 buy 或 sell")
    scope = value.get("action_scope", "fund_product")
    if scope not in (
        "fund_product",
        "sector_stock_proxy",
        "tracked_index_proxy",
        "gold_asset_proxy",
    ):
        raise ValueError("动作范围无效")
    target, basis = value.get("action_target"), value.get("relation_basis", [])
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise ValueError("动作对象须为有效文字或null")
    if not isinstance(basis, list) or any(not isinstance(x, str) or not x.strip() for x in basis):
        raise ValueError("关联依据须为有效文字列表")
    if scope != "fund_product" and (target is None or not basis):
        raise ValueError("代理动作须保留对象及关联依据")
    policy = value.get("timestamp_policy", "publication_required")
    if policy not in ("publication_required", "displayed_time_archive_assumption"):
        raise ValueError("时间口径无效")
    return {
        "action": action,
        "action_scope": scope,
        "action_target": target,
        "relation_basis": basis,
        "timestamp_policy": policy,
        "cutoff_date": str(_cutoff(value.get("cutoff_date"), base).date()),
    }


def _outlook_context(value, base, fund, evidence_id):
    """复用标注契约核对观点上下文，保留调用者的语义与时间解释。"""
    _object(value, "outlook_context")
    raw = _object(value.get("annotation"), "annotation")
    _number(raw.get("polarity"), "polarity")
    annotation = AnnotationInput.model_validate(raw)
    if (
        annotation.fund_code != fund
        or not isinstance(evidence_id, str)
        or not evidence_id.strip()
        or annotation.evidence_id != evidence_id
    ):
        raise ValueError("观点标注的基金及证据须与案例一致")
    if (
        not annotation.method_id.strip()
        or not annotation.rationale.strip()
        or not annotation.contexts
        or any(context.target is None for context in annotation.contexts)
    ):
        raise ValueError("观点须保留方法、理由及含明确对象的原句语境")
    scope, basis = value.get("outlook_scope"), value.get("relation_basis")
    if scope not in (
        "fund_product",
        "sector_stock_proxy",
        "tracked_index_proxy",
        "gold_asset_proxy",
    ):
        raise ValueError("观点范围无效")
    if (
        not isinstance(basis, list)
        or not basis
        or any(not isinstance(x, str) or not x.strip() for x in basis)
    ):
        raise ValueError("观点关联依据须为非空有效文字列表")
    policy = value.get("timestamp_policy", "publication_required")
    if policy not in ("publication_required", "displayed_time_archive_assumption"):
        raise ValueError("时间口径无效")
    return {
        "annotation": annotation.model_dump(mode="json"),
        "outlook_scope": scope,
        "relation_basis": basis,
        "timestamp_policy": policy,
        "cutoff_date": str(_cutoff(value.get("cutoff_date"), base).date()),
    }


def _case(item: dict, step: float):
    """核对单例结果及其显式元数据，返回用于算术比较的新行。"""
    result, case, protocol = (_object(item[key], key) for key in ("result", "case", "protocol"))
    if (
        result.get("status") != "completed"
        or result.get("evaluation_status") != "development_reuse"
    ):
        raise ValueError("案例回顾需要 completed development_reuse 结果")
    if (
        not isinstance(item.get("expected_method_id"), str)
        or not item["expected_method_id"].strip()
        or result.get("method_id") != item["expected_method_id"]
    ):
        raise ValueError("结果 method_id 与已审阅的标识不一致")
    kind = protocol.get("signal_kind")
    if (
        kind not in ("self_reported_action", "annotated_outlook")
        or result.get("signal_kind", "self_reported_action") != kind
    ):
        raise ValueError("协议与结果须声明一致的动作或观点信号")
    if protocol.get("selection_closed") is not True:
        raise ValueError("案例协议须声明 selection_closed")
    if _number(protocol.get("probability_step"), "probability_step") != step:
        raise ValueError("所有案例须使用请求指定的同一步长")
    predictions = result.get("development_predictions")
    if not isinstance(predictions, list) or len(predictions) != 1:
        raise ValueError("每个案例结果须有一条 development_predictions")
    original = _object(predictions[0], "prediction")
    fund = original.get("fund_code")
    if not isinstance(fund, str) or not fund.strip() or fund != case.get("fund_code"):
        raise ValueError("结果与案例基金不一致")
    if result.get("fund_code") != fund:
        raise ValueError("结果顶层基金与预测基金不一致")
    base = _day(original.get("base_nav_date"), "base_nav_date")
    target = _day(original.get("target_nav_date"), "target_nav_date")
    cutoff = _cutoff(case.get("cutoff_date"), base)
    if not base <= cutoff < target:
        raise ValueError("日期要求 base ≤ cutoff < target")
    if case.get("base_date") != str(base.date()) or case.get("target_date") != str(target.date()):
        raise ValueError("结果与案例日期不一致")
    windows = [
        ArchiveCaseWindow(
            base_date=base.date(),
            target_date=target.date(),
            development_target_before=value.get("development_target_before", "2026-01-01"),
        )
        for value in (case, protocol, result)
    ]
    if any(window != windows[0] for window in windows[1:]):
        raise ValueError("案例、协议与结果开发日期上限不一致")
    for key in ("fund_code", "base_date", "target_date"):
        if key in protocol and protocol[key] != case.get(key):
            raise ValueError(f"协议与案例 {key} 不一致")
    if "cutoff_date" in protocol and _cutoff(protocol["cutoff_date"], base) != cutoff:
        raise ValueError("协议与案例 cutoff_date 不一致")
    first = _day(result.get("training_first_base"), "training_first_base")
    last = _day(result.get("training_last_target"), "training_last_target")
    if not first < last < base:
        raise ValueError("训练范围须满足 first_base < last_target < base")
    count = result.get("training_rows")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("training_rows 必须为正整数")
    if kind == "self_reported_action":
        context = _action_context(case, base)
        if (
            "action_context" in result
            and _action_context(result["action_context"], base) != context
        ):
            raise ValueError("结果与案例动作上下文不一致")
        sign = 1 if context["action"] == "buy" else -1
        signal_fields = {key: context[key] for key in ("action", "action_scope")}
        scope = context["action_scope"]
        protocol_keys = (
            "action",
            "action_scope",
            "action_target",
            "relation_basis",
            "timestamp_policy",
        )
    else:
        context = _outlook_context(case, base, fund, case.get("evidence_id"))
        if (
            _outlook_context(result.get("outlook_context"), base, fund, case.get("evidence_id"))
            != context
        ):
            raise ValueError("结果与案例观点上下文不一致")
        if (
            result.get("annotation_field_used") != "polarity"
            or result.get("annotation_method_status") != "caller_supplied_reference"
        ):
            raise ValueError("观点结果须保留polarity消费字段及方法引用身份")
        sign = context["annotation"]["polarity"]
        scope = context["outlook_scope"]
        signal_fields = {"outlook_scope": scope}
        protocol_keys = ("outlook_scope", "relation_basis", "timestamp_policy", "annotation")
    for key in protocol_keys:
        if key not in protocol:
            continue
        declared = protocol[key]
        if kind == "annotated_outlook" and key == "relation_basis" and isinstance(declared, str):
            if not declared.strip():
                raise ValueError("协议关联说明须含有效文字")
            signal_fields["protocol_relation_basis_status"] = "narrative_provenance"
            signal_fields["protocol_relation_basis_note"] = declared
            continue
        if key == "annotation":
            declared = _outlook_context(
                {**case, "annotation": declared}, base, fund, case.get("evidence_id")
            )["annotation"]
        if declared != context[key]:
            raise ValueError(f"协议与案例 {key} 不一致")
    if _number(original.get("mean_label"), "mean_label") != sign:
        raise ValueError("保存信号与案例方向不一致")
    label = _number(original.get("y_up"), "y_up")
    if label not in (0, 1):
        raise ValueError("y_up 必须为0或1")
    row = {
        "name": item["name"],
        "fund_code": fund,
        "base_nav_date": str(base.date()),
        "target_nav_date": str(target.date()),
        "y_up": int(label),
        "signal_kind": kind,
        "signal_value": sign,
        "signal_scope": scope,
        **signal_fields,
        **{name: _number(original.get(name), name, probability=True) for name in SAVED},
    }
    if any("development_target_before" in value for value in (case, protocol, result)):
        row["development_target_before"] = windows[0].development_target_before.isoformat()
    for name, direction in (("price_plus_directional", sign), ("price_plus_contrarian", -sign)):
        expected = float(np.clip(row["price_only"] + direction * step, 0, 1))
        if abs(row[name] - expected) > TOLERANCE:
            raise ValueError(f"{name} 与保存的信号修正规则不一致")
    if row["constant_half"] != 0.5:
        raise ValueError("constant_half 须为0.5")
    row.update(
        constant_shift_down=float(np.clip(row["price_only"] - step, 0, 1)),
        constant_shift_up=float(np.clip(row["price_only"] + step, 0, 1)),
    )
    common = _object(result.get("common_metrics"), "common_metrics")
    for name, calculated in _scores([row]).items():
        if name in CONTROLS:
            continue
        saved = _object(common.get(name), f"common_metrics.{name}")
        if saved.get("weighting") != "equal_target_dates":
            raise ValueError("原评分须声明 equal_target_dates")
        for key, value in calculated.items():
            if key == "weighting":
                continue
            if abs(_number(saved.get(key), key) - value) > TOLERANCE:
                raise ValueError(f"原评分 {name}.{key} 与保存概率不一致")
    return row


def summarize_action_cases(items: list[dict], *, probability_step: float) -> dict:
    """消费已加载的案例，按日汇总，并保留单例与逐日移除的得分。"""
    step = _number(probability_step, "probability_step", probability=True)
    if not step or not isinstance(items, list) or not items:
        raise ValueError("需要非空案例列表和正步长")
    rows, seen, names = [], set(), set()
    for item in items:
        _object(item, "input")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("案例名称须非空且唯一")
        names.add(name)
        row = _case(item, step)
        identity = (row["fund_code"], row["target_nav_date"])
        if identity in seen:
            raise ValueError("同基金目标日重复，请先明确比较单位")
        seen.add(identity)
        rows.append(row)
    dates = sorted({row["target_nav_date"] for row in rows})
    per_case = {}
    for row in rows:
        scores = _scores([row])
        for score in scores.values():
            score["delta_brier_vs_price"] = (
                score["brier_score"] - scores["price_only"]["brier_score"]
            )
        per_case[row["name"]] = scores
    return {
        "status": "completed",
        "evaluation_status": "development_reuse",
        "fit_count": 0,
        "probability_step": step,
        "rows": rows,
        "candidate_names": [*SAVED, *CONTROLS],
        "aggregate": _scores(rows),
        "by_signal_kind": {
            kind: {
                "case_names": [row["name"] for row in group],
                "target_dates": sorted({row["target_nav_date"] for row in group}),
                "aggregate": _scores(group),
                "outcome_counts": {
                    "up": sum(row["y_up"] for row in group),
                    "not_up": sum(1 - row["y_up"] for row in group),
                },
            }
            for kind in sorted({row["signal_kind"] for row in rows})
            for group in [[row for row in rows if row["signal_kind"] == kind]]
        },
        "per_case": per_case,
        "target_dates": dates,
        "changed_from_price": {
            name: {
                "rows": sum(abs(row[name] - row["price_only"]) > 1e-12 for row in rows),
                "target_dates": len(
                    {
                        row["target_nav_date"]
                        for row in rows
                        if abs(row[name] - row["price_only"]) > 1e-12
                    }
                ),
            }
            for name in (*SAVED[1:], *CONTROLS)
        },
        "outcome_counts": {
            "up": sum(row["y_up"] for row in rows),
            "not_up": sum(1 - row["y_up"] for row in rows),
        },
        "leave_one_target_date_out": {
            day: _scores([row for row in rows if row["target_nav_date"] != day])
            if len(dates) > 1
            else None
            for day in dates
        },
        "probability_contrasts": summarize_probability_contrasts(
            {"evaluation_status": "development_reuse", "development_predictions": rows},
            [*SAVED, *CONTROLS],
        ),
        "checks": {"saved_score_tolerance": TOLERANCE, "training_boundary": "declared_metadata"},
        "decision": "Development feedback; adoption awaits broader source and date comparisons.",
    }


def review_action_files(request_file: Path) -> dict:
    """核对请求及文件指纹，再生成只读报告；路径相对请求文件所在目录。"""
    payload = request_file.read_bytes()
    request = ReviewRequest.model_validate_json(payload)
    cache = {}

    def read(ref: HashedFile):
        path = (request_file.parent / ref.path).resolve()
        if path not in cache:
            cache[path] = path.read_bytes()
        value = cache[path]
        if sha256(value).hexdigest() != ref.sha256:
            raise ValueError(f"文件哈希不一致：{ref.path}")
        return value

    items, contexts = [], []
    for selected in request.inputs:
        loaded = {
            key: _object(json.loads(read(getattr(selected, key))), key)
            for key in ("result", "case", "protocol")
        }
        for ref in selected.provenance:
            read(ref)
        items.append(
            {**loaded, "name": selected.name, "expected_method_id": selected.expected_method_id}
        )
        contexts.append(
            {
                "input": selected.model_dump(),
                "case": loaded["case"],
                "protocol": loaded["protocol"],
                "result_context": {
                    key: value
                    for key, value in loaded["result"].items()
                    if key
                    not in {
                        "development_predictions",
                        "full_window_price_predictions",
                        "common_metrics",
                        "price_only_full_window",
                    }
                },
            }
        )
    report = summarize_action_cases(items, probability_step=request.probability_step)
    report.update(
        selection_basis=request.selection_basis,
        source_sha256=sha256(payload).hexdigest(),
        contexts=contexts,
        diagnostic_method={
            "binding": "file_bytes_and_caller_reviewed_method_id",
            "code_sha256": {
                name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in (
                    "action_review.py",
                    "experiment.py",
                    "feedback.py",
                    "probability_contrast.py",
                    "models.py",
                    "sentiment.py",
                )
            },
        },
    )
    return json.loads(json.dumps(report, ensure_ascii=False, allow_nan=False))
