"""从已有实验和方法账本生成只读研究索引，帮助 Codex 避免重复尝试。

summarize_experiments 复用 Pydantic 校验记录身份，支持显式实验ID筛选；不同ID的
重复实验及失败候选保持原序。_project 只提取已声明的范围、分数、决定及控制字段，
不展开逐例预测、折数据或方法源码；detail_fields 列出未展开字段以便继续查原记录。
结果与候选的指标按原字段名保存，不合并分类与金融任务，不计算排名或采用建议。
方法仅查找已登记的名称/假设；找不到时明确保留未解析状态，不猜测默认方法。
输入规范化JSON指纹覆盖全部传入记录，选中ID另列；不认证历史可用性、方法内容
真实性或独立验证。Ledger 在锁内读取后调用本函数，CLI experiment-report 输出JSON；
本模块不读文件、调用网络/模型、训练、修改账本或自动晋升。
"""

import json
from hashlib import sha256
from uuid import UUID

from pydantic import AwareDatetime, JsonValue, TypeAdapter

from .models import Method, Record

SCOPE_FIELDS = (
    "task",
    "status",
    "mode",
    "evaluation_mode",
    "evaluation_status",
    "target",
    "label",
    "point_in_time_status",
    "temporal_validation",
    "independent_validation",
    "independent_human_validation",
    "fund_return_prediction",
    "usage_restriction",
    "source_scope",
    "blindness",
    "hypothesis",
    "error",
    "feedback_status",
)
METRIC_FIELDS = (
    "metrics",
    "validation_metrics",
    "test_metrics",
    "common_metrics",
    "full_window_metrics",
    "validation_baseline_metrics",
    "test_baseline_metrics",
    "price_only_full_window",
    "validation_brier_score",
)
DECISION_FIELDS = (
    "decision",
    "adoption_decision",
    "recommendation",
    "recommendation_basis",
    "promotion",
)
CONTROL_FIELDS = (
    "auto_adoption",
    "model_exported",
    "parameters_tuned",
    "models_fit",
    "elapsed_seconds",
)


class _ExperimentRecord(Record):
    experiment_id: UUID
    recorded_at: AwareDatetime
    result: dict[str, JsonValue]


def _project(value: dict) -> dict:
    """复制指定字段，不将不存在的分数或决定填零，也不根据控制标志推断决定。"""
    groups = {
        "declared_scope": SCOPE_FIELDS,
        "metrics": METRIC_FIELDS,
        "recorded_decisions": DECISION_FIELDS,
        "controls": CONTROL_FIELDS,
    }
    output = {name: {k: value[k] for k in fields if k in value} for name, fields in groups.items()}
    shown = {k for fields in groups.values() for k in fields} | {"name", "method_id", "candidates"}
    output["detail_fields"] = sorted(set(value) - shown)
    return output


def summarize_experiments(records: list[dict], methods: list[dict], *, experiment_ids=None) -> dict:
    """返回原顺序的实验摘要；记录ID冲突、未知筛选ID和候选结构错误明确拒绝。"""
    entries = TypeAdapter(list[_ExperimentRecord]).validate_python(records)
    known_methods = TypeAdapter(list[Method]).validate_python(methods)
    ids = [e.experiment_id for e in entries]
    method_ids = [m.method_id for m in known_methods]
    if len(ids) != len(set(ids)) or len(method_ids) != len(set(method_ids)):
        raise ValueError("实验或方法记录ID不能重复")
    requested = None
    if experiment_ids is not None:
        requested = TypeAdapter(list[UUID]).validate_python(experiment_ids)
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("experiment_ids 必须非空且不重复")
        if missing := set(requested) - set(ids):
            raise ValueError(f"实验ID不存在：{', '.join(sorted(map(str, missing)))}")
    by_method = {m.method_id: m for m in known_methods}
    rows = []
    for e in entries:
        if requested is not None and e.experiment_id not in requested:
            continue
        result = e.result
        identity = result.get("method_id")
        if identity is not None and not isinstance(identity, str):
            raise ValueError("实验 method_id 必须为字符串或 null")
        method = by_method.get(identity)
        lookup = {
            "method_id": identity,
            "status": "not_declared" if identity is None else "not_found",
        }
        if method:
            lookup = {
                "status": "record_found",
                **method.model_dump(
                    include={
                        "method_id",
                        "name",
                        "hypothesis",
                        "parent_method_id",
                    }
                ),
            }
        candidates = result.get("candidates", [])
        if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
            raise ValueError("实验 candidates 必须为对象列表")
        rows.append(
            {
                "experiment_id": str(e.experiment_id),
                "recorded_at": e.recorded_at.isoformat(),
                "method": lookup,
                **_project(result),
                "candidates": [
                    {"name": c.get("name"), "method_id": c.get("method_id"), **_project(c)}
                    for c in candidates
                ],
            }
        )

    def fingerprint(value):
        return sha256(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            ).encode()
        ).hexdigest()

    return {
        "input_experiments": len(entries),
        "selected_experiments": len(rows),
        "selected_experiment_ids": [r["experiment_id"] for r in rows],
        "input_sha256": {"experiments": fingerprint(records), "methods": fingerprint(methods)},
        "hash_scope": "all supplied records; canonical JSON, not source file bytes",
        "experiments": rows,
        "interpretation": [
            "字段均为已有记录声明；缺失仍缺失，不认证独立验证、历史可见性或方法源文件。",
            "旧记录的首次留出声明只是当时状态，不能据此认定其数据现在仍未被开发使用。",
            "不同任务、样本或评估区间的分数不可直接排名；没有合并准确率或自动晋升。",
            "recorded_decisions 只显示已有决定字段；auto_adoption=false 不等于已拒绝候选。",
            "逐例数据、原协议及未展开字段仍在原实验；按 experiment_id 继续查看。",
            "只覆盖所读实验账本，不扫描研究目录中尚未登记的失败或其他运行文件。",
        ],
    }
