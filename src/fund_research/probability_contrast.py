"""只读比较已保存开发案例中的显式概率列，不计算准确率或证明模型等价。

summarize_probability_contrasts 接收 development_predictions 和至少两个不同列名；
复用 feedback._day/_number 校验日期与有限概率，以基金、基础日、目标日唯一定位行。
缺失键或 null 保留为缺失，不填零；_pair 复用 numpy 在两列共同已知行上比较输出，
分别报告严格相等、绝对差不超过1e-12、方向变化及各自缺失范围。空交集不判相等。
CLI probability-report --compare-column 调用本入口；默认的 OOF 报告入口不变。
仅接受显式 development_reuse/development_only 声明，不补造验证折、不读测试预测。
诊断指纹读取本文件和 feedback.py；除此之外不读文件，不联网、训练或写账本。
输出相同仅描述所选已保存案例，不证明方法机制相同、全文被使用或历史时点可用。
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from .feedback import _day, _number

_ABS_TOLERANCE = 1e-12
_KEYS = ("fund_code", "base_nav_date", "target_nav_date")
_RESERVED_COLUMNS = {*_KEYS, "y_up", "target_return"}


def _pair(left: str, right: str, values: dict[str, np.ndarray], dates: np.ndarray) -> dict:
    """在原行共同非缺失位置比较两列，不按分数或方向筛选行。"""
    a, b = values[left], values[right]
    known_a, known_b = ~np.isnan(a), ~np.isnan(b)
    common = known_a & known_b
    count = int(common.sum())
    output = {
        "left": left,
        "right": right,
        "common_rows": count,
        "common_target_dates": int(len(np.unique(dates[common]))),
        "left_only_rows": int((known_a & ~known_b).sum()),
        "right_only_rows": int((known_b & ~known_a).sum()),
        "both_missing_rows": int((~known_a & ~known_b).sum()),
        "covers_all_input_rows": bool(common.all()),
        "comparison_status": "compared" if count else "no_common_probabilities",
        "exactly_equal_on_common_rows": None,
        "close_on_common_rows": None,
        "exact_equal_rows": 0,
        "close_rows": 0,
        "different_direction_rows": 0,
        "max_absolute_difference": None,
        "mean_absolute_difference": None,
    }
    if count:
        differences = np.abs(a[common] - b[common])
        exact, close = differences == 0, differences <= _ABS_TOLERANCE
        output.update(
            exactly_equal_on_common_rows=bool(exact.all()),
            close_on_common_rows=bool(close.all()),
            exact_equal_rows=int(exact.sum()),
            close_rows=int(close.sum()),
            different_direction_rows=int(((a[common] >= 0.5) != (b[common] >= 0.5)).sum()),
            max_absolute_difference=float(differences.max()),
            mean_absolute_difference=float(differences.mean()),
        )
    return output


def summarize_probability_contrasts(result: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """比较显式开发概率列；只验证行身份与数值，不认证时间切分或来源声明。"""
    if (
        not isinstance(result, dict)
        or not isinstance(result.get("evaluation_status"), str)
        or result["evaluation_status"] not in {"development_reuse", "development_only"}
    ):
        raise ValueError("概率列对照要求显式 development_reuse 或 development_only 声明")
    if (
        not isinstance(columns, list)
        or len(columns) < 2
        or any(
            not isinstance(name, str) or not name.strip() or name in _RESERVED_COLUMNS
            for name in columns
        )
        or len(set(columns)) != len(columns)
    ):
        raise ValueError(
            "compare-column 必须指定至少两个不同的非空概率列名，不能使用身份或结果标签列"
        )
    rows = result.get("development_predictions")
    if not isinstance(rows, list) or not rows:
        raise ValueError("概率列对照需要非空 development_predictions")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("development_predictions 每行必须是对象")
    for name in columns:
        if not any(name in row for row in rows):
            raise ValueError(f"概率列 {name} 在全部案例中均不存在")
    normalized, seen = [], set()
    for row in rows:
        fund = row.get("fund_code")
        if not isinstance(fund, str) or not fund.strip():
            raise ValueError("fund_code 必须为非空字符串")
        base = _day(row.get("base_nav_date"), "base_nav_date")
        target = _day(row.get("target_nav_date"), "target_nav_date")
        if base >= target:
            raise ValueError("目标日期必须晚于基础日期")
        key = (fund, str(base.date()), str(target.date()))
        if key in seen:
            raise ValueError("同基金、基础日和目标日的案例不能重复")
        seen.add(key)
        item = dict(zip(_KEYS, key, strict=True))
        for name in columns:
            value = row.get(name)
            item[name] = None if value is None else _number(value, name, probability=True)
        normalized.append(item)
    values = {name: np.array([row[name] for row in normalized], dtype=float) for name in columns}
    dates = np.array([row["target_nav_date"] for row in normalized])
    output = {
        "report_kind": "observed_development_probability_column_contrasts",
        "input_status": result.get("status"),
        "context": {
            name: result[name]
            for name in (
                "method_id",
                "evaluation_status",
                "point_in_time_status",
                "blindness",
                "source_scope",
            )
            if name in result
        },
        "input_rows": len(normalized),
        "input_target_dates": int(len(np.unique(dates))),
        "columns": columns.copy(),
        "column_coverage": {
            name: {
                "known_rows": int((~np.isnan(values[name])).sum()),
                "missing_rows": int(np.isnan(values[name]).sum()),
            }
            for name in columns
        },
        "pairs": [_pair(a, b, values, dates) for a, b in combinations(columns, 2)],
        "selected_rows_sha256": hashlib.sha256(
            json.dumps(normalized, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "diagnostic_method": {
            "name": "observed_probability_column_contrasts",
            "case_keys": list(_KEYS),
            "absolute_tolerance": _ABS_TOLERANCE,
            "relative_tolerance": 0,
            "direction_threshold": 0.5,
            "difference_weighting": "equal_observed_rows; no performance scoring",
            "contrast_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "validation_code_sha256": hashlib.sha256(
                Path(__file__).with_name("feedback.py").read_bytes()
            ).hexdigest(),
        },
        "notes": [
            "只比较显式指定的已保存概率列；未认证它们的生成过程、训练截止或历史可用性。",
            "共同案例相同不代表全部输入覆盖；无共同概率时不判断相同，缺失不填零。",
            "精确相同与绝对差不超过1e-12分别报告；数值接近也可能跨越0.5方向阈值。",
            "输出相同不证明方法机制相同；输出不同也不证明文本有效，不据此排名、校准或采用方法。",
            "开发资料及部分失败记录不属于独立测试或前向验证；本报告不读取标签、收益或测试预测。",
        ],
    }
    try:
        return json.loads(json.dumps(output, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("概率对照上下文不能严格 JSON 序列化") from exc
