# 功能概述：将已有逐基金归一净值文件交接至版本存储。
# 主要职责：handoff_snapshots 逐基金核对文件声明、哈希和范围，报告成功、失败和阻塞。
# 代码库关系：复用 versioned_nav_store 的锁、持久化同步和版本链。
# 成功文件写入共享版本账本；失败声明只随返回值交接，调用方需保存。
# 文件为归一 CSV；原始 HTTP 和来源真实性未知，不生成预测或订单。

import json
import re

from .paper import _instant
from .versioned_nav_store import record_snapshot


def handoff_snapshots(ledger, sources, *, allowed_funds, cutoff):
    """记录显式提供的各基金文件，保留独立结果及真实完成上界。"""
    cutoff = _instant(cutoff)
    if not isinstance(allowed_funds, (list, tuple)) or not allowed_funds:
        raise ValueError("unique allowed funds required")
    if any(not isinstance(x, str) or not re.fullmatch(r"[0-9]{6}", x) for x in allowed_funds):
        raise ValueError("invalid allowed fund")
    if len(set(allowed_funds)) != len(allowed_funds):
        raise ValueError("unique allowed funds required")
    if not isinstance(sources, list):
        raise ValueError("sources must be a list")
    ids = [s.get("fund_code") for s in sources if isinstance(s, dict)]
    if (
        len(ids) != len(sources)
        or any(not isinstance(x, str) or x not in allowed_funds for x in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("sources must have unique allowed fund identities")
    results = []
    for item in sources:
        fund = item["fund_code"]
        row = dict(
            fund_code=fund,
            status="unknown",
            cutoff_status="unknown",
            data_kind="normalized_csv",
            raw_http="unknown",
            source_authentication="unknown",
        )
        try:
            if "failure" in item:
                if set(item) != {"fund_code", "failure"} or not isinstance(item["failure"], dict):
                    raise ValueError("invalid failure declaration")
                failure = item["failure"]
                if set(failure) != {
                    "stage",
                    "reason",
                    "started_at",
                    "completed_at",
                    "source",
                    "parameters",
                }:
                    raise ValueError("invalid failure fields")
                if any(
                    not isinstance(failure[key], str) or not failure[key].strip()
                    for key in ("stage", "reason", "source", "started_at", "completed_at")
                ) or not isinstance(failure["parameters"], dict):
                    raise ValueError("invalid failure values")
                started = _instant(failure["started_at"])
                completed = _instant(failure["completed_at"])
                if started > completed or completed > _instant(ledger.clock()):
                    raise ValueError("invalid failure times")
                # 复制 JSON 声明，确保结果可序列化并保留实际输入。
                failure = json.loads(json.dumps(failure, allow_nan=False))
                row.update(
                    status="failed",
                    cutoff_status="not_applicable",
                    data_kind="not_available",
                    failure=failure,
                    failure_time_authentication="caller_declared",
                    completed_after_cutoff=completed > cutoff,
                )
                results.append(row)
                continue
            if set(item) != {"fund_code", "path", "sha256", "observed_at", "source"}:
                raise ValueError("invalid source fields")
            if not isinstance(item["sha256"], str) or not re.fullmatch(
                r"[a-f0-9]{64}", item["sha256"]
            ):
                raise ValueError("invalid snapshot sha256")
            result = record_snapshot(
                ledger,
                item["path"],
                observed_at=item["observed_at"],
                source=item["source"],
                deadline=cutoff,
                expected_sha256=item["sha256"],
                expected_fund=fund,
            )
            row.update(
                status="recorded",
                cutoff_status="on_time",
                created=result["created"],
                snapshot_sha256=result["event"]["snapshot_sha256"],
                snapshot_path=result["event"]["snapshot_path"],
                source=result["event"]["source"],
                snapshot_completed_at=result["event"]["snapshot_completed_at"],
                event_completed_at=result["receipt"]["observed_at"],
                event_id=result["event"]["event_id"],
                receipt_id=result["receipt"]["receipt_id"],
                observed_at=result["event"]["observed_at"],
                observation_time_authentication="caller_declared",
            )
        except (ValueError, OSError, KeyError, TypeError) as exc:
            row["reason"] = f"{type(exc).__name__}: {exc}"
            if str(exc) == "observation incomplete or invalid":
                row["reason_code"] = "blocked_by_incomplete_or_invalid_chain"
            if str(exc) in {
                "original observation was late",
                "snapshot completion time invalid or late",
                "event completed late",
            }:
                row["cutoff_status"] = "late"
        results.append(row)
    for fund in allowed_funds:
        if fund not in ids:
            results.append(
                dict(
                    fund_code=fund,
                    status="unknown",
                    cutoff_status="unknown",
                    reason="source_missing",
                    data_kind="normalized_csv",
                    raw_http="unknown",
                    source_authentication="unknown",
                )
            )
    return dict(
        cutoff=cutoff.isoformat(), results=results, prediction_created=False, order_created=False
    )
