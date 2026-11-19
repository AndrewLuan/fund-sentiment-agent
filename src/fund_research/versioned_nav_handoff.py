# 功能概述：将已有逐基金归一净值文件交接至版本存储。
# 主要职责：handoff_snapshots 逐基金核对声明、哈希和范围；登记失败后尝试受控恢复，
# 汇报原始失败、恢复终态和后续基金结果，校验失败时阻塞本轮余下的登记；
# cutoff=None 表示日常观察，记录调用方声明的观察时间与账本事件完成时间。
# 代码库关系：复用 versioned_nav_store 的锁、持久化同步、版本链和弃用恢复。
# 成功文件写入共享版本账本；失败声明只随返回值交接，调用方需保存。
# 文件为归一 CSV；原始 HTTP 和来源真实性未知，不生成预测或订单。

import json
import re
from datetime import datetime

from .paper import _instant
from .versioned_nav_store import record_snapshot, recover_incomplete_snapshot


def handoff_snapshots(ledger, sources, *, allowed_funds, cutoff):
    """记录各基金文件；cutoff=None 表示无需预测截止的日常观察。"""
    if cutoff is not None and not isinstance(cutoff, (str, datetime)):
        raise ValueError("invalid cutoff timestamp")
    cutoff = _instant(cutoff) if cutoff is not None else None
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
    recovery_blocked = None
    for item in sources:
        fund = item["fund_code"]
        row = dict(
            fund_code=fund,
            status="unknown",
            cutoff_status="unknown" if cutoff is not None else "not_applicable",
            data_kind="normalized_csv",
            raw_http="unknown",
            source_authentication="unknown",
        )
        record_attempted = False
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
                    completed_after_cutoff=completed > cutoff if cutoff is not None else None,
                )
                results.append(row)
                continue
            if set(item) != {"fund_code", "path", "sha256", "observed_at", "source"}:
                raise ValueError("invalid source fields")
            if not isinstance(item["sha256"], str) or not re.fullmatch(
                r"[a-f0-9]{64}", item["sha256"]
            ):
                raise ValueError("invalid snapshot sha256")
            if not isinstance(item["observed_at"], (str, datetime)):
                raise ValueError("invalid observation timestamp")
            if recovery_blocked is not None:
                row.update(
                    reason="versioned nav recovery blocked this handoff",
                    reason_code="blocked_by_recovery_failure",
                    recovery_error=recovery_blocked,
                )
                results.append(row)
                continue
            record_attempted = True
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
                cutoff_status="on_time" if cutoff is not None else "not_applicable",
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
            if cutoff is not None and str(exc) in {
                "original observation was late",
                "snapshot completion time invalid or late",
                "event completed late",
            }:
                row["cutoff_status"] = "late"
            if record_attempted:
                try:
                    recovery = recover_incomplete_snapshot(ledger, with_status=True)
                    if recovery["abort"] is None:
                        row["recovery"] = {"status": "no_pending"}
                    else:
                        row["recovery"] = {"status": "tail_aborted", **recovery}
                except (ValueError, OSError, KeyError, TypeError) as recovery_exc:
                    recovery_blocked = f"{type(recovery_exc).__name__}: {recovery_exc}"
                    row["recovery"] = {"status": "blocked", "reason": recovery_blocked}
        results.append(row)
    for fund in allowed_funds:
        if fund not in ids:
            results.append(
                dict(
                    fund_code=fund,
                    status="unknown",
                    cutoff_status="unknown" if cutoff is not None else "not_applicable",
                    reason="source_missing",
                    data_kind="normalized_csv",
                    raw_http="unknown",
                    source_authentication="unknown",
                )
            )
    return dict(
        cutoff=cutoff.isoformat() if cutoff is not None else None,
        results=results,
        prediction_created=False,
        order_created=False,
    )
