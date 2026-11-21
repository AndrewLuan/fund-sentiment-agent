# 功能概述：从已有净值采集清单定位影子订单实际使用的批次。
# 代码库关系：复用内容寻址字节读取、版本净值链和已有批次复核器。
# 输入输出与副作用：只读扫描本地文件；缺失、损坏或多重匹配保留 unknown。
# 数据源真实性及独立时钟继续未知。

import json
import re
from decimal import Decimal

from . import provisional_paired_refresh as nav_batches
from . import trusted_model_bytes as trusted
from .paper import _instant


def latest_refresh_batch(session):
    """读取现有前向报告所指的刷新批次；不采集数据。"""
    try:
        path = session.root / "report.json"
        if path.is_symlink():
            raise ValueError("report symlink unavailable")
        report = json.loads(path.read_bytes())
        batch = report.get("refresh_batch")
        if not isinstance(batch, dict):
            return {"status": "waiting", "reason": "refresh_batch_unavailable"}
        _, history, coverage, _ = nav_batches._read_batch(
            session, batch, session.funds, _instant(session.clock())
        )
        return {"status": "available", "batch": batch, "coverage": coverage, "history": history}
    except FileNotFoundError:
        return {"status": "waiting", "reason": "refresh_report_unavailable"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"status": "unknown", "reason": "refresh_batch_invalid", "detail": str(exc)}


def find_order_batch(session, policy, item, order):
    """匹配订单原始净值观察；多个合法批次时保留歧义。"""
    if not order.get("executed_recorded_at") or not order.get("nav_observed_at"):
        return {"status": "waiting", "reason": "order_nav_pending"}
    root = session.root / "nav-captures"
    if not root.is_dir() or root.is_symlink():
        return {"status": "waiting", "reason": "nav_capture_unavailable"}
    matches, errors = [], []
    try:
        for directory in sorted(root.iterdir()):
            if not re.fullmatch(r"[0-9a-f]{32}", directory.name):
                continue
            if not directory.is_dir() or directory.is_symlink():
                errors.append({"batch_id": directory.name, "reason": "batch_directory_invalid"})
                continue
            manifests = []
            for path in sorted(directory.glob("*.bin")):
                digest = path.stem
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    errors.append({"batch_id": directory.name, "reason": "checkpoint_name_invalid"})
                    continue
                try:
                    payload = trusted.read_bytes(directory, digest)
                    saved = json.loads(payload)
                    if saved.get("kind") == "batch_result":
                        manifests.append((path, digest, saved))
                except (OSError, ValueError, TypeError, AttributeError):
                    errors.append({"batch_id": directory.name, "reason": "checkpoint_unavailable"})
            if len(manifests) > 1:
                errors.append({"batch_id": directory.name, "reason": "multiple_manifests"})
                continue
            if not manifests:
                continue
            try:
                path, digest, saved = manifests[0]
                if _instant(saved["assembled_at"]) > _instant(order["executed_recorded_at"]):
                    continue
                rows = [
                    row for row in saved["results"] if row.get("fund_code") == item["fund_code"]
                ]
                if len(rows) != 1 or not rows[0].get("usable_for_settlement"):
                    continue
                snapshot = rows[0].get("snapshot") or {}
                if _instant(snapshot["observed_at"]) != _instant(order["nav_observed_at"]):
                    continue
                batch = {
                    "batch_id": directory.name,
                    "manifest": {"path": str(path), "sha256": digest},
                    "results": saved["results"],
                }
                _, history, _, _ = nav_batches._read_batch(
                    session, batch, policy.funds, _instant(session.clock())
                )
                found = [
                    row
                    for row in history
                    if row["fund_code"] == item["fund_code"]
                    and str(row["nav_date"]) == order["execution_date"]
                    and Decimal(str(row["nav"])) == Decimal(str(order["nav"]))
                    and _instant(row["observed_at"]) == _instant(order["nav_observed_at"])
                ]
                if len(found) == 1:
                    matches.append(batch)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                ArithmeticError,
            ) as exc:
                errors.append(
                    {
                        "batch_id": directory.name,
                        "reason": "manifest_unavailable",
                        "detail": str(exc),
                    }
                )
        if len(matches) != 1:
            return {
                "status": "waiting" if not matches and not errors else "unknown",
                "reason": "order_batch_not_found"
                if not matches and not errors
                else "order_batch_lookup_incomplete"
                if not matches
                else "order_batch_ambiguous",
                "match_count": len(matches),
                "errors": errors,
                "directory_search_completeness": "unknown",
            }
        return {
            "status": "available",
            "batch": matches[0],
            "relevant_match": "verified_against_order_and_version_chain",
            "batch_identity_authentication": "unknown",
            "directory_search_completeness": "unknown",
            "errors": errors,
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        return {"status": "unknown", "reason": "order_batch_lookup_failed", "detail": str(exc)}
