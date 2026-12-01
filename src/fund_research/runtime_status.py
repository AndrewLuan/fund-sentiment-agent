"""Read the configured forward report without opening a LiveSession or creating a ledger."""

import json
import subprocess
from pathlib import Path

from .live import load_live


def saved_forward_status(project_root: Path, live_config: Path) -> dict:
    path = project_root / live_config
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        sha = None
    result = {
        "checkout_commit": sha,
        "native_schedule": {
            "status": "unknown",
            "last_trigger": None,
            "source_required": "Dot Scheduled task and trigger receipts",
        },
        "config_path": str(path),
    }
    if not path.is_file():
        return {**result, "report_state": "config_missing", "next_step": "check_live_config"}
    live = load_live(path)
    report_path = project_root / live.root / "report.json"
    result.update(config_enabled=live.enabled, report_path=str(report_path))
    try:
        report = json.loads(report_path.read_bytes())
        if not isinstance(report, dict) or not isinstance(report.get("market_data"), list):
            raise ValueError("report.market_data must be a list")
        rows = {row["fund_code"]: row for row in report["market_data"]}
        cycle = report.get("cycle_status") or {}
        if not isinstance(cycle, dict):
            raise ValueError("report.cycle_status must be an object")
    except FileNotFoundError:
        return {**result, "report_state": "waiting_for_report", "next_step": "check_cloud_ledger"}
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return {
            **result,
            "report_state": "read_failed",
            "error": str(exc),
            "next_step": "inspect_saved_report",
        }
    return {
        **result,
        "report_state": "read",
        "report_generated_at": report.get("generated_at"),
        "business_status": report.get("status"),
        "error": report.get("error"),
        "last_saved_cycle": {
            key: cycle.get(key)
            for key in ("generated_at", "target_nav_date", "deadline", "sentiment_status", "error")
        },
        "funds": [
            {
                "fund_code": fund.code,
                **{
                    key: rows.get(fund.code, {}).get(key)
                    for key in ("latest_nav_date", "observed_at", "error")
                },
                "status": rows.get(fund.code, {}).get("status", "unknown"),
            }
            for fund in live.fund_codes
        ],
        "next_step": "inspect_report_error"
        if report.get("error")
        else "verify_dot_trigger_and_business_artifact",
    }
