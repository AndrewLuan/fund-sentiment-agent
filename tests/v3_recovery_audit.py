"""在新进程复核隔离合成 V3 到账结果；不可连接真实项目。"""

import json
import sys
from datetime import datetime
from pathlib import Path

from v3_synthetic_recovery import resume_synthetic_checkpoint

from fund_research.provisional_alert_outbox import record_live_observation
from fund_research.provisional_workflow_win_rate import decide_provisional_win_rate
from fund_research.workflow_proof_audit import audit_proven_workflow


def main(manifest_path, resume_at):
    with resume_synthetic_checkpoint(manifest_path, resume_at=resume_at) as (
        live,
        _,
        _,
        manifest,
    ):
        audit = audit_proven_workflow(live)
        if audit["summary"]["associated_completed"] != 1:
            raise ValueError(f"synthetic completed case unavailable: {audit['summary']}")
        decision = decide_provisional_win_rate(audit)
        if decision["sample"]["completed_associated"] != 1:
            raise ValueError("synthetic sample count changed")
        observation = record_live_observation(live)
        if observation["decision"]["sample"]["completed_associated"] != 1:
            raise ValueError("synthetic outbox sample changed")
        if observation["events"]:
            raise ValueError("single synthetic case cannot create an alert")
        return {
            "scope": "offline_synthetic_only",
            "status": "observed",
            "plan_id": manifest["plan_id"],
            "eligibility_id": manifest["eligibility_id"],
            "associated_completed": 1,
            "provisional_alert_eligible": decision["provisional_alert_eligible"],
            "outbox_events": 0,
        }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: v3_recovery_audit.py MANIFEST RESUME_AT_ISO")
    print(json.dumps(main(Path(sys.argv[1]), datetime.fromisoformat(sys.argv[2])), sort_keys=True))
