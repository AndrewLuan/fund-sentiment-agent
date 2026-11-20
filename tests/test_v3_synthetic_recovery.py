"""隔离合成账本的恢复门槛；资格评价内容使用明确的测试替身。"""

import json
import sqlite3
from contextlib import closing
from datetime import timedelta

import pytest
from test_main_strategy_v3_plan_contract_fixture import prepared as prepared
from test_main_strategy_v3_plan_contract_fixture import recorded_v3_plan as recorded_v3_plan
from v3_synthetic_recovery import resume_synthetic_checkpoint

from fund_research import local_event_proofs as proofs
from fund_research import main_strategy_eligibility_v3 as eligibility
from fund_research import main_strategy_policy_v3 as plans


def test_checkpoint_reopens_valid_local_events_and_rejects_backward_clock(
    recorded_v3_plan, monkeypatch
):
    live, clock, plan = recorded_v3_plan
    paired = live.root / "synthetic-paired.sqlite3"
    with closing(sqlite3.connect(paired)) as db:
        db.execute("CREATE TABLE fixture (id INTEGER, payload TEXT)")
        db.commit()
    deadline = clock[0] + timedelta(minutes=30)
    ident = {
        "policy_id": plan["event"]["record_id"],
        "fund_code": "all",
        "target_date": clock[0].date().isoformat(),
        "plan_id": plan["event"]["record_id"],
        "decision": {"observed_at": clock[0].isoformat(), "deadline": deadline.isoformat()},
    }
    with live.lock, live.ledger.lock:
        saved = proofs._save(
            live,
            eligibility._EVENTS,
            eligibility._OBSERVATIONS,
            eligibility._FINALS,
            ident,
            deadline,
            lambda: None,
            lambda: None,
        )
    project = live.root.parents[1]
    manifest = project / "synthetic-v3-recovery.json"
    manifest.write_text(
        json.dumps(
            {
                "scope": "offline_synthetic_only",
                "project_root": str(project),
                "settings": live.settings.model_dump(mode="json"),
                "funds": {code: fund.model_dump(mode="json") for code, fund in live.funds.items()},
                "clock": clock[0].isoformat(),
                "plan_id": plan["event"]["record_id"],
                "plan_source": plans._source(),
                "eligibility_id": saved["event"]["record_id"],
                "paired_path": str(paired),
            }
        )
    )
    with pytest.raises(ValueError, match="clock backwards"):
        with resume_synthetic_checkpoint(manifest, resume_at=clock[0]):
            pass
    # 配对晋升依赖不在这个短测试中；真实计划读取由组合长链核验。
    monkeypatch.setattr(plans, "read_main_strategy_plan", lambda _session, _id: plan)
    with resume_synthetic_checkpoint(manifest, resume_at=clock[0] + timedelta(minutes=1)) as (
        resumed,
        resumed_clock,
        _,
        data,
    ):
        assert resumed.root == live.root
        assert resumed_clock[0] > clock[0]
        assert data["eligibility_id"] == saved["event"]["record_id"]
    with closing(sqlite3.connect(paired)) as db:
        db.execute(
            "INSERT INTO fixture VALUES (?, ?)",
            (1, json.dumps({"submitted_at": (clock[0] + timedelta(minutes=2)).isoformat()})),
        )
        db.commit()
    with pytest.raises(ValueError, match="clock backwards"):
        with resume_synthetic_checkpoint(manifest, resume_at=clock[0] + timedelta(minutes=1)):
            pass
    with closing(sqlite3.connect(paired)) as db:
        db.execute("DELETE FROM fixture")
        db.commit()
    sync_path = live.ledger.root / f"{eligibility._FINALS}_sync_observations.jsonl"
    sync_path.unlink()
    with pytest.raises(ValueError, match="eligibility observation unavailable"):
        with resume_synthetic_checkpoint(manifest, resume_at=clock[0] + timedelta(minutes=1)):
            pass
    saved_manifest = json.loads(manifest.read_text())
    saved_manifest["settings"]["root"] = "/tmp"
    manifest.write_text(json.dumps(saved_manifest))
    with pytest.raises(ValueError, match="forward path outside project"):
        with resume_synthetic_checkpoint(manifest, resume_at=clock[0] + timedelta(minutes=1)):
            pass
