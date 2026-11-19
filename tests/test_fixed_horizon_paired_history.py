# 功能概述：验证固定期限配对历史候选入口的局部身份链接与未知状态。
# 主要职责：构造无网络合成事件，检查成功链接、缺失、篡改、截止和不确定记录。
# 代码库关系：仅调用 fixed_horizon_paired_history 的纯投影入口和现有规范哈希函数。
# 输入输出与副作用：不访问基金服务、不写账户；合成链接不构成历史交易认证。

from copy import deepcopy

import pytest

from fund_research import fixed_horizon_paired_history as history
from fund_research import paired_portfolio_protocol as directories


def seal(value, field):
    return {**value, field: directories._digest(value)}


def event(identity, event_id, recorded_at):
    return seal(
        {
            "event_id": event_id,
            "record_id": directories._digest(identity),
            "identity": identity,
            "recorded_at": recorded_at,
        },
        "event_sha256",
    )


def chain(item, day):
    obs = seal(
        {
            "event_id": item["event_id"],
            "event_sha256": item["event_sha256"],
            "observed_at": f"{day}T10:02:00+08:00",
        },
        "observation_sha256",
    )
    final = seal(
        {
            "event_id": item["event_id"],
            "observation_sha256": obs["observation_sha256"],
            "observed_at": f"{day}T10:03:00+08:00",
        },
        "final_sha256",
    )
    sync = seal(
        {
            "event_id": item["event_id"],
            "final_sha256": final["final_sha256"],
            "observed_at": f"{day}T10:04:00+08:00",
        },
        "sync_observation_sha256",
    )
    return obs, final, sync


@pytest.fixture
def bundle():
    policy = {"frozen_at": "2025-01-01T09:00:00+08:00", "start_at": "2025-01-02T09:00:00+08:00"}
    writer = {"schema": "synthetic_writer", "module_sha256": "a" * 64}
    guard_identity = {
        "policy": policy,
        "policy_sha256": directories._digest(policy),
        "carrier_protocol_id": "carrier",
        "carrier_binding_sha256": "binding",
        "store_sha256": "store",
        "executor_identity": writer,
    }
    claim = seal(
        {
            "schema": "fixed_horizon_paired_guard_v1",
            "claim_id": directories._digest(guard_identity),
            "identity": guard_identity,
            "recorded_at": "2025-01-01T10:00:00+08:00",
        },
        "event_sha256",
    )
    pi = {
        "policy": policy,
        "carrier_protocol_id": "carrier",
        "carrier_binding_sha256": "binding",
        "carrier_store_sha256": "store",
        "executor_identity": writer,
    }
    p = event(pi, "policy-event", "2025-01-01T10:01:00+08:00")
    po, pf, ps = chain(p, "2025-01-01")
    guard = seal(
        {
            "schema": "fixed_horizon_paired_guard_v1",
            "claim_id": claim["claim_id"],
            "claim_event_sha256": claim["event_sha256"],
            "identity": guard_identity,
            "state": "active",
            "claimed_at": claim["recorded_at"],
            "activated_at": "2025-01-01T10:05:00+08:00",
            "policy_record_id": p["record_id"],
            "policy_event_sha256": p["event_sha256"],
            "policy_final_sha256": pf["final_sha256"],
        },
        "guard_sha256",
    )
    activation = seal(
        {
            "claim_id": claim["claim_id"],
            "guard_sha256": guard["guard_sha256"],
            "observed_at": "2025-01-01T10:06:00+08:00",
        },
        "observation_sha256",
    )
    ai = {
        "policy_id": p["record_id"],
        "carrier_protocol_id": "carrier",
        "policy_event_sha256": p["event_sha256"],
        "policy_final_sha256": pf["final_sha256"],
        "fund_code": "000001",
        "target_date": "2025-01-03",
        "decision": {
            "fund_code": "000001",
            "target_nav_date": "2025-01-03",
            "observed_at": "2025-01-02T10:00:00+08:00",
            "deadline": "2025-01-02T11:00:00+08:00",
        },
    }
    a = event(ai, "action-event", "2025-01-02T10:01:00+08:00")
    ao, af, ass = chain(a, "2025-01-02")
    execution = seal(
        {
            "action_id": a["record_id"],
            "event_sha256": a["event_sha256"],
            "arms": {"baseline": {}, "candidate": {}},
        },
        "payload_sha256",
    )
    eo = seal(
        {
            "action_id": a["record_id"],
            "payload_sha256": execution["payload_sha256"],
            "observed_at": "2025-01-02T10:05:00+08:00",
        },
        "observation_sha256",
    )
    ec = seal(
        {
            "action_id": a["record_id"],
            "observation_sha256": eo["observation_sha256"],
            "completed_at": "2025-01-02T10:06:00+08:00",
        },
        "completion_sha256",
    )
    es = seal(
        {
            "action_id": a["record_id"],
            "completion_sha256": ec["completion_sha256"],
            "observed_at": "2025-01-02T10:07:00+08:00",
        },
        "observation_sha256",
    )
    return {
        "policy_event": p,
        "policy_observation": po,
        "policy_final": pf,
        "policy_sync": ps,
        "claim": claim,
        "guard": guard,
        "activation": activation,
        "action_event": a,
        "action_observation": ao,
        "action_final": af,
        "action_sync": ass,
        "execution": execution,
        "execution_observation": eo,
        "execution_completion": ec,
        "execution_completion_observation": es,
        "uncertainties": [],
    }


def test_consistent_projection_cannot_authorize_unknown_writer(bundle):
    result = history.inspect_candidate_links(bundle)
    assert result["status"] == "unknown"
    assert result["reason"] == "unreviewed_writer_identity"
    assert result["local_links"] == "consistent_caller_supplied"
    assert result["execution_authorized"] is False
    assert result["historical_trade_authentication"] == "unknown"


@pytest.mark.parametrize(
    "missing", ["policy_sync", "activation", "action_sync", "execution_completion_observation"]
)
def test_missing_proof_remains_unknown(bundle, missing):
    bundle.pop(missing)
    result = history.inspect_candidate_links(bundle)
    assert result["status"] == "unknown"
    assert result["reason"] == "historical_linkage_unavailable"


def test_tampered_or_uncertain_record_is_not_certified(bundle):
    damaged = deepcopy(bundle)
    damaged["execution"]["arms"]["baseline"]["forged"] = True
    assert history.inspect_candidate_links(damaged)["local_links"] == "unknown"
    bundle["uncertainties"] = [{"reason": "synthetic"}]
    assert history.inspect_candidate_links(bundle)["local_links"] == "unknown"


def test_completion_after_deadline_is_unknown_even_with_recomputed_hash(bundle):
    record = bundle["execution_completion_observation"]
    record["observed_at"] = "2025-01-02T11:00:01+08:00"
    record["observation_sha256"] = directories._digest(
        {k: v for k, v in record.items() if k != "observation_sha256"}
    )
    assert history.inspect_candidate_links(bundle)["local_links"] == "unknown"


def test_user_cannot_supply_reviewed_writer_configuration(bundle):
    bundle["reviewed_writers"] = [
        directories._digest(bundle["guard"]["identity"]["executor_identity"])
    ]
    result = history.inspect_candidate_links(bundle)
    assert result["status"] == "unknown" and result["reason"] == "historical_linkage_unavailable"
