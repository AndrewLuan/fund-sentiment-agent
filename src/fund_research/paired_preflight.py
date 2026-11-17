# 功能概述：登记配对协议开始前的认证快照，并在开始后只读重验。
# 主要职责：register 在周期锁与账本锁内复用现有认证器和依赖核验，追加快照与
# 持久化观察回执；replay 检查回执时间链并重新读取模型、规则、协议及账户身份。
# 代码库关系：复用 Ledger、paired_action_registry、模型加载及配对协议持久化工具。
# 输入输出与副作用：register 只写指定账本；replay 只读；执行授权始终为 false。
# 历史余额摘要只说明登记时状态；当前余额可变化。文件哈希不是抗篡改签名。

import uuid

from . import (
    paired_action_registry,
    paired_portfolio_auth,
    paired_portfolio_protocol,
    trade_baseline_registry,
    trade_model_load,
)
from .daily_supervision import read_account_snapshots
from .paired_portfolio_protocol import _digest
from .paper import _instant

_EVENTS = "paired_preflight"
_PROOFS = "paired_preflight_proofs"


def _material(session, group, policy, accounts, now):
    if (
        paired_action_registry._source_hash() != paired_action_registry._LOADED_SOURCE
        or paired_portfolio_auth._source_hash() != paired_portfolio_auth._LOADED_SOURCE
    ):
        raise ValueError("preflight authentication source changed")
    _, latest = paired_portfolio_protocol._read(session.ledger, now)
    event = latest.get(group)
    if not event or event.get("timing_verification") != "prepare_fsync_observed_before_start":
        raise ValueError("protocol timing unavailable")
    loaded = trade_model_load.load_live_candidate(session, policy)
    model = loaded["registry"]
    if event["protocol"]["candidate_model"] != dict(
        identity=model["model_id"], sha256=model["model_sha256"]
    ):
        raise ValueError("model identity mismatch")
    baselines = trade_baseline_registry._read_validated(session.ledger, now)
    baseline = [
        b for b in baselines if b["baseline_id"] == event["protocol"]["baseline_method"]["identity"]
    ]
    if (
        len(baseline) != 1
        or baseline[0]["baseline_verification"] != "verified"
        or not baseline[0].get("durability_receipt")
        or baseline[0]["event_sha256"] != event["protocol"]["baseline_method"]["sha256"]
    ):
        raise ValueError("baseline unavailable")
    rules = paired_action_registry._read(session.ledger, now)
    selected = {}
    for arm in ("baseline", "candidate"):
        declared = event["protocol"][f"{arm}_action_rule"]
        matches = [x for x in rules if x["rule_id"] == declared["identity"]]
        if (
            len(matches) != 1
            or matches[0]["event_sha256"] != declared["sha256"]
            or not matches[0].get("durability_receipt")
            or matches[0]["identity"]["source_sha256"] != paired_action_registry._LOADED_SOURCE
        ):
            raise ValueError("action rule unavailable")
        selected[arm] = matches[0]
    account_data = {
        account: read_account_snapshots(session.paper.path, account, include_requests=True)
        for account in accounts
    }
    identity = {
        key: {k: value["state"].get(k) for k in ("account_id", "name", "initial_cash", "policy")}
        for key, value in account_data.items()
    }
    material = dict(
        protocol=event,
        model=model,
        model_receipt=loaded["durability_receipt"],
        baseline=baseline[0],
        rules=selected,
        account_identity=identity,
        strategy_policy=session._initial_policy(),
    )
    return material, {key: _digest(value) for key, value in account_data.items()}


def register(session, *, group, policy, expected_accounts):
    """事前固定认证依赖，并为已持久化快照记录观察上界。"""
    with (
        session.lock,
        session.ledger.lock,
        paired_portfolio_protocol._pinned_root(session.ledger) as check,
    ):
        start = _instant(session.clock())
        auth = paired_action_registry.verify_protocol(session, group, policy, expected_accounts)
        if auth.get("action_rule_status") != "verified":
            raise ValueError("preflight authentication unavailable")
        material, account_hashes = _material(
            session, group, policy, expected_accounts, _instant(session.clock())
        )
        deadline = _instant(material["protocol"]["protocol"]["start_at"])
        now = _instant(session.clock())
        if not start <= _instant(auth["checked_at"]) <= now < deadline:
            raise ValueError("preflight time invalid")
        content = dict(
            group=group,
            policy_sha256=_digest(policy),
            expected_accounts=list(expected_accounts),
            material=material,
            account_state_sha256=account_hashes,
        )
        identity = _digest(content)
        rows = session.ledger._read(_EVENTS)
        existing = [e for e in rows if e["identity"] == identity]
        proofs = session.ledger._read(_PROOFS)
        for previous in existing:
            if any(p.get("event_id_ref") == previous["event_id"] for p in proofs):
                prior = replay(session, event_id=previous["event_id"], policy=policy)
                if prior["status"] != "verified_historical_preflight":
                    raise ValueError("existing preflight proof unavailable or invalid")
                return dict(prior, created=False)
        event = dict(
            event_id=uuid.uuid4().hex,
            identity=identity,
            content=content,
            recorded_at=now.isoformat(),
        )
        event["event_sha256"] = _digest(event)
        check()
        session.ledger._append(_EVENTS, event)
        check()
        paired_portfolio_protocol._sync_ledger_directory(session.ledger)
        check()
        verified, state_after = _material(
            session, group, policy, expected_accounts, _instant(session.clock())
        )
        observed = _instant(session.clock())
        if verified != material or state_after != account_hashes or not now <= observed < deadline:
            raise ValueError("preflight dependencies or time changed")
        proof = dict(
            proof_id=uuid.uuid4().hex,
            event_id_ref=event["event_id"],
            event_sha256_ref=event["event_sha256"],
            observed_at=observed.isoformat(),
            durability="file_and_ancestor_fsync_pinned_v1",
        )
        proof["proof_sha256"] = _digest(proof)
        check()
        session.ledger._append(_PROOFS, proof)
        check()
        if _instant(session.clock()) < observed:
            raise ValueError("clock moved backwards")
        return dict(
            event_id=event["event_id"], status="recorded", execution_authorized=False, created=True
        )


def replay(session, *, event_id, policy):
    """重验事前记录及当前依赖；未知时返回缺口。"""
    unknown = dict(status="unknown", execution_authorized=False)
    try:
        with (
            session.lock,
            session.ledger.lock,
            paired_portfolio_protocol._pinned_root(session.ledger) as check,
        ):
            now = _instant(session.clock())
            events = [x for x in session.ledger._read(_EVENTS) if x.get("event_id") == event_id]
            proofs = [x for x in session.ledger._read(_PROOFS) if x.get("event_id_ref") == event_id]
            if len(events) != 1 or len(proofs) != 1:
                raise ValueError("preflight event or proof unavailable")
            event, proof = events[0], proofs[0]
            content = event["content"]
            if (
                event["identity"] != _digest(content)
                or event["event_sha256"]
                != _digest({k: v for k, v in event.items() if k != "event_sha256"})
                or proof["event_sha256_ref"] != event["event_sha256"]
                or proof["proof_sha256"]
                != _digest({k: v for k, v in proof.items() if k != "proof_sha256"})
                or proof["durability"] != "file_and_ancestor_fsync_pinned_v1"
                or content["policy_sha256"] != _digest(policy)
            ):
                raise ValueError("preflight identity invalid")
            if (
                not _instant(event["recorded_at"])
                <= _instant(proof["observed_at"])
                < _instant(content["material"]["protocol"]["protocol"]["start_at"])
                or _instant(proof["observed_at"]) > now
            ):
                raise ValueError("preflight proof time invalid")
            current, hashes = _material(
                session, content["group"], policy, content["expected_accounts"], now
            )
            current_again, hashes_again = _material(
                session,
                content["group"],
                policy,
                content["expected_accounts"],
                _instant(session.clock()),
            )
            final = _instant(session.clock())
            check()
            if (
                current != current_again
                or hashes != hashes_again
                or current != content["material"]
                or final < now
            ):
                raise ValueError("preflight dependencies changed")
            return dict(
                status="verified_historical_preflight",
                event_id=event_id,
                execution_authorized=False,
                recorded_account_state_sha256=content["account_state_sha256"],
                current_account_state_sha256=hashes,
                checked_at=final.isoformat(),
            )
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        return dict(unknown, reason=f"{type(exc).__name__}: {exc}")
