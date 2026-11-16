# 功能概述：登记并只读核验配对研究动作规则身份，执行授权保持关闭。
# 主要职责：冻结 NAV 阈值和候选净利门控，绑定现有纯规则源码及事件哈希；
# verify_protocol 复用配对协议的模型/基线认证，核验两臂规则来源、参数和事前时序。
# 代码库关系：使用 paired_action_rules、paired_portfolio_auth 与 Ledger 锁和追加入口；
# 此处只认证规则身份，不证明预测可用性、资金可行性或收益，也不创建订单或账户。
# 输入输出与副作用：register 追加幂等登记；核验失败或源码不可复算返回 unavailable。

import hashlib
import uuid
from pathlib import Path

from . import paired_action_rules, paired_portfolio_auth, paired_portfolio_protocol, trade_research
from .daily_supervision import read_account_snapshots
from .paper import _instant

_NAME = "paired_action_registry"
_RECEIPTS = "paired_action_registry_receipts"


def _source_hash():
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(paired_action_rules.__file__)):
        raw = path.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def _parameters(role, buy_threshold, sell_threshold, min_net_profit_probability):
    if role not in ("baseline", "candidate"):
        raise ValueError("invalid rule role")
    paired_action_rules.nav_intent(0.5, buy_threshold=buy_threshold, sell_threshold=sell_threshold)
    if role == "baseline":
        if min_net_profit_probability is not None:
            raise ValueError("baseline cannot have a net profit gate")
    elif not paired_action_rules._probability(min_net_profit_probability):
        raise ValueError("invalid net profit gate")
    return dict(
        role=role,
        buy_threshold=float(buy_threshold),
        sell_threshold=float(sell_threshold),
        min_net_profit_probability=float(min_net_profit_probability)
        if role == "candidate"
        else None,
        semantics="nav_thresholds_with_candidate_buy_gate_v1",
    )


def _read(ledger, now):
    events = ledger._read(_NAME)
    seen, event_ids = set(), set()
    for event in events:
        try:
            identity = event["identity"]
            params = identity["parameters"]
            checked = _parameters(
                params["role"],
                params["buy_threshold"],
                params["sell_threshold"],
                params["min_net_profit_probability"],
            )
            if (
                params != checked
                or event["rule_id"] != trade_research._digest(identity)
                or event["event_sha256"]
                != trade_research._digest({k: v for k, v in event.items() if k != "event_sha256"})
                or event["rule_id"] in seen
                or event["event_id"] in event_ids
                or _instant(event["recorded_at"]) > now
                or event["status"] != "committed"
                or not isinstance(identity["source_sha256"], str)
                or len(identity["source_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in identity["source_sha256"])
            ):
                raise ValueError("invalid rule registry")
            uuid.UUID(event["event_id"])
            seen.add(event["rule_id"])
            event_ids.add(event["event_id"])
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid rule registry") from exc
    by_id = {event["event_id"]: event for event in events}
    receipts, seen_receipts, seen_targets = {}, set(), set()
    for receipt in ledger._read(_RECEIPTS):
        try:
            target = by_id[receipt["event_id_ref"]]
            observed = _instant(receipt["observed_at"])
            if (
                receipt["receipt_id"] in seen_receipts
                or receipt["event_id_ref"] in seen_targets
                or receipt["event_sha256_ref"] != target["event_sha256"]
                or receipt["receipt_sha256"]
                != trade_research._digest(
                    {k: v for k, v in receipt.items() if k != "receipt_sha256"}
                )
                or receipt["durability"] != "file_and_ancestor_fsync_pinned_v1"
                or not _instant(target["recorded_at"]) <= observed <= now
            ):
                raise ValueError("invalid action rule receipt")
            uuid.UUID(receipt["receipt_id"])
            seen_receipts.add(receipt["receipt_id"])
            seen_targets.add(receipt["event_id_ref"])
            receipts[receipt["event_id_ref"]] = receipt
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid action rule receipt") from exc
    return [dict(event, durability_receipt=receipts.get(event["event_id"])) for event in events]


def register(ledger, *, role, buy_threshold, sell_threshold, min_net_profit_probability=None):
    """登记内置动作规则及参数；相同身份复用已有事件。"""
    params = _parameters(role, buy_threshold, sell_threshold, min_net_profit_probability)
    with ledger.lock, paired_portfolio_protocol._pinned_root(ledger) as check_root:
        now = _instant(ledger.clock())
        if _source_hash() != _LOADED_SOURCE:
            raise ValueError("rule source changed")
        rows = _read(ledger, now)
        check_root()
        identity = dict(parameters=params, source_sha256=_LOADED_SOURCE)
        rule_id = trade_research._digest(identity)
        existing = next((r for r in rows if r["rule_id"] == rule_id), None)
        finished = _instant(ledger.clock())
        if finished < now or _source_hash() != _LOADED_SOURCE:
            raise ValueError("rule source or clock changed")
        if existing:
            check_root()
            rechecked = _read(ledger, finished)
            check_root()
            if next((r for r in rechecked if r["rule_id"] == rule_id), None) != existing:
                raise ValueError("rule or receipt changed during retry")
            if _instant(ledger.clock()) < finished:
                raise ValueError("rule clock moved backwards during retry")
            check_root()
            return dict(existing, created=False)
        event = dict(
            event_id=uuid.uuid4().hex,
            rule_id=rule_id,
            identity=identity,
            recorded_at=finished.isoformat(),
            status="committed",
        )
        event["event_sha256"] = trade_research._digest(event)
        check_root()
        ledger._append(_NAME, event)
        check_root()
        paired_portfolio_protocol._sync_ledger_directory(ledger)
        check_root()
        observed = _instant(ledger.clock())
        if observed < finished:
            raise ValueError("rule clock moved backwards after persistence")
        receipt = dict(
            receipt_id=uuid.uuid4().hex,
            event_id_ref=event["event_id"],
            event_sha256_ref=event["event_sha256"],
            observed_at=observed.isoformat(),
            durability="file_and_ancestor_fsync_pinned_v1",
        )
        receipt["receipt_sha256"] = trade_research._digest(receipt)
        check_root()
        ledger._append(_RECEIPTS, receipt)
        check_root()
        final = _instant(ledger.clock())
        if final < observed:
            raise ValueError("rule clock moved backwards after receipt")
        rechecked = _read(ledger, final)
        check_root()
        stored = next((r for r in rechecked if r["event_id"] == event["event_id"]), None)
        if (
            stored is None
            or stored.get("durability_receipt") != receipt
            or _source_hash() != _LOADED_SOURCE
            or _instant(ledger.clock()) < final
        ):
            raise ValueError("rule or receipt changed after write")
        check_root()
        return dict(stored, created=True)


def verify_protocol(live_session, group, policy, expected_accounts):
    """只读核验协议两臂动作规则；结果不授予执行权限。"""
    unavailable = dict(status="unavailable", execution_authorized=False)
    try:
        with live_session.lock:
            with (
                live_session.ledger.lock,
                paired_portfolio_protocol._pinned_root(live_session.ledger) as check_root,
            ):
                accounts_before = {
                    account: read_account_snapshots(
                        live_session.paper.path, account, include_requests=True
                    )
                    for account in expected_accounts
                }
                partial = paired_portfolio_auth.authenticate_paired_protocol(
                    live_session, group, policy, expected_accounts
                )
                now = _instant(live_session.clock())
                _, latest = paired_portfolio_protocol._read(live_session.ledger, now)
                protocol = latest[group]
                if protocol.get("timing_verification") != "prepare_fsync_observed_before_start":
                    raise ValueError("paired protocol persistence timing unverified")
                if protocol["event_id"] != partial["protocol_event_id"] or now >= _instant(
                    protocol["protocol"]["start_at"]
                ):
                    raise ValueError("protocol changed or started")
                rows = _read(live_session.ledger, now)
                found = {}
                for role in ("candidate", "baseline"):
                    declared = protocol["protocol"][f"{role}_action_rule"]
                    matching = [r for r in rows if r["rule_id"] == declared["identity"]]
                    if len(matching) != 1:
                        raise ValueError("rule unavailable")
                    item = matching[0]
                    if (
                        declared["sha256"] != item["event_sha256"]
                        or item["identity"]["parameters"]["role"] != role
                        or item["identity"]["source_sha256"] != _LOADED_SOURCE
                        or not item.get("durability_receipt")
                        or _instant(item["durability_receipt"]["observed_at"])
                        >= _instant(protocol["recorded_at"])
                    ):
                        raise ValueError("rule identity, source or timing mismatch")
                    found[role] = item
                a, b = (found[role]["identity"]["parameters"] for role in ("candidate", "baseline"))
                if any(a[k] != b[k] for k in ("buy_threshold", "sell_threshold")):
                    raise ValueError("NAV thresholds differ")
                if (
                    a["buy_threshold"] != live_session.settings.buy_threshold
                    or a["sell_threshold"] != live_session.settings.sell_threshold
                ):
                    raise ValueError("NAV thresholds do not match strategy configuration")
                rechecked = paired_portfolio_auth.authenticate_paired_protocol(
                    live_session, group, policy, expected_accounts
                )
                accounts_after = {
                    account: read_account_snapshots(
                        live_session.paper.path, account, include_requests=True
                    )
                    for account in expected_accounts
                }
                final = _instant(live_session.clock())
                final_rules = _read(live_session.ledger, final)
                check_root()
                verified_at = _instant(live_session.clock())
                check_root()
                if (
                    _source_hash() != _LOADED_SOURCE
                    or {k: v for k, v in partial.items() if k != "checked_at"}
                    != {k: v for k, v in rechecked.items() if k != "checked_at"}
                    or trade_research._digest(accounts_before)
                    != trade_research._digest(accounts_after)
                    or _instant(rechecked["checked_at"]) < now
                    or final < _instant(rechecked["checked_at"])
                    or final < now
                    or verified_at < final
                    or verified_at >= _instant(protocol["protocol"]["start_at"])
                    or any(item not in final_rules for item in found.values())
                ):
                    raise ValueError("rule source or clock changed")
                return dict(
                    status="partial",
                    execution_authorized=False,
                    action_rule_status="verified",
                    verification_scope="nav_intent_and_buy_gate_only",
                    protocol_event_id=protocol["event_id"],
                    candidate_rule_id=found["candidate"]["rule_id"],
                    baseline_rule_id=found["baseline"]["rule_id"],
                    checked_at=verified_at.isoformat(),
                )
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        return dict(unavailable, reason=f"{type(exc).__name__}: {exc}")
