"""只读核对配对协议的模型和基线；动作规则保持不可执行。"""

import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import paired_portfolio_protocol, trade_baseline_registry, trade_model_load, trade_research
from .daily_supervision import read_account_snapshots
from .live import ACCOUNT_NAMES
from .paper import _instant


def _source_hash():
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(paired_portfolio_protocol.__file__),
        Path(trade_baseline_registry.__file__),
    ):
        raw = path.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def authenticate_paired_protocol(live_session, group, policy, expected_accounts):
    """认证当前未来协议的可核对部分；账户、协议及来源变化时拒绝。"""
    if (
        not isinstance(group, str)
        or not group
        or not isinstance(expected_accounts, (list, tuple))
        or not expected_accounts
        or len(set(expected_accounts)) != len(expected_accounts)
        or any(a not in ("frequency", "sentiment") for a in expected_accounts)
    ):
        raise ValueError("explicit group and unique strategy accounts required")
    with live_session.lock:
        with live_session.ledger.lock:
            if _source_hash() != _LOADED_SOURCE:
                raise ValueError("authentication source changed")
            started = _instant(live_session.clock())
            _, latest = paired_portfolio_protocol._read(live_session.ledger, started)
            event = latest.get(group)
            if event is None:
                raise ValueError("paired protocol unavailable")
            if event.get("timing_verification") != "prepare_fsync_observed_before_start":
                raise ValueError("paired protocol persistence timing unverified")
            content = event["protocol"]
            if _instant(content["start_at"]) <= started:
                raise ValueError("protocol window already started")
            accounts = {
                a: read_account_snapshots(live_session.paper.path, a, include_requests=True)
                for a in expected_accounts
            }
            for account, view in accounts.items():
                state = view["state"]
                try:
                    if (
                        state["account_id"] != account
                        or state["name"] != ACCOUNT_NAMES[account]
                        or state["policy"] != live_session._initial_policy()
                        or Decimal(str(state["initial_cash"]))
                        != Decimal(str(live_session.settings.initial_cash))
                    ):
                        raise ValueError("account configuration mismatch")
                except (KeyError, TypeError, InvalidOperation) as exc:
                    raise ValueError("invalid account state") from exc
            if set(content["funds"]) != set(live_session.funds) or any(
                content["funds"][code]["rules"]
                != live_session.funds[code].rules.model_dump(mode="json")
                for code in content["funds"]
            ):
                raise ValueError("fund rule configuration mismatch")
            loaded_model = trade_model_load.load_live_candidate(live_session, policy)
            model = loaded_model["registry"]
            model_receipt = loaded_model["durability_receipt"]
            declared = content["candidate_model"]
            if (
                declared["identity"] != model["model_id"]
                or declared["sha256"] != model["model_sha256"]
            ):
                raise ValueError("candidate model identity mismatch")
            runs = trade_research._read_runs(
                live_session.ledger, model["identity"]["research_run_id"]
            )
            if not runs or set(runs[-1]["identity"]["protocol"]["account_ids"]) != set(
                expected_accounts
            ):
                raise ValueError("research account scope mismatch")
            baselines = trade_baseline_registry._read_validated(live_session.ledger, started)
            matches = [
                b for b in baselines if b["baseline_id"] == content["baseline_method"]["identity"]
            ]
            if (
                len(matches) != 1
                or matches[0]["baseline_verification"] != "verified"
                or not matches[0].get("durability_receipt")
            ):
                raise ValueError("baseline unavailable or unverified")
            baseline = matches[0]
            if (
                content["baseline_method"]["sha256"] != baseline["event_sha256"]
                or baseline["identity"]["model_id"] != model["model_id"]
                or baseline["identity"]["model_event_id"] != model["event_id"]
                or baseline["identity"]["model_sha256"] != model["model_sha256"]
                or baseline["identity"]["training_manifest_sha256"] != model["manifest_sha256"]
                or _instant(model["recorded_at"]) > _instant(event["recorded_at"])
                or _instant(model_receipt["observed_at"]) >= _instant(event["recorded_at"])
                or _instant(baseline["recorded_at"]) > _instant(event["recorded_at"])
                or _instant(baseline["durability_receipt"]["observed_at"])
                >= _instant(event["recorded_at"])
            ):
                raise ValueError("baseline binding or timing mismatch")
            checked_loaded = trade_model_load.load_live_candidate(live_session, policy)
            checked_model = checked_loaded["registry"]
            recheck_at = _instant(live_session.clock())
            _, checked_latest = paired_portfolio_protocol._read(live_session.ledger, recheck_at)
            checked_baselines = trade_baseline_registry._read_validated(
                live_session.ledger, recheck_at
            )
            checked_accounts = {
                a: read_account_snapshots(live_session.paper.path, a, include_requests=True)
                for a in expected_accounts
            }
            source_hash = _source_hash()
            account_hashes_match = trade_research._digest(accounts) == trade_research._digest(
                checked_accounts
            )
            finished = _instant(live_session.clock())
            if (
                source_hash != _LOADED_SOURCE
                or recheck_at < started
                or finished < recheck_at
                or finished >= _instant(content["start_at"])
                or checked_model != model
                or checked_loaded["durability_receipt"] != model_receipt
                or checked_latest.get(group) != event
                or not any(b == baseline for b in checked_baselines)
                or not account_hashes_match
            ):
                raise ValueError("protocol, source, account or clock changed")
            return dict(
                status="partial",
                identity_status="unavailable",
                execution_authorized=False,
                candidate_model_status="verified",
                baseline_status="verified",
                action_rule_status="unavailable",
                protocol_event_id=event["event_id"],
                protocol_sha256=event["protocol_sha256"],
                model_id=model["model_id"],
                model_event_id=model["event_id"],
                baseline_id=baseline["baseline_id"],
                baseline_event_id=baseline["event_id"],
                account_ids=list(expected_accounts),
                checked_at=finished.isoformat(),
            )
