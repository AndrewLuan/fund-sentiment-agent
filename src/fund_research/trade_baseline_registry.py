"""将可信模型的日期等权频率基线登记至研究账本。

回执给出基线事件 fsync 后的时间上界；回执自身的持久化时序及来源真实性另待核验。
旧登记缺回执时保留可读，不可追认；同身份重试不会补写证明。
"""

import hashlib
import math
import re
import uuid
from pathlib import Path

from . import paired_portfolio_protocol, trade_model_publish, trade_paired_baseline, trade_research
from .paper import _instant

_NAME = "trade_baseline_registry"
_RECEIPTS = "trade_baseline_registry_receipts"


def _read_receipts(ledger, events, models, now):
    targets = {event["event_id"]: event for event in events}
    model_receipts = trade_model_publish._read_receipts(ledger, models, now)
    seen, found = set(), {}
    for receipt in ledger._read(_RECEIPTS):
        try:
            event = targets[receipt["event_id_ref"]]
            model_receipt = model_receipts.get(event["identity"]["model_event_id"])
            started, observed = (
                _instant(receipt["calculation_started_at"]),
                _instant(receipt["observed_at"]),
            )
            if (
                receipt["receipt_id"] in seen
                or receipt["event_id_ref"] in found
                or receipt["baseline_id"] != event["baseline_id"]
                or receipt["event_sha256_ref"] != event["event_sha256"]
                or receipt["receipt_sha256"]
                != trade_research._digest(
                    {k: v for k, v in receipt.items() if k != "receipt_sha256"}
                )
                or receipt["durability"] != "file_and_ancestor_fsync_pinned_v1"
                or not started <= _instant(event["recorded_at"]) <= observed <= now
            ):
                raise ValueError("invalid baseline receipt")
            uuid.UUID(receipt["receipt_id"])
            seen.add(receipt["receipt_id"])
            found[receipt["event_id_ref"]] = (
                receipt
                if (
                    model_receipt
                    and receipt["model_receipt_sha256"] == model_receipt["receipt_sha256"]
                    and _instant(model_receipt["observed_at"]) < started
                )
                else None
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid baseline receipt") from exc
    return found


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source_hash()


def _read_validated(ledger, now):
    events = ledger._read(_NAME)
    models = ledger._read(trade_model_publish._NAME)
    identities, event_ids = set(), set()
    verified = []
    try:
        current_method = trade_paired_baseline._method_hash()
    except OSError:
        current_method = None
    for event in events:
        try:
            identity = event["identity"]
            if (
                event["status"] != "committed"
                or event["baseline_id"] != trade_research._digest(identity)
                or event["event_sha256"]
                != trade_research._digest({k: v for k, v in event.items() if k != "event_sha256"})
                or event["baseline_id"] in identities
                or event["event_id"] in event_ids
                or re.fullmatch(r"[0-9a-f]{64}", identity["method_sha256"]) is None
                or re.fullmatch(r"[0-9a-f]{64}", event["registry_source_sha256"]) is None
                or _instant(event["checked_at"]) > _instant(event["recorded_at"])
                or _instant(event["recorded_at"]) > now
            ):
                raise ValueError("invalid baseline registry")
            uuid.UUID(event["event_id"])
            matching = [m for m in models if m.get("event_id") == identity["model_event_id"]]
            if len(matching) != 1:
                raise ValueError("baseline model unavailable or ambiguous")
            model = matching[0]
            trade_model_publish._validate_registry_item(model, now)
            if (
                identity["protocol"] != "training_date_equal_frequency_v1"
                or identity["model_id"] != model["model_id"]
                or identity["model_sha256"] != model["model_sha256"]
                or identity["training_manifest_sha256"] != model["manifest_sha256"]
                or type(identity["probability"]) not in (int, float)
                or not math.isfinite(identity["probability"])
                or not 0 <= identity["probability"] <= 1
                or _instant(model["recorded_at"]) > _instant(event["checked_at"])
            ):
                raise ValueError("baseline model or probability mismatch")
            method_status = "baseline_method_unavailable"
            if current_method == trade_paired_baseline._LOADED_METHOD == identity["method_sha256"]:
                expected = dict(
                    result=dict(model_id=model["model_id"], model_event_id=model["event_id"]),
                    recorded_at=event["recorded_at"],
                )
                probability = trade_paired_baseline.trade_forward_evaluation._baseline(
                    model, expected
                )
                if probability is None or identity["probability"] != probability:
                    raise ValueError("baseline model or probability mismatch")
                method_status = "verified"
            identities.add(event["baseline_id"])
            event_ids.add(event["event_id"])
            verified.append(
                dict(
                    event,
                    baseline_verification=method_status,
                    registry_source_verification="unverified_historical_fingerprint",
                )
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid baseline registry") from exc
    receipts = _read_receipts(ledger, events, models, now)
    return [dict(event, durability_receipt=receipts.get(event["event_id"])) for event in verified]


def register_live_baseline(live_session, policy):
    """认证当前模型与来源后登记；同一基线身份幂等。"""
    if _source_hash() != _LOADED_SOURCE:
        raise ValueError("baseline registry source changed")
    with live_session.lock:
        with (
            live_session.ledger.lock,
            paired_portfolio_protocol._pinned_root(live_session.ledger) as check_root,
        ):
            start = _instant(live_session.clock())
            model_rows = live_session.ledger._read(trade_model_publish._NAME)
            model_receipts = trade_model_publish._read_receipts(
                live_session.ledger, model_rows, start
            )
            first = trade_paired_baseline.derive_live_baseline(live_session, policy)
            model_receipt = model_receipts.get(first["identity"]["model_event_id"])
            if not model_receipt or _instant(model_receipt["observed_at"]) >= start:
                raise ValueError("model persistence must precede baseline calculation")
            events = _read_validated(live_session.ledger, start)
            current = trade_paired_baseline.derive_live_baseline(live_session, policy)
            now = _instant(live_session.clock())
            if (
                _source_hash() != _LOADED_SOURCE
                or first["baseline_id"] != current["baseline_id"]
                or first["identity"] != current["identity"]
                or not start
                <= _instant(first["checked_at"])
                <= _instant(current["checked_at"])
                <= now
            ):
                raise ValueError("baseline source, identity or time changed")
            existing = [item for item in events if item["baseline_id"] == current["baseline_id"]]
            if existing:
                if existing[0]["baseline_verification"] != "verified":
                    raise ValueError("baseline method unavailable")
                check_root()
                final = _instant(live_session.clock())
                rechecked = _read_validated(live_session.ledger, final)
                if (
                    final < now
                    or next(
                        (e for e in rechecked if e["baseline_id"] == current["baseline_id"]), None
                    )
                    != existing[0]
                ):
                    raise ValueError("baseline changed during retry")
                check_root()
                return dict(existing[0], created=False)
            event = dict(
                event_id=uuid.uuid4().hex,
                baseline_id=current["baseline_id"],
                identity=current["identity"],
                status="committed",
                checked_at=current["checked_at"],
                recorded_at=now.isoformat(),
                registry_source_sha256=_LOADED_SOURCE,
            )
            event["event_sha256"] = trade_research._digest(event)
            check_root()
            live_session.ledger._append(_NAME, event)
            check_root()
            paired_portfolio_protocol._sync_ledger_directory(live_session.ledger)
            check_root()
            observed = _instant(live_session.clock())
            if observed < now:
                raise ValueError("baseline clock moved backwards")
            rechecked_models = live_session.ledger._read(trade_model_publish._NAME)
            rechecked_model_receipts = trade_model_publish._read_receipts(
                live_session.ledger, rechecked_models, observed
            )
            rechecked_baseline = trade_paired_baseline.derive_live_baseline(live_session, policy)
            if (
                rechecked_models != model_rows
                or rechecked_model_receipts.get(first["identity"]["model_event_id"])
                != model_receipt
                or rechecked_baseline["identity"] != first["identity"]
                or _source_hash() != _LOADED_SOURCE
            ):
                raise ValueError("baseline model or source changed during persistence")
            proof_time = _instant(live_session.clock())
            if proof_time < observed or proof_time < _instant(rechecked_baseline["checked_at"]):
                raise ValueError("baseline clock moved backwards during verification")
            check_root()
            receipt = dict(
                receipt_id=uuid.uuid4().hex,
                event_id_ref=event["event_id"],
                baseline_id=event["baseline_id"],
                event_sha256_ref=event["event_sha256"],
                model_receipt_sha256=model_receipt["receipt_sha256"],
                calculation_started_at=start.isoformat(),
                observed_at=proof_time.isoformat(),
                durability="file_and_ancestor_fsync_pinned_v1",
            )
            receipt["receipt_sha256"] = trade_research._digest(receipt)
            live_session.ledger._append(_RECEIPTS, receipt)
            check_root()
            final = _instant(live_session.clock())
            if final < proof_time:
                raise ValueError("baseline clock moved backwards after receipt")
            rows = _read_validated(live_session.ledger, final)
            match = next((r for r in rows if r["event_id"] == event["event_id"]), None)
            if (
                match is None
                or match["durability_receipt"] != receipt
                or _source_hash() != _LOADED_SOURCE
            ):
                raise ValueError("baseline changed during persistence")
            final_baseline = trade_paired_baseline.derive_live_baseline(live_session, policy)
            if final_baseline["identity"] != first["identity"]:
                raise ValueError("baseline changed after receipt")
            if (
                not final
                <= _instant(final_baseline["checked_at"])
                <= _instant(live_session.clock())
            ):
                raise ValueError("baseline clock moved backwards after verification")
            check_root()
            return dict(match, created=True)
