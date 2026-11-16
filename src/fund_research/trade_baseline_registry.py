"""将可信模型的日期等权频率基线登记至研究账本。"""

import hashlib
import math
import re
import uuid
from pathlib import Path

from . import trade_model_publish, trade_paired_baseline, trade_research
from .paper import _instant

_NAME = "trade_baseline_registry"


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
    return verified


def register_live_baseline(live_session, policy):
    """认证当前模型与来源后登记；同一基线身份幂等。"""
    if _source_hash() != _LOADED_SOURCE:
        raise ValueError("baseline registry source changed")
    first = trade_paired_baseline.derive_live_baseline(live_session, policy)
    with live_session.lock:
        with live_session.ledger.lock:
            start = _instant(live_session.clock())
            events = _read_validated(live_session.ledger, start)
            current = trade_paired_baseline.derive_live_baseline(live_session, policy)
            now = _instant(live_session.clock())
            if (
                _source_hash() != _LOADED_SOURCE
                or first["baseline_id"] != current["baseline_id"]
                or first["identity"] != current["identity"]
                or _instant(first["checked_at"]) > start
                or _instant(current["checked_at"]) < start
                or now < _instant(current["checked_at"])
            ):
                raise ValueError("baseline source, identity or time changed")
            existing = [item for item in events if item["baseline_id"] == current["baseline_id"]]
            if existing:
                if existing[0]["baseline_verification"] != "verified":
                    raise ValueError("baseline method unavailable")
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
            live_session.ledger._append(_NAME, event)
            return dict(event, created=True)
