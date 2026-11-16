"""从可信模型登记重建日期等权训练频率基线。"""

import hashlib
import json
from pathlib import Path

from . import trade_forward_evaluation, trade_model_load, trade_research
from .paper import _instant


def _method_hash():
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(trade_forward_evaluation.__file__)):
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


_LOADED_METHOD = _method_hash()


def derive_live_baseline(live_session, policy):
    """认证当前模型及训练清单，返回可重建的开发基线身份。"""
    policy = json.loads(trade_research._canonical(policy))
    with live_session.lock:
        with live_session.ledger.lock:
            if _method_hash() != _LOADED_METHOD:
                raise ValueError("baseline method changed")
            loaded = trade_model_load.load_live_candidate(live_session, policy)
            model = loaded["registry"]
            signal_ref = dict(
                result=dict(model_id=model["model_id"], model_event_id=model["event_id"]),
                recorded_at=model["recorded_at"],
            )
            probability = trade_forward_evaluation._baseline(model, signal_ref)
            if probability is None:
                raise ValueError("training frequency baseline unavailable")
            current = trade_model_load.load_live_candidate(live_session, policy)
            if current["registry"] != model:
                raise ValueError("model registration or training manifest changed")
            if _method_hash() != _LOADED_METHOD:
                raise ValueError("baseline method changed")
            checked = _instant(live_session.clock())
            if checked < _instant(current["checked_at"]) or _instant(
                current["checked_at"]
            ) < _instant(loaded["checked_at"]):
                raise ValueError("baseline clock moved backwards")
            identity = dict(
                protocol="training_date_equal_frequency_v1",
                model_id=model["model_id"],
                model_event_id=model["event_id"],
                model_sha256=model["model_sha256"],
                training_manifest_sha256=model["manifest_sha256"],
                method_sha256=_LOADED_METHOD,
                probability=probability,
            )
            return dict(
                status="provisional",
                evaluation_mode="development_only",
                baseline_id=trade_research._digest(identity),
                identity=identity,
                checked_at=checked.isoformat(),
            )
