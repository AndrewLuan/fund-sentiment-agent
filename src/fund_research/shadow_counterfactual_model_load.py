"""核验并加载固定期限共同影子净利目标的本地暂定模型。

检查登记事件、写后确认、完整训练输入、独立影子账户与净值证明、模型字节和
运行身份；可信本地 Ledger 与模型目录是反序列化的前提。未来信号调用者必须
提供实际信息截止时刻，且该时刻严格晚于模型登记完成观察。此检查提供模型在
截止前完成的本机证据；信号本身的截止前生成还需独立冻结与写后观察。
返回内存模型和目标身份；前向预测、收益评价及策略授权由后续模块完成。
训练快照检查是本机某次观察；最终快照锁释放后，非协作写入仍可并发发生。
"""

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import joblib
from sklearn.pipeline import Pipeline

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import shadow_counterfactual_model_registry as models
from . import shadow_counterfactual_training as training
from . import trusted_model_bytes
from .paper import _instant


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source_hash()


def _inspect(session, model_id, *, cutoff=None, load=False):
    if (
        not isinstance(model_id, str)
        or len(model_id) != 64
        or any(c not in "0123456789abcdef" for c in model_id)
    ):
        raise ValueError("invalid fixed-horizon model identity")
    try:
        with (
            session.lock,
            session.ledger.lock,
            directories._pinned_root(session.ledger) as check_root,
        ):
            now = _instant(session.clock())
            events, receipts, confirmations, completions, uncertain = models._records(
                session.ledger, now
            )
            found = [event for event in events.values() if event["model_id"] == model_id]
            if len(found) != 1:
                return {"status": "unavailable", "reason": "model_not_registered"}
            event = found[0]
            event_id = event["event_id"]
            receipt, confirmation = receipts.get(event_id), confirmations.get(event_id)
            completion = completions.get(event_id)
            if (
                receipt is None
                or confirmation is None
                or completion is None
                or event_id in uncertain
            ):
                return {"status": "unavailable", "reason": "model_confirmation_unknown"}
            identity, evaluation = event["identity"], event["evaluation"]
            source = models._source_identity()
            if (
                _source_hash() != _LOADED_SOURCE
                or source != models._LOADED_SOURCE
                or source != identity["source_identity"]
            ):
                return {"status": "unavailable", "reason": "source_or_environment_changed"}
            candidate = identity["candidate"]
            if (
                evaluation.get("status") != "completed"
                or evaluation.get("evaluation_mode") != "development_only"
                or evaluation.get("formal_model_authorization") is not False
                or evaluation.get("label_target") != training._TARGET
                or evaluation.get("label_quality") != training._QUALITY
                or evaluation.get("plan_id") != identity["plan_id"]
                or evaluation.get("training_cutoff") != identity["training_cutoff"]
                or evaluation.get("input_sha256") != identity["input_sha256"]
                or evaluation.get("selected") != candidate
                or evaluation.get("candidates", {}).get(candidate, {}).get("status") != "eligible"
                or evaluation.get("runtime_identity") != source["runtime"]
                or evaluation.get("selection_policy_sha256")
                != directories._digest(evaluation["selection_policy"])
            ):
                return {"status": "unavailable", "reason": "model_target_or_evaluation_invalid"}
            training._policy(evaluation["selection_policy"])
            if load:
                if cutoff is None:
                    raise ValueError("information cutoff required for model use")
                use_at = _instant(cutoff)
                if not _instant(completion["observed_at"]) < use_at <= now:
                    return {
                        "status": "unavailable",
                        "reason": "completion_not_before_information_cutoff",
                    }
            snapshot = training._snapshot(session, identity["plan_id"], identity["training_cutoff"])
            if (
                directories._digest(snapshot) != identity["input_sha256"]
                or snapshot["samples"] != evaluation["samples"]
            ):
                return {"status": "unavailable", "reason": "training_input_changed"}
            root = session.root / "shadow-counterfactual-models"
            if root.is_symlink():
                raise ValueError("model directory symlink rejected")
            model_root = SimpleNamespace(root=root)
            with (
                models._reserve_training(session, evaluation) as check_training,
                directories._pinned_root(model_root) as check_model,
            ):
                for name in (
                    models._EVENTS,
                    models._RECEIPTS,
                    models._CONFIRMATIONS,
                    models._COMPLETIONS,
                ):
                    registry._sync(session.ledger, name, check_root)
                if uncertain:
                    registry._sync(session.ledger, models._UNCERTAINTIES, check_root)
                data = trusted_model_bytes.read_bytes(root, event["model_sha256"])
                check_training()
                result = {
                    "status": "available",
                    "model_id": model_id,
                    "event_id": event_id,
                    "target": training._TARGET,
                    "label_quality": training._QUALITY,
                    "candidate": candidate,
                    "training_cutoff": identity["training_cutoff"],
                    "model_confirmed_at": confirmation["observed_at"],
                    "model_completed_at": completion["observed_at"],
                    "model_sha256": event["model_sha256"],
                    "plan_id": identity["plan_id"],
                    "runtime_source_equivalence": "unknown",
                    "completion_durability_authentication": "unknown",
                    "independent_time_authentication": "unknown",
                    "formal_model_authorization": False,
                }
                if load:
                    model = joblib.load(io.BytesIO(data))
                    if type(model) is not Pipeline or [int(x) for x in model.classes_] != [0, 1]:
                        raise ValueError("invalid fixed-horizon model pipeline")
                    result["model"] = model
                    result["information_cutoff"] = use_at.isoformat()
                check_root()
                check_model()
                check_training()
                after = models._records(session.ledger, _instant(session.clock()))
                if (
                    after[0].get(event_id) != event
                    or after[1].get(event_id) != receipt
                    or after[2].get(event_id) != confirmation
                    or after[3].get(event_id) != completion
                    or event_id in after[4]
                    or models._source_identity() != source
                    or _source_hash() != _LOADED_SOURCE
                    or trusted_model_bytes.read_bytes(root, event["model_sha256"]) != data
                ):
                    return {
                        "status": "unavailable",
                        "reason": "model_dependencies_changed_during_check",
                    }
            snapshot_after = training._snapshot(
                session, identity["plan_id"], identity["training_cutoff"]
            )
            after_release = models._records(session.ledger, _instant(session.clock()))
            if (
                snapshot_after != snapshot
                or after_release[0].get(event_id) != event
                or after_release[1].get(event_id) != receipt
                or after_release[2].get(event_id) != confirmation
                or after_release[3].get(event_id) != completion
                or event_id in after_release[4]
                or models._source_identity() != source
                or _source_hash() != _LOADED_SOURCE
                or trusted_model_bytes.read_bytes(root, event["model_sha256"]) != data
            ):
                return {
                    "status": "unavailable",
                    "reason": "model_dependencies_changed_during_check",
                }
            check_root()
            result["training_snapshot_observation_scope"] = "local_observation_non_atomic"
            result["inspection_completed_at"] = _instant(session.clock()).isoformat()
            return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "unavailable", "reason": "model_verification_failed", "detail": str(exc)}


def inspect_counterfactual_model(session, model_id):
    """只读返回确认、训练输入及模型文件的当前可用状态。"""
    return _inspect(session, model_id)


def load_counterfactual_model(session, model_id, *, information_cutoff):
    """加载可信模型；未来信号还需自行核验证据和调用时间。"""
    return _inspect(session, model_id, cutoff=information_cutoff, load=True)
