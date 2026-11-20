# 功能概述：事前登记到账影子模型的独立模拟采用评价政策。
# 主要职责：冻结评价门槛、未来计划身份与完整写后观察。
# 代码库关系：复用 future 计划及 local_event_proofs；不执行订单。
# 输入输出与副作用：向本地账本追加事件，时钟和持久性认证保持未知。
import hashlib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import local_event_proofs as proofs
from . import paid_shadow_future as future
from . import paired_portfolio_protocol as directories
from .paper import _instant

_NAMES = (
    "paid_shadow_adoption_policies",
    "paid_shadow_adoption_policy_observations",
    "paid_shadow_adoption_policy_finals",
)
_UNCERTAIN = set()


class PolicyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    threshold: float = Field(ge=0, le=1, allow_inf_nan=False, strict=True)
    min_cases: int = Field(ge=1, strict=True)
    min_dates: int = Field(ge=1, strict=True)
    min_net_improvement: float = Field(ge=0, allow_inf_nan=False, strict=True)

    @model_validator(mode="after")
    def valid_sample_counts(self):
        if self.min_dates > self.min_cases:
            raise ValueError("minimum dates exceeds minimum cases")
        return self


def _source():
    root = Path(__file__).parent
    names = (
        "paid_shadow_adoption_policy.py",
        "paid_shadow_adoption_comparison.py",
        "paid_shadow_adoption_assessment.py",
        "paid_shadow_future_evaluation.py",
        "shadow_advice_horizon_research.py",
        "experiment.py",
    )
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def _result(status, **kwargs):
    return dict(
        status=status,
        scope="independent_simulation_research",
        main_strategy_authorized=False,
        order_authorized=False,
        independent_time_authentication="unknown",
        loaded_runtime_equivalence="unknown",
        **kwargs,
    )


def read_policy(session, policy_id):
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            events, observations, finals = proofs._records(
                session.ledger, _instant(session.clock()), *_NAMES
            )
            found = [e for e in events.values() if e["record_id"] == policy_id]
            if not found:
                return _result("waiting", reason="policy_unavailable")
            if len(found) != 1:
                raise ValueError("policy_identity_ambiguous")
            event = found[0]
            i = event["identity"]
            key = (str(session.ledger.root.resolve()), i["policy_id"])
            if (
                key in _UNCERTAIN
                or event["event_id"] not in observations
                or event["event_id"] not in finals
            ):
                return _result("unknown", reason="policy_completion_unavailable", event=event)
            plan = future.read_plan(session, i["policy_id"])
            if (
                plan.get("status") != "locally_recorded"
                or plan["event"]["event_sha256"] != i["plan_event_sha256"]
                or plan["event"]["identity"]["plan"] != i["plan"]
            ):
                raise ValueError("policy_plan_changed")
            spec = future.FuturePlan.model_validate(i["plan"])
            if (
                i["fund_code"] != spec.action
                or _instant(i["target_date"]) != _instant(spec.start_at)
                or _instant(i["decision"]["deadline"]) != _instant(spec.start_at)
                or _instant(plan["sync_observation"]["observed_at"])
                >= _instant(i["decision"]["observed_at"])
            ):
                raise ValueError("policy_scope_or_time_invalid")
            PolicyRequest.model_validate(i["policy"])
            if i["source_hashes"] != _source() or i["policy_sha256"] != directories._digest(
                i["policy"]
            ):
                raise ValueError("policy_identity_changed")
            sync = [
                s
                for s in session.ledger._read(_NAMES[2] + "_sync_observations")
                if s["event_id"] == event["event_id"]
            ]
            if len(sync) != 1:
                raise ValueError("policy_sync_unavailable")
            check()
            return _result(
                "locally_recorded", policy_id=policy_id, event=event, sync_observation=sync[0]
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result("unknown", reason="policy_read_unavailable", detail=str(exc))


def register_policy(session, plan_id, request):
    try:
        policy = PolicyRequest.model_validate(request).model_dump(mode="json")
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            plan = future.read_plan(session, plan_id)
            if plan.get("status") != "locally_recorded":
                return _result("unknown", reason="plan_unavailable")
            spec = future.FuturePlan.model_validate(plan["event"]["identity"]["plan"])
            events, _, _ = proofs._records(session.ledger, now, *_NAMES)
            for event in events.values():
                i = event["identity"]
                if i["policy_id"] == plan_id:
                    if i["policy"] != policy:
                        return _result("conflict", reason="policy_already_registered")
                    return read_policy(session, event["record_id"])
            if now >= _instant(spec.start_at):
                return _result("waiting", reason="future_window_started")
            if _instant(plan["sync_observation"]["observed_at"]) >= now:
                return _result("waiting", reason="plan_observation_not_before_policy")
            source = _source()
            identity = {
                "policy_id": plan_id,
                "fund_code": spec.action,
                "target_date": _instant(spec.start_at).isoformat(),
                "decision": {
                    "observed_at": now.isoformat(),
                    "deadline": _instant(spec.start_at).isoformat(),
                },
                "plan": plan["event"]["identity"]["plan"],
                "plan_event_sha256": plan["event"]["event_sha256"],
                "policy": policy,
                "policy_sha256": directories._digest(policy),
                "source_hashes": source,
            }

            def validate():
                check()
                current = future.read_plan(session, plan_id)
                if (
                    current.get("status") != "locally_recorded"
                    or current["event"] != plan["event"]
                    or _source() != source
                ):
                    raise ValueError("policy_dependency_changed")

            key = (str(session.ledger.root.resolve()), plan_id)
            _UNCERTAIN.add(key)
            saved = proofs._save(
                session, *_NAMES, identity, _instant(spec.start_at), check, validate
            )
            if saved["status"] != "observed":
                return _result(
                    "unknown", reason="policy_write_incomplete", event=saved.get("event")
                )
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded",
                policy_id=saved["event"]["record_id"],
                event=saved["event"],
                sync_observation=saved["final_sync_observation"],
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        return _result("unknown", reason="policy_registration_unavailable", detail=str(exc))
