# 功能概述：在前向周期开始前固定缺证时的本地模拟回退规则。
# 主要职责：register_missing_policy 固定基金、账户、频率方法、阈值及生效窗口；
# read_missing_policy 重验写后观察与当前账户身份，供缺证决策及账户执行入口使用。
# 代码库关系：复用 forward 的频率方法定义、现有 Ledger/账户锁及通用证明登记器；
# 规则独立于舆情方法版本，旧预测、旧建议和旧应用记录沿用原格式。
# 输入输出与副作用：仅追加本地政策证明；不创建预测、证据、订单或执行调度。
# 外部时间、最后一层持久时序与进程内加载源码的对应关系保持未知。

import hashlib
import types
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, model_validator

from . import forward, models, paper
from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import paired_portfolio_protocol as directories
from .models import method_content_id
from .paper import _instant, policy_sha256

_EVENTS = "sentiment_missing_policy_events"
_OBSERVATIONS = "sentiment_missing_policy_observations"
_FINALS = "sentiment_missing_policy_final_observations"
_SCHEMA = "sentiment_missing_policy_v1"


class MissingPolicyRequest(BaseModel):
    """生效时间为半开区间；回退默认采用同周期频率基线动作。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    start_at: AwareDatetime
    end_at: AwareDatetime
    action: Literal["baseline", "hold"] = "baseline"

    @model_validator(mode="after")
    def valid_window(self):
        if _instant(self.start_at) >= _instant(self.end_at):
            raise ValueError("invalid missing-evidence policy window")
        return self


def _loaded_sources():
    """逐一比较已加载关键函数与对应磁盘源码编译后的代码对象。"""
    modules = (
        (proofs, ("_save", "_records", "_sync")),
        (directories, ("_digest", "_sync_ledger_directory")),
        (forward, ("_method_definition", "_protocol")),
        (cycles, ("_paper_guard", "_paper_path")),
        (models, ("method_content_id",)),
        (paper, ("policy_sha256",)),
    )
    result = {}
    for module, names in modules:
        path = Path(module.__file__)
        raw = path.read_bytes()
        try:
            tree = compile(raw, str(path), "exec")
        except (SyntaxError, ValueError) as exc:
            raise ValueError("missing-evidence dependency source unavailable") from exc
        for name in names:
            compiled = [
                item
                for item in tree.co_consts
                if isinstance(item, types.CodeType) and item.co_name == name
            ]
            loaded = getattr(module, name, None)
            if len(compiled) != 1 or getattr(loaded, "__code__", None) != compiled[0]:
                raise ValueError("missing-evidence loaded dependency differs from source")
        result[path.name] = hashlib.sha256(raw).hexdigest()
    own = Path(__file__).read_bytes()
    module_code = compile(own, __file__, "exec")
    for name in (
        "_loaded_sources",
        "_current",
        "_all",
        "register_missing_policy",
        "read_missing_policy",
    ):
        compiled = [
            item
            for item in module_code.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        if len(compiled) != 1 or globals()[name].__code__ != compiled[0]:
            raise ValueError("missing-evidence loaded policy differs from source")
    result[Path(__file__).name] = hashlib.sha256(own).hexdigest()
    return result


def _current(session, db):
    """固定原账户政策、当前基线源码及模块字节。"""
    expected = session._initial_policy()
    state = session.paper._load(db, "sentiment")
    if state["account_id"] != "sentiment" or state["policy"] != expected:
        raise ValueError("sentiment account policy differs from configuration")
    guard = cycles._paper_guard(session.paper, db)
    definition = forward._method_definition(sorted(session.funds), session.settings.lookback_dates)
    return {
        "funds": expected["rules"],
        "thresholds": {key: expected[key] for key in ("buy_threshold", "sell_threshold")},
        "account": {
            "account_id": state["account_id"],
            "name": state["name"],
            "initial_cash": state["initial_cash"],
            "policy_sha256": policy_sha256(expected),
            "guard": guard,
        },
        "baseline_method_id": method_content_id(**definition),
        "baseline_method_name": definition["name"],
        "forecast_time": session.settings.forecast_time,
        "direct_source_sha256": _loaded_sources(),
        "loaded_function_source_equivalence": "matched_for_listed_functions",
        "runtime_dependency_equivalence": "unknown",
    }


def _all(ledger, now):
    events, observations, finals = proofs._records(ledger, now, _EVENTS, _OBSERVATIONS, _FINALS)
    ids = set()
    for event in events.values():
        ident = event["identity"]
        spec = MissingPolicyRequest.model_validate(ident["spec"])
        if (
            ident["schema"] != _SCHEMA
            or ident["policy_id"] != _SCHEMA
            or ident["fund_code"] != "all"
            or ident["target_date"] != _instant(spec.start_at).isoformat()
            or _instant(ident["decision"]["deadline"]) != _instant(spec.start_at)
            or event["record_id"] in ids
        ):
            raise ValueError("missing-evidence policy record invalid")
        ids.add(event["record_id"])
    rows = list(events.values())
    for i, event in enumerate(rows):
        a = MissingPolicyRequest.model_validate(event["identity"]["spec"])
        for other in rows[:i]:
            b = MissingPolicyRequest.model_validate(other["identity"]["spec"])
            if _instant(a.start_at) < _instant(b.end_at) and _instant(b.start_at) < _instant(
                a.end_at
            ):
                raise ValueError("overlapping missing-evidence policies")
    return events, observations, finals


def register_missing_policy(session, request):
    """登记未来生效政策；同一政策重试复用原始记录与真实观察时间。"""
    spec = MissingPolicyRequest.model_validate(request)
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        with closing(session.paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                frozen = _current(session, db)
                events, _, _ = _all(session.ledger, now)
                existing = [
                    event
                    for event in events.values()
                    if event["identity"]["spec"] == spec.model_dump(mode="json")
                ]
                if existing:
                    identity = existing[0]["identity"]
                    if identity["dependencies"] != frozen:
                        raise ValueError("missing-evidence policy dependencies changed")
                else:
                    if now >= _instant(spec.start_at):
                        raise ValueError("missing-evidence policy must precede start")
                    for item in events.values():
                        prior = MissingPolicyRequest.model_validate(item["identity"]["spec"])
                        if _instant(spec.start_at) < _instant(prior.end_at) and _instant(
                            prior.start_at
                        ) < _instant(spec.end_at):
                            raise ValueError("overlapping missing-evidence policies")
                    identity = {
                        "schema": _SCHEMA,
                        "proof_contract": "sentiment_missing_proof_v2",
                        "policy_id": _SCHEMA,
                        "fund_code": "all",
                        "target_date": _instant(spec.start_at).isoformat(),
                        "decision": {
                            "observed_at": now.isoformat(),
                            "deadline": _instant(spec.start_at).isoformat(),
                        },
                        "spec": spec.model_dump(mode="json"),
                        "dependencies": frozen,
                    }

                def validate():
                    if _current(session, db) != frozen:
                        raise ValueError("missing-evidence policy dependencies changed")
                    check()

                result = proofs._save(
                    session,
                    _EVENTS,
                    _OBSERVATIONS,
                    _FINALS,
                    identity,
                    spec.start_at,
                    check,
                    validate,
                )
                result.update(
                    execution_authorized=False,
                    independent_time_authentication="unknown",
                    final_observation_durability_authentication="unknown",
                )
                return result
            finally:
                db.rollback()


def read_missing_policy(session, policy_id):
    """按身份重验本地政策和最终观察；未完成证明保持 unknown。"""
    if not isinstance(policy_id, str) or len(policy_id) != 64:
        raise ValueError("invalid missing-evidence policy identity")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations, finals = _all(session.ledger, now)
        rows = [event for event in events.values() if event["record_id"] == policy_id]
        if len(rows) != 1:
            raise ValueError("missing-evidence policy unavailable")
        event = rows[0]
        if event["event_id"] not in observations or event["event_id"] not in finals:
            return {"status": "unknown", "reason": "policy_completion_unavailable"}
        with closing(session.paper._connect()) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            try:
                if _current(session, db) != event["identity"]["dependencies"]:
                    raise ValueError("missing-evidence policy dependencies changed")
                if _instant(session.clock()) < now:
                    raise ValueError("missing-evidence policy clock moved backwards")
                sync_rows = [
                    item
                    for item in session.ledger._read(_FINALS + "_sync_observations")
                    if item["event_id"] == event["event_id"]
                ]
                if len(sync_rows) != 1:
                    raise ValueError("missing-evidence policy final observation unavailable")
                check()
                result = {
                    "status": "registered",
                    "event": event,
                    "observation": observations[event["event_id"]],
                    "final": finals[event["event_id"]],
                    "final_sync_observation": sync_rows[0],
                    "execution_authorized": False,
                    "independent_time_authentication": "unknown",
                    "final_observation_durability_authentication": "unknown",
                }
            finally:
                db.rollback()
            if db.execute("PRAGMA data_version").fetchone()[0] != version:
                raise ValueError("missing-evidence account changed during policy read")
            current_path, current_stat = cycles._paper_path(session.paper)
            guard = event["identity"]["dependencies"]["account"]["guard"]
            if current_path != Path(guard["paper_path"]) or (
                current_stat.st_dev,
                current_stat.st_ino,
            ) != (guard["paper_dev"], guard["paper_ino"]):
                raise ValueError("missing-evidence account path changed")
            return result
