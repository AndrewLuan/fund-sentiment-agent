# 功能概述：为逐条买卖影子建议事前冻结固定期限监督协议。
# 主要职责：注册和读取未来窗口、基金规则、模拟资金、假设卖出及固定期限退出。
# 代码库关系：复用 PaperStore 基金规则、Ledger、周期账户身份和本地写后证明。
# 输入输出与副作用：只追加协议与证明；不创建建议、场景、订单或最终收益。
# 价格变化、已到账净利、卖出假设对照和主账户胜率各自使用独立口径。

import hashlib
import re
import types
from contextlib import closing
from copy import deepcopy
from datetime import date, time
from decimal import Decimal
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from filelock import Timeout
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import main_strategy_policy as account_identity
from . import paired_portfolio_protocol as directories
from . import paper as paper_module
from . import shadow_advice_horizon_contract as contract
from . import shadow_horizon_function_hashes as function_hashes
from . import shadow_horizon_implementation_proof as implementation_proof
from .paper import FeeBand, FundRules, _instant, policy_sha256

_EVENTS = "shadow_advice_horizon_protocols"
_OBSERVATIONS = "shadow_advice_horizon_observations"
_FINALS = "shadow_advice_horizon_finals"
_SCHEMA = "shadow_advice_horizon_v2"
_SCOPE = "shadow_advice_horizon"
_ZONE = ZoneInfo("Asia/Shanghai")
_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class SellHoldingPolicy(BaseModel):
    """每条卖出建议的持仓假设；实际净值与成本于建议当日冻结。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    units: Decimal = Field(gt=0, allow_inf_nan=False)
    holding_days: int = Field(ge=1, strict=True)
    cost_basis: Literal["units_times_latest_nav"]
    assumption_source: str = Field(min_length=1)
    nav_source: str = Field(min_length=1)

    @model_validator(mode="after")
    def canonical_sources(self):
        if any(
            value != value.strip() or not value
            for value in (self.assumption_source, self.nav_source)
        ):
            raise ValueError("canonical shadow holding sources required")
        return self


class AdviceHorizonFund(BaseModel):
    """冻结每只基金的规则、买入预算和假设持仓口径。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rules: FundRules
    rule_sources: list[str] = Field(min_length=1)
    buy_amount: Decimal = Field(ge=1, allow_inf_nan=False)
    buy_amount_source: str = Field(min_length=1)
    sell_holding: SellHoldingPolicy

    @model_validator(mode="after")
    def canonical_assumptions(self):
        if self.buy_amount * 100 != (self.buy_amount * 100).to_integral_value():
            raise ValueError("shadow budget must be exact cents")
        if self.buy_amount_source != self.buy_amount_source.strip() or any(
            not value or value != value.strip() for value in self.rule_sources
        ):
            raise ValueError("canonical shadow sources required")
        return self


class AdviceHorizonProtocol(BaseModel):
    """未来每条建议的固定期限与模拟退出规则。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["shadow_advice_horizon_v1", "shadow_advice_horizon_v2"] = _SCHEMA
    start_at: AwareDatetime
    end_date: date
    timezone: Literal["Asia/Shanghai"] = "Asia/Shanghai"
    exit_submission_cutoff: time
    holding_sessions: int = Field(default=10, ge=1, le=1000, strict=True)
    holding_origin: Literal["advice_target_open_session"] = "advice_target_open_session"
    exit_rule: Literal["submit_for_fixed_session"] = "submit_for_fixed_session"
    delayed_exit: Literal["next_eligible_session_mark_delayed"] = (
        "next_eligible_session_mark_delayed"
    )
    sell_control: Literal["same_assumed_holding_fixed_horizon"] = (
        "same_assumed_holding_fixed_horizon"
    )
    target: Literal["paid_net_profit_and_paired_holding_control"] = (
        "paid_net_profit_and_paired_holding_control"
    )
    universe: Literal["all_registered_buy_and_sell_advice"] = "all_registered_buy_and_sell_advice"
    missing_evidence: Literal["separate_non_sentiment_origin"] = "separate_non_sentiment_origin"
    main_account_win_rate: Literal["excluded"] = "excluded"
    corporate_action_coverage: Literal["unknown_unless_verified"] = "unknown_unless_verified"
    funds: dict[str, AdviceHorizonFund] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_window(self):
        local = self.start_at.astimezone(_ZONE)
        if (
            self.exit_submission_cutoff.tzinfo is not None
            or local.date() > self.end_date
            or any(re.fullmatch(r"[0-9]{6}", code) is None for code in self.funds)
            or any(
                self.holding_sessions <= item.rules.redemption_available_sessions
                for item in self.funds.values()
            )
        ):
            raise ValueError("invalid shadow horizon window or fund rules")
        return self


_POLICY_CLASS = AdviceHorizonProtocol
_POLICY_VALIDATOR = _POLICY_CLASS.__pydantic_validator__
_POLICY_SERIALIZER = _POLICY_CLASS.__pydantic_serializer__
_MODELS = (SellHoldingPolicy, AdviceHorizonFund, AdviceHorizonProtocol, FundRules, FeeBand)
_VALIDATORS = tuple(item.__pydantic_validator__ for item in _MODELS)
_SERIALIZERS = tuple(item.__pydantic_serializer__ for item in _MODELS)
_BASE_VALIDATE = BaseModel.model_validate.__func__
_IDENTITY_FN = account_identity._function_identity
_CONTRACT_FUNCTIONS = {
    name: getattr(contract, name)
    for name in (
        "capture_contract",
        "verify_archived_contract",
        "compatible",
        "verify_compatible",
        "_model_identity",
    )
}
_SEMANTIC_FUNCTIONS = {
    name: getattr(contract.semantic_compile, name)
    for name in ("inspect_functions", "archived_functions")
}
_IMPLEMENTATION_FUNCTIONS = {
    name: getattr(implementation_proof, name)
    for name in (
        "_match_hash",
        "_source",
        "verify_implementation_sources",
        "freeze_implementation",
        "historical_implementation_matches",
    )
}
_FUNCTION_HASHES = {
    name: getattr(function_hashes, name)
    for name in ("archived_function_hash", "verify_function_records")
}
_FUNCTION_ALIAS_BINDING = tuple(function_hashes._BINDING.items())
_FUNCTION_ALIAS_PROTOCOL = tuple(function_hashes._PROTOCOL.items())


def _policy(value):
    """在入口冻结调用方输入并验证已加载的协议模型。"""
    if (
        AdviceHorizonProtocol is not _POLICY_CLASS
        or _POLICY_CLASS.__pydantic_validator__ is not _POLICY_VALIDATOR
        or _POLICY_CLASS.__pydantic_serializer__ is not _POLICY_SERIALIZER
        or getattr(BaseModel.model_validate, "__func__", None) is not _BASE_VALIDATE
        or any(
            current is not saved
            for current, saved in zip(
                (SellHoldingPolicy, AdviceHorizonFund, AdviceHorizonProtocol, FundRules, FeeBand),
                _MODELS,
            )
        )
        or any(
            model.__pydantic_validator__ is not saved for model, saved in zip(_MODELS, _VALIDATORS)
        )
        or any(
            model.__pydantic_serializer__ is not saved
            for model, saved in zip(_MODELS, _SERIALIZERS)
        )
        or any(
            getattr(model.model_validate, "__func__", None) is not _BASE_VALIDATE
            for model in _MODELS
        )
    ):
        raise ValueError("shadow horizon policy model changed")
    raw = (
        _POLICY_SERIALIZER.to_python(value, mode="json")
        if isinstance(value, _POLICY_CLASS)
        else deepcopy(value)
    )
    policy = _POLICY_VALIDATOR.validate_python(raw)
    if (
        type(policy) is not _POLICY_CLASS
        or _POLICY_CLASS.__pydantic_validator__ is not _POLICY_VALIDATOR
    ):
        raise ValueError("shadow horizon policy unavailable")
    return policy


def _source():
    """固定本模块和复用的直接证明入口；进程内代码变化时拒绝登记。"""
    raw = Path(__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _LOADED_SOURCE:
        raise ValueError("shadow horizon source changed")
    if account_identity._function_identity is not _IDENTITY_FN:
        raise ValueError("shadow horizon identity checker changed")
    for name, function in _CONTRACT_FUNCTIONS.items():
        if getattr(contract, name) is not function:
            raise ValueError("shadow semantic verifier binding changed")
        _IDENTITY_FN(function)
    for name, function in _SEMANTIC_FUNCTIONS.items():
        if getattr(contract.semantic_compile, name) is not function:
            raise ValueError("shadow semantic compiler binding changed")
        _IDENTITY_FN(function)
    for name, function in _IMPLEMENTATION_FUNCTIONS.items():
        if getattr(implementation_proof, name) is not function:
            raise ValueError("shadow implementation verifier binding changed")
        _IDENTITY_FN(function)
    if (
        tuple(function_hashes._BINDING.items()) != _FUNCTION_ALIAS_BINDING
        or tuple(function_hashes._PROTOCOL.items()) != _FUNCTION_ALIAS_PROTOCOL
    ):
        raise ValueError("shadow implementation function mapping changed")
    for name, function in _FUNCTION_HASHES.items():
        if getattr(function_hashes, name) is not function:
            raise ValueError("shadow implementation function verifier binding changed")
        _IDENTITY_FN(function)
    compiled = compile(raw, __file__, "exec")
    for name in (
        "_policy",
        "_source",
        "_configuration",
        "_frozen_configuration",
        "_records",
        "_result",
        "register_protocol",
        "_read_protocol",
        "historical_implementation_matches",
        "read_protocol",
        "read_historical_protocol",
    ):
        matches = [
            item
            for item in compiled.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        if (
            len(matches) != 1
            or getattr(globals()[name], "__code__", None) != matches[0]
            or getattr(globals()[name], "__globals__", None) is not globals()
        ):
            raise ValueError("shadow horizon loaded code changed")
    names = (
        "paper.py",
        "local_event_proofs.py",
        "paired_portfolio_protocol.py",
        "forward_cycle_registry.py",
        "main_strategy_policy.py",
    )
    functions = {
        "proof.save": proofs._save,
        "proof.records": proofs._records,
        "proof.sync": proofs._sync,
        "cycle.guard": cycles._paper_guard,
        "cycle.path": cycles._paper_path,
        "account.identity": account_identity._account,
        "account.sources": account_identity._sources,
        "account.connection": account_identity._connection_identity,
        "account.policy": policy_sha256,
        "ledger.digest": directories._digest,
    }
    return {
        "module_sha256": _LOADED_SOURCE,
        "dependencies": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in names
        },
        "functions": {name: _IDENTITY_FN(function) for name, function in functions.items()},
    }


def _configuration(session, db, policy):
    """核对协议与当前基金、预算、假设及已有账户静态身份。"""
    if not session.settings.enabled or not session.settings.shadow_enabled:
        raise ValueError("shadow configuration unavailable")
    if set(policy.funds) != set(session.funds) or set(session.settings.shadow_sell_policies) != set(
        session.funds
    ):
        raise ValueError("shadow fund or sell policy coverage unavailable")
    from . import live

    identity = account_identity._account(session, db)
    initial_policy = session._initial_policy()
    accounts = {}
    for account in ("frequency", "sentiment"):
        state = session.paper._load(db, account)
        if (
            state["account_id"] != account
            or state["name"] != live.ACCOUNT_NAMES[account]
            or state["policy"] != initial_policy
            or Decimal(str(state["initial_cash"])) != Decimal(str(session.settings.initial_cash))
        ):
            raise ValueError("shadow strategy account identity unavailable")
        accounts[account] = {
            "account_id": account,
            "name": state["name"],
            "initial_cash": state["initial_cash"],
            "policy_sha256": policy_sha256(initial_policy),
        }
    for code, value in policy.funds.items():
        live = session.funds[code]
        if (
            value.rules.model_dump(mode="json") != live.rules.model_dump(mode="json")
            or value.rule_sources != live.rule_sources
            or value.buy_amount != Decimal(session.settings.shadow_buy_amounts[code])
            or value.buy_amount_source != session.settings.shadow_buy_sources[code]
            or value.sell_holding
            != SellHoldingPolicy.model_validate(session.settings.shadow_sell_policies[code])
        ):
            raise ValueError("shadow horizon fund configuration changed")
    return {
        "guard": identity["guard"],
        "accounts": accounts,
        "shadow_version": session.settings.shadow_version,
        "account_source": identity["source_identity"],
    }


def _frozen_configuration(session, db, saved, *, semantic_contract=False):
    """复核历史账户身份，使用登记时固定的规则和资金配置。"""
    if set(saved) != {"guard", "accounts", "shadow_version", "account_source"}:
        raise ValueError("frozen shadow configuration invalid")
    if session.paper._load is not paper_module.PaperStore._load:
        raise ValueError("frozen shadow account reader changed")
    if set(saved["accounts"]) != {"frequency", "sentiment"}:
        raise ValueError("frozen shadow account scope invalid")
    if cycles._paper_guard(session.paper, db) != saved["guard"]:
        raise ValueError("frozen shadow account guard changed")
    if not semantic_contract and account_identity._sources() != saved["account_source"]:
        raise ValueError("frozen shadow account implementation changed")
    for account, expected in saved["accounts"].items():
        state = session.paper._load(db, account)
        current = {
            "account_id": state["account_id"],
            "name": state["name"],
            "initial_cash": state["initial_cash"],
            "policy_sha256": policy_sha256(state["policy"]),
        }
        if current != expected:
            raise ValueError("frozen shadow account identity changed")
    return saved


def _records(session, now):
    events, observations, finals = proofs._records(
        session.ledger, now, _EVENTS, _OBSERVATIONS, _FINALS
    )
    ordered = []
    for event in events.values():
        identity = event["identity"]
        policy = _policy(identity["policy"])
        payload = _POLICY_SERIALIZER.to_python(policy, mode="json")
        expected_keys = {
            "policy_id",
            "fund_code",
            "target_date",
            "decision",
            "policy",
            "configuration",
            "source",
        }
        if policy.schema_version == "shadow_advice_horizon_v2":
            expected_keys.add("semantic_contract")
        if (
            set(identity) != expected_keys
            or identity["policy_id"] != _SCOPE
            or identity["fund_code"] != "all"
            or identity["target_date"] != policy.start_at.astimezone(_ZONE).date().isoformat()
            or identity["policy"] != payload
            or set(identity["decision"]) != {"observed_at", "deadline"}
            or _instant(identity["decision"]["deadline"]) != _instant(policy.start_at)
        ):
            raise ValueError("shadow horizon event invalid")
        for previous in ordered:
            if (
                _instant(policy.start_at) < _instant(previous.start_at)
                and policy.end_date >= previous.start_at.astimezone(_ZONE).date()
                or _instant(previous.start_at) <= _instant(policy.start_at)
                and previous.end_date >= policy.start_at.astimezone(_ZONE).date()
            ):
                raise ValueError("overlapping shadow horizon windows")
        ordered.append(policy)
    return events, observations, finals


def _result(status, **fields):
    return {
        "status": status,
        **fields,
        "scope": "local_shadow_simulation",
        "execution_authorized": False,
        "main_account_win_rate": "excluded",
        "independent_time_authentication": "unknown",
        "final_observation_durability_authentication": "unknown",
    }


def register_protocol(session, policy):
    """在未来窗口前登记事前协议；中断后只读恢复已完成身份。"""
    requested = _policy(policy)
    payload = _POLICY_SERIALIZER.to_python(requested, mode="json")
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, observations, finals = _records(session, now)
            matches = [event for event in events.values() if event["identity"]["policy"] == payload]
            if len(matches) > 1:
                raise ValueError("shadow horizon identity ambiguous")
            if matches:
                event = matches[0]
                if event["event_id"] not in observations or event["event_id"] not in finals:
                    return _result(
                        "unknown",
                        reason="protocol_observation_incomplete",
                        protocol_id=event["record_id"],
                        created=False,
                    )
                return {**read_protocol(session, event["record_id"]), "created": False}
            if now >= _instant(requested.start_at):
                return _result("waiting", reason="future_start_required")
            path, info = cycles._paper_path(session.paper)
            with closing(session.paper._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    account_identity._connection_identity(db, path, info)
                    config = _configuration(session, db, requested)
                    implementation = _source()
                    semantic = (
                        contract.capture_contract(session.root / "shadow-horizon-sources")
                        if requested.schema_version == "shadow_advice_horizon_v2"
                        else None
                    )
                    identity = {
                        "policy_id": _SCOPE,
                        "fund_code": "all",
                        "target_date": requested.start_at.astimezone(_ZONE).date().isoformat(),
                        "decision": {
                            "observed_at": now.isoformat(),
                            "deadline": _instant(requested.start_at).isoformat(),
                        },
                        "policy": payload,
                        "configuration": config,
                        "source": implementation,
                    }
                    if semantic is not None:
                        identity["semantic_contract"] = semantic

                    def validate():
                        account_identity._connection_identity(db, path, info)
                        if (
                            _instant(session.clock()) >= _instant(requested.start_at)
                            or _configuration(session, db, requested) != config
                            or _source() != implementation
                            or semantic is not None
                            and contract.verify_compatible(
                                semantic, session.root / "shadow-horizon-sources"
                            )["status"]
                            != "compatible"
                        ):
                            raise ValueError("shadow horizon dependencies changed")
                        check()

                    for prior in events.values():
                        old = _policy(prior["identity"]["policy"])
                        if (
                            _instant(requested.start_at) <= _instant(old.start_at)
                            and requested.end_date >= old.start_at.astimezone(_ZONE).date()
                            or _instant(old.start_at) < _instant(requested.start_at)
                            and old.end_date >= requested.start_at.astimezone(_ZONE).date()
                        ):
                            raise ValueError("overlapping shadow horizon windows")
                    saved = proofs._save(
                        session,
                        _EVENTS,
                        _OBSERVATIONS,
                        _FINALS,
                        identity,
                        requested.start_at,
                        check,
                        validate,
                    )
                    return _result(
                        "ready" if saved["status"] == "observed" else "unknown",
                        protocol_id=saved["event"]["record_id"],
                        event=saved["event"],
                        created=saved["created"],
                        current_dependencies="matched"
                        if saved["status"] == "observed"
                        else "unknown",
                    )
                finally:
                    db.rollback()
    except Timeout:
        return _result("waiting", reason="protocol_locked")


def _read_protocol(session, protocol_id, *, historical):
    """核验已登记协议；历史模式校验冻结账户而非新配置。"""
    if not isinstance(protocol_id, str) or re.fullmatch(r"[0-9a-f]{64}", protocol_id) is None:
        raise ValueError("invalid shadow horizon protocol identity")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, observations, finals = _records(session, now)
        matches = [event for event in events.values() if event["record_id"] == protocol_id]
        if len(matches) != 1:
            raise ValueError("shadow horizon protocol unavailable")
        event = matches[0]
        if event["event_id"] not in observations or event["event_id"] not in finals:
            return _result(
                "unknown", reason="protocol_observation_incomplete", protocol_id=protocol_id
            )
        syncs = [
            row
            for row in session.ledger._read(_FINALS + "_sync_observations")
            if row["event_id"] == event["event_id"]
        ]
        if len(syncs) != 1:
            return _result(
                "unknown", reason="protocol_observation_incomplete", protocol_id=protocol_id
            )
        try:
            path, info = cycles._paper_path(session.paper)
            with closing(session.paper._connect()) as db:
                version = db.execute("PRAGMA data_version").fetchone()[0]
                db.execute("BEGIN")
                try:
                    account_identity._connection_identity(db, path, info)
                    policy = _policy(event["identity"]["policy"])
                    semantic = policy.schema_version == "shadow_advice_horizon_v2"
                    current = (
                        _frozen_configuration(
                            session,
                            db,
                            event["identity"]["configuration"],
                            semantic_contract=semantic,
                        )
                        if historical
                        else _configuration(session, db, policy)
                    )
                    current_source = _source()
                    source_ok = (
                        contract.verify_compatible(
                            event["identity"]["semantic_contract"],
                            session.root / "shadow-horizon-sources",
                        )["status"]
                        == "compatible"
                        if semantic and historical
                        else current_source == event["identity"]["source"]
                    )
                    if semantic and not historical:
                        current = {
                            **current,
                            "account_source": event["identity"]["configuration"]["account_source"],
                        }
                        source_ok = (
                            contract.verify_compatible(
                                event["identity"]["semantic_contract"],
                                session.root / "shadow-horizon-sources",
                            )["status"]
                            == "compatible"
                        )
                    if current != event["identity"]["configuration"] or not source_ok:
                        raise ValueError("protocol dependencies changed")
                    after = _instant(session.clock())
                    if after < now:
                        raise ValueError("shadow horizon clock moved backwards")
                    reread, reobserved, refinal = _records(session, after)
                    if (
                        reread.get(event["event_id"]) != event
                        or reobserved.get(event["event_id"]) != observations[event["event_id"]]
                        or refinal.get(event["event_id"]) != finals[event["event_id"]]
                        or [
                            row
                            for row in session.ledger._read(_FINALS + "_sync_observations")
                            if row["event_id"] == event["event_id"]
                        ]
                        != syncs
                    ):
                        raise ValueError("protocol proof changed")
                    account_identity._connection_identity(db, path, info)
                    check()
                finally:
                    db.rollback()
                if db.execute("PRAGMA data_version").fetchone()[0] != version:
                    raise ValueError("protocol account changed during read")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return _result(
                "unknown",
                reason="protocol_dependencies_unavailable",
                detail=str(exc),
                protocol_id=protocol_id,
            )
        return _result(
            "ready",
            protocol_id=protocol_id,
            event=event,
            observation=observations[event["event_id"]],
            final=finals[event["event_id"]],
            final_sync_observation=syncs[0],
            **(
                {"frozen_account_dependencies": "matched", "current_configuration": "not_checked"}
                if historical
                else {"current_dependencies": "matched", "current_configuration": "matched"}
            ),
        )


def read_protocol(session, protocol_id):
    """以当前配置核验，供新的建议绑定使用。"""
    return _read_protocol(session, protocol_id, historical=False)


def read_historical_protocol(session, protocol_id):
    """以登记时冻结的账户和规则核验已登记场景。"""
    return _read_protocol(session, protocol_id, historical=True)


def historical_implementation_matches(session, binding, saved, current, frozen, module):
    """验证旧订单的冻结实现；v2 使用协议中归档的语义。"""
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    item = binding["event"]["identity"]["binding"]
    plan = read_historical_protocol(session, item["protocol_id"])
    if plan.get("status") != "ready":
        return False
    return implementation_proof.historical_implementation_matches(
        session, plan, saved, current, frozen, module
    )
