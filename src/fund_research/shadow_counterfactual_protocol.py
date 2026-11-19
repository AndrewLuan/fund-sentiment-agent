"""固定期限反事实影子买入研究的事前协议和登记。

CounterfactualProtocol 冻结未来窗口、预测观察截止、基金规则与投入、NAV 方法、
已登记候选模型、入选条件、固定持有开放日及延迟退出处理；FundScenario 包含每只
基金的费用规则和规则来源。主策略模型的最终净盈利概率与固定期限标签使用不同
目标身份，前者只能作为描述性参照，不能冒充对新标签训练或验证的概率。
CounterfactualColdProtocol 是独立 v2 身份，明确在冻结时没有模型；解析分派保留
v1 的原始字段、规范化形式和哈希。未来登记模型不会改变既有无模型协议。
CounterfactualAutomaticProtocol 使用独立 v3 身份，增加事前依赖检查的完成凭证；
seal 写入后重验方法和受保留锁保护的主账户，再写入独立完成观察。读取者只在
完成观察有效时使用自动协议确认，v1/v2 协议沿用原有格式。未完成的 v3 仅可在
开始前重验恢复；文件的非协作并发写入和独立时间认证保持本机观察边界。

register_plan 复用 Ledger 锁、配对登记的模型/方法核验、目录 fsync 与写后观察，
在主账户保留锁内复验回执写入前后的冻结依赖，写出事前完成确认；同内容重试
复用已确认记录，未确认的已有回执保持不可用。缺回执时只在未来窗口开始前恢复。
read_plan 重新关联原方法和模型事件并报告当前依赖状态；已冻结内容保持原样。
不创建预测、模拟账户、订单或标签，不调外部模型；回执自身的持久化时序和独立
时钟仍属未知。调用方须在配置基金范围内使用本计划，并自行实现未来场景的执行。
"""

import hashlib
import re
import uuid
from datetime import date, time
from decimal import Decimal
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, model_validator

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as comparison_registry
from . import provisional_model_registry as models
from . import provisional_trade_cases as cases
from .models import Method, method_content_id
from .paired_portfolio_protocol import _digest
from .paper import FundRules, _instant

_EVENTS = "shadow_counterfactual_plans"
_RECEIPTS = "shadow_counterfactual_plan_receipts"
_CONFIRMATIONS = "shadow_counterfactual_plan_confirmations"
_AUTOMATIC_SEALS = "shadow_counterfactual_automatic_plan_seals"
_AUTOMATIC_COMPLETIONS = "shadow_counterfactual_automatic_plan_completions"
_SCHEMA = "shadow_counterfactual_plan_v1"
_SCHEMA_V2 = "shadow_counterfactual_plan_v2"
_SCHEMA_V3 = "shadow_counterfactual_plan_v3"
_RECEIPT_SCHEMA = "shadow_counterfactual_plan_receipt_v1"
_MAIN_TARGET = "positive_final_net_profit_among_completed_nonzero_cases"
_SHADOW_TARGET = "positive_final_net_profit_fixed_holding_sessions_among_completed_nonzero_cases"


class FundScenario(BaseModel):
    """一只基金的单次影子本金、模拟申赎规则及来源声明。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    amount: Decimal = Field(ge=1, allow_inf_nan=False)
    rules: FundRules
    rule_sources: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_assumptions(self):
        if self.amount * 100 != (self.amount * 100).to_integral_value():
            raise ValueError("scenario amount must be exact cents")
        if any(not source.strip() or source != source.strip() for source in self.rule_sources):
            raise ValueError("fund rule sources must be nonempty")
        return self


class CounterfactualProtocol(BaseModel):
    """冻结未来入选、固定持有期、信号身份和标签口径。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["shadow_counterfactual_protocol_v1"] = (
        "shadow_counterfactual_protocol_v1"
    )
    name: str = Field(pattern=r"^\S+$", max_length=120)
    frozen_at: AwareDatetime
    start_at: AwareDatetime
    end_date: date
    timezone: Literal["Asia/Shanghai"] = "Asia/Shanghai"
    observation_cutoff: time
    exit_submission_cutoff: time
    nav_method_id: str = Field(pattern=r"^\S+$")
    candidate_model_id: str = Field(pattern=r"^\S+$")
    candidate_model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    main_strategy_probability_target: Literal[_MAIN_TARGET] = _MAIN_TARGET
    fixed_horizon_label_target: Literal[_SHADOW_TARGET] = _SHADOW_TARGET
    current_model_use: Literal["descriptive_only_different_target"] = (
        "descriptive_only_different_target"
    )
    selection: Literal["timely_nav_buy_before_candidate_gate"] = (
        "timely_nav_buy_before_candidate_gate"
    )
    buy_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    holding_sessions: int = Field(ge=1, le=1000, strict=True)
    holding_origin: Literal["buy_execution_date"] = "buy_execution_date"
    exit_rule: Literal["submit_for_fixed_session"] = "submit_for_fixed_session"
    missed_exit_rule: Literal["wait_next_eligible_session_mark_delayed"] = (
        "wait_next_eligible_session_mark_delayed"
    )
    label_rule: Literal["fully_sold_paid_net_fees_nonzero"] = "fully_sold_paid_net_fees_nonzero"
    corporate_action_policy: Literal["registered_events_only_coverage_unknown"] = (
        "registered_events_only_coverage_unknown"
    )
    zero_profit_policy: Literal["separate_excluded_from_binary_target"] = (
        "separate_excluded_from_binary_target"
    )
    funds: dict[str, FundScenario] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_scope(self):
        zone = ZoneInfo(self.timezone)
        start = self.start_at.astimezone(zone)
        if (
            _instant(self.frozen_at) >= _instant(self.start_at)
            or start.date() > self.end_date
            or self.observation_cutoff.tzinfo is not None
            or self.exit_submission_cutoff.tzinfo is not None
            or start.time().replace(tzinfo=None) > self.observation_cutoff
            or any(
                len(code) != 6 or not code.isascii() or not code.isdigit() for code in self.funds
            )
        ):
            raise ValueError("invalid future counterfactual scope")
        if any(
            self.holding_sessions <= fund.rules.redemption_available_sessions
            for fund in self.funds.values()
        ):
            raise ValueError("holding period must allow next-session redemption submission")
        return self


class CounterfactualColdProtocol(CounterfactualProtocol):
    """在冻结时明确没有模型的固定期限观察协议。"""

    schema_version: Literal["shadow_counterfactual_protocol_v2"] = (
        "shadow_counterfactual_protocol_v2"
    )
    candidate_model_id: None = None
    candidate_model_sha256: None = None
    main_strategy_probability_target: None = None
    current_model_use: Literal["no_model_bound"] = "no_model_bound"
    model_binding: Literal["none_at_freeze"]


class CounterfactualAutomaticProtocol(CounterfactualColdProtocol):
    """自动登记的无模型协议，完成确认须包含事前依赖核验。"""

    schema_version: Literal["shadow_counterfactual_protocol_v3"] = (
        "shadow_counterfactual_protocol_v3"
    )


def parse_protocol(value):
    """按冻结 schema 验证协议，v1 不加入 v2 字段或改变规范化内容。"""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if not isinstance(value, dict):
        raise ValueError("counterfactual protocol must be an object")
    version = value.get("schema_version", "shadow_counterfactual_protocol_v1")
    if version == "shadow_counterfactual_protocol_v1":
        return CounterfactualProtocol.model_validate(value)
    if version == "shadow_counterfactual_protocol_v2":
        return CounterfactualColdProtocol.model_validate(value)
    if version == "shadow_counterfactual_protocol_v3":
        return CounterfactualAutomaticProtocol.model_validate(value)
    raise ValueError("unsupported counterfactual protocol version")


def _is_cold(policy):
    return policy["schema_version"] in {
        "shadow_counterfactual_protocol_v2",
        "shadow_counterfactual_protocol_v3",
    }


def _verify_bound_records(session, event, now):
    """逐版本重验冻结方法及可选模型的原始账本。"""
    if not _is_cold(event["identity"]["policy"]):
        return comparison_registry._verify_bound_records(session, event, now)
    if (
        comparison_registry._method(session, event["identity"]["policy"], now)
        != event["identity"]["nav_method"]
    ):
        raise ValueError("counterfactual NAV method record changed")
    if event["identity"]["model"] is not None:
        raise ValueError("model-free counterfactual contains a model binding")


def _source_hash():
    digest = hashlib.sha256()
    raw = Path(__file__).read_bytes()
    digest.update(len(raw).to_bytes(8, "big"))
    digest.update(raw)
    digest.update(comparison_registry._source_hash().encode())
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def _configuration(session, policy):
    configured = comparison_registry._configuration(session, policy)
    if policy["buy_threshold"] != session.settings.buy_threshold:
        raise ValueError("counterfactual buy threshold differs from configured strategy")
    for code, fund in session.funds.items():
        if policy["funds"][code]["rule_sources"] != fund.rule_sources:
            raise ValueError(f"counterfactual fund rule sources changed: {code}")
    configured["rule_sources"] = {
        code: policy["funds"][code]["rule_sources"] for code in sorted(session.funds)
    }
    return configured


def _records(ledger, now, *, include_unsealed=False):
    entries = ledger._read(_EVENTS)
    by_id, by_event, seen_policies = {}, {}, set()
    for event in entries:
        try:
            if set(event) != {
                "schema",
                "plan_id",
                "event_id",
                "identity",
                "policy_sha256",
                "recorded_at",
                "event_sha256",
            }:
                raise ValueError("invalid plan fields")
            identity = event["identity"]
            if set(identity) != {"policy", "configuration", "nav_method", "model", "source_sha256"}:
                raise ValueError("invalid plan identity")
            policy = parse_protocol(identity["policy"]).model_dump(mode="json")
            method = Method.model_validate(identity["nav_method"])
            model = identity["model"]
            cold = _is_cold(policy)
            model_mismatch = (
                model is not None
                if cold
                else model["model_id"] != policy["candidate_model_id"]
                or model["model_sha256"] != policy["candidate_model_sha256"]
                or _instant(model["receipt_observed_at"]) > _instant(policy["frozen_at"])
            )
            uuid.UUID(event["event_id"])
            recorded = _instant(event["recorded_at"])
            if (
                event["schema"]
                != (_SCHEMA_V3 if _automatic(policy) else _SCHEMA_V2 if cold else _SCHEMA)
                or policy != identity["policy"]
                or event["plan_id"] != _digest(identity)
                or event["policy_sha256"] != _digest(policy)
                or event["event_sha256"]
                != _digest({k: v for k, v in event.items() if k != "event_sha256"})
                or event["plan_id"] in by_id
                or event["event_id"] in by_event
                or event["policy_sha256"] in seen_policies
                or re.fullmatch(r"[a-f0-9]{64}", identity["source_sha256"]) is None
                or method.method_id != policy["nav_method_id"]
                or method_content_id(
                    name=method.name,
                    hypothesis=method.hypothesis,
                    files=method.files,
                    parent_method_id=method.parent_method_id,
                )
                != method.method_id
                or _instant(method.recorded_at) > _instant(policy["frozen_at"])
                or model_mismatch
                or not _instant(policy["frozen_at"]) <= recorded < _instant(policy["start_at"])
                or recorded > now
                or identity["configuration"]
                != {
                    "funds": sorted(policy["funds"]),
                    "rules": {k: policy["funds"][k]["rules"] for k in sorted(policy["funds"])},
                    "rule_sources": {
                        k: policy["funds"][k]["rule_sources"] for k in sorted(policy["funds"])
                    },
                }
            ):
                raise ValueError("invalid plan content or timing")
            by_id[event["plan_id"]] = event
            by_event[event["event_id"]] = event
            seen_policies.add(event["policy_sha256"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid counterfactual plan ledger") from exc
    observations = {}
    seen_receipts = set()
    for receipt in ledger._read(_RECEIPTS):
        try:
            event = by_event[receipt["event_id_ref"]]
            uuid.UUID(receipt["receipt_id"])
            if (
                set(receipt)
                != {
                    "schema",
                    "receipt_id",
                    "event_id_ref",
                    "plan_id",
                    "event_sha256_ref",
                    "observed_at",
                    "receipt_sha256",
                }
                or receipt["schema"] != _RECEIPT_SCHEMA
                or receipt["receipt_id"] in seen_receipts
                or event["event_id"] in observations
                or receipt["plan_id"] != event["plan_id"]
                or receipt["event_sha256_ref"] != event["event_sha256"]
                or receipt["receipt_sha256"]
                != _digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                or not _instant(event["recorded_at"]) <= _instant(receipt["observed_at"]) <= now
                or _instant(receipt["observed_at"])
                >= _instant(event["identity"]["policy"]["start_at"])
            ):
                raise ValueError("invalid plan receipt")
            observations[event["event_id"]] = receipt
            seen_receipts.add(receipt["receipt_id"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid counterfactual receipt ledger") from exc
    confirmations = {}
    seen_confirmations = set()
    for confirmation in ledger._read(_CONFIRMATIONS):
        try:
            event = by_event[confirmation["event_id_ref"]]
            receipt = observations[event["event_id"]]
            uuid.UUID(confirmation["confirmation_id"])
            if (
                set(confirmation)
                != {
                    "confirmation_id",
                    "event_id_ref",
                    "plan_id",
                    "event_sha256_ref",
                    "receipt_sha256_ref",
                    "confirmed_at",
                    "confirmation_sha256",
                }
                or confirmation["confirmation_id"] in seen_confirmations
                or event["event_id"] in confirmations
                or confirmation["plan_id"] != event["plan_id"]
                or confirmation["event_sha256_ref"] != event["event_sha256"]
                or confirmation["receipt_sha256_ref"] != receipt["receipt_sha256"]
                or confirmation["confirmation_sha256"]
                != _digest({k: v for k, v in confirmation.items() if k != "confirmation_sha256"})
                or not _instant(receipt["observed_at"])
                <= _instant(confirmation["confirmed_at"])
                < _instant(event["identity"]["policy"]["start_at"])
                or _instant(confirmation["confirmed_at"]) > now
            ):
                raise ValueError("invalid plan confirmation")
            confirmations[event["event_id"]] = confirmation
            seen_confirmations.add(confirmation["confirmation_id"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid counterfactual confirmation ledger") from exc
    seals = {}
    for seal in ledger._read(_AUTOMATIC_SEALS):
        try:
            event = by_event[seal["event_id_ref"]]
            confirmation = confirmations[event["event_id"]]
            uuid.UUID(seal["seal_id"])
            if (
                set(seal)
                != {
                    "seal_id",
                    "event_id_ref",
                    "plan_id",
                    "confirmation_sha256_ref",
                    "observed_at",
                    "seal_sha256",
                }
                or not _automatic(event["identity"]["policy"])
                or event["event_id"] in seals
                or seal["plan_id"] != event["plan_id"]
                or seal["confirmation_sha256_ref"] != confirmation["confirmation_sha256"]
                or seal["seal_sha256"]
                != _digest({k: v for k, v in seal.items() if k != "seal_sha256"})
                or not _instant(confirmation["confirmed_at"])
                <= _instant(seal["observed_at"])
                < _instant(event["identity"]["policy"]["start_at"])
                or _instant(seal["observed_at"]) > now
            ):
                raise ValueError("invalid automatic seal")
            seals[event["event_id"]] = seal
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid automatic plan seal ledger") from exc
    completions = {}
    for completion in ledger._read(_AUTOMATIC_COMPLETIONS):
        try:
            event = by_event[completion["event_id_ref"]]
            seal = seals[event["event_id"]]
            uuid.UUID(completion["completion_id"])
            if (
                set(completion)
                != {
                    "completion_id",
                    "event_id_ref",
                    "plan_id",
                    "seal_sha256_ref",
                    "observed_at",
                    "completion_sha256",
                }
                or event["event_id"] in completions
                or completion["plan_id"] != event["plan_id"]
                or completion["seal_sha256_ref"] != seal["seal_sha256"]
                or completion["completion_sha256"]
                != _digest({k: v for k, v in completion.items() if k != "completion_sha256"})
                or not _instant(seal["observed_at"])
                <= _instant(completion["observed_at"])
                < _instant(event["identity"]["policy"]["start_at"])
                or _instant(completion["observed_at"]) > now
            ):
                raise ValueError("invalid automatic completion")
            completions[event["event_id"]] = completion
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid automatic plan completion ledger") from exc
    if not include_unsealed:
        confirmations = {
            key: value
            for key, value in confirmations.items()
            if not _automatic(by_event[key]["identity"]["policy"]) or key in completions
        }
    return by_id, observations, confirmations


def _automatic(policy):
    return policy["schema_version"] == "shadow_counterfactual_protocol_v3"


class AutomaticDependencyUnavailable(ValueError):
    """自动登记的事前依赖不再满足检查。"""


def _seal_automatic(session, event, confirmation, guard, reserved, check):
    """在确认写入后重验依赖，再记录可供读取者使用的完成凭证。"""
    _verify_dependencies(session, event, reserved)
    guard(reserved)
    observed = _instant(session.clock())
    if (
        not _instant(confirmation["confirmed_at"])
        <= observed
        < _instant(event["identity"]["policy"]["start_at"])
    ):
        raise AutomaticDependencyUnavailable("automatic observation must precede start")
    seal = {
        "seal_id": uuid.uuid4().hex,
        "event_id_ref": event["event_id"],
        "plan_id": event["plan_id"],
        "confirmation_sha256_ref": confirmation["confirmation_sha256"],
        "observed_at": observed.isoformat(),
    }
    seal["seal_sha256"] = _digest(seal)
    session.ledger._append(_AUTOMATIC_SEALS, seal)
    comparison_registry._sync(session.ledger, _AUTOMATIC_SEALS, check)
    return seal


def _complete_automatic(session, event, seal, guard, reserved, check):
    """同步 seal 后复核依赖，并以实际时间登记事前完成观察。"""
    _verify_dependencies(session, event, reserved)
    guard(reserved)
    observed = _instant(session.clock())
    if (
        not _instant(seal["observed_at"])
        <= observed
        < _instant(event["identity"]["policy"]["start_at"])
    ):
        raise AutomaticDependencyUnavailable("automatic completion must precede start")
    completion = {
        "completion_id": uuid.uuid4().hex,
        "event_id_ref": event["event_id"],
        "plan_id": event["plan_id"],
        "seal_sha256_ref": seal["seal_sha256"],
        "observed_at": observed.isoformat(),
    }
    completion["completion_sha256"] = _digest(completion)
    session.ledger._append(_AUTOMATIC_COMPLETIONS, completion)
    comparison_registry._sync(session.ledger, _AUTOMATIC_COMPLETIONS, check)


def _result(session, event, receipt, confirmation, *, created, reserved=None):
    identity = event["identity"]
    try:
        configuration = (
            "matching"
            if _configuration(session, identity["policy"]) == identity["configuration"]
            else "changed"
        )
    except (ValueError, KeyError, TypeError):
        configuration = "changed"
    if _is_cold(identity["policy"]):
        model_status = "not_bound"
    else:
        try:
            inspected = models.inspect_provisional_candidate(
                session, identity["model"]["model_id"], _reserved_account=reserved
            )
            model_status = (
                inspected["status"]
                if inspected["model_event_id"] == identity["model"]["event_id"]
                else "changed"
            )
        except (OSError, ValueError, RuntimeError, KeyError):
            model_status = "unavailable"
    return {
        "plan_id": event["plan_id"],
        "event_id": event["event_id"],
        "event_sha256": event["event_sha256"],
        "protocol": identity["policy"],
        "recorded_at": event["recorded_at"],
        "durability_receipt": receipt if confirmation else None,
        "unconfirmed_receipt": receipt if receipt and not confirmation else None,
        "confirmation": confirmation,
        "timing_status": "before_start" if receipt and confirmation else "unknown",
        "current_configuration_status": configuration,
        "current_model_status": model_status,
        "current_source_status": "matching"
        if _source_hash() == _LOADED_SOURCE == identity["source_sha256"]
        else "changed",
        "identity_authentication": "local_registered_records",
        "independent_time_authentication": "unknown",
        "formal_model_authorization": False,
        "created": created,
    }


def _verify_dependencies(session, event, reserved):
    """在主账户写保留锁内复核全部冻结依赖。"""
    identity = event["identity"]
    policy = identity["policy"]
    now = _instant(session.clock())
    if (
        _source_hash() != _LOADED_SOURCE
        or _LOADED_SOURCE != identity["source_sha256"]
        or _configuration(session, policy) != identity["configuration"]
        or comparison_registry._method(session, policy, now) != identity["nav_method"]
        or (
            identity["model"] is not None
            if _is_cold(policy)
            else comparison_registry._model(session, policy, now, reserved) != identity["model"]
        )
    ):
        raise ValueError("counterfactual dependencies changed during registration")


def register_plan(session, protocol, *, _automatic_guard=None):
    """在同一账户保留锁内写回执并复核，最后固定事前确认。"""
    policy = parse_protocol(protocol).model_dump(mode="json")
    cold = _is_cold(policy)
    automatic = _automatic(policy)
    if automatic and not callable(_automatic_guard):
        raise ValueError("automatic plan requires guarded registration")
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check,
        cases._reserve_account(session) as reserved,
    ):
        now = _instant(session.clock())
        events, receipts, confirmations = _records(session.ledger, now, include_unsealed=True)
        if automatic:
            _automatic_guard(reserved)
        matches = [event for event in events.values() if event["policy_sha256"] == _digest(policy)]
        if len(matches) > 1:
            raise ValueError("counterfactual plan ambiguous")
        if matches:
            event = matches[0]
            comparison_registry._sync(session.ledger, _EVENTS, check)
            _verify_bound_records(session, event, now)
            receipt = receipts.get(event["event_id"])
            confirmation = confirmations.get(event["event_id"])
            if receipt is not None:
                comparison_registry._sync(session.ledger, _RECEIPTS, check)
                if confirmation is None:
                    raise ValueError("unconfirmed plan receipt cannot be recovered")
                comparison_registry._sync(session.ledger, _CONFIRMATIONS, check)
                if automatic:
                    _, _, sealed = _records(session.ledger, _instant(session.clock()))
                    if event["event_id"] not in sealed:
                        existing_seals = [
                            item
                            for item in session.ledger._read(_AUTOMATIC_SEALS)
                            if item["event_id_ref"] == event["event_id"]
                        ]
                        if existing_seals:
                            seal = existing_seals[0]
                            comparison_registry._sync(session.ledger, _AUTOMATIC_SEALS, check)
                        else:
                            seal = _seal_automatic(
                                session, event, confirmation, _automatic_guard, reserved, check
                            )
                        _complete_automatic(session, event, seal, _automatic_guard, reserved, check)
                return _result(
                    session, event, receipt, confirmation, created=False, reserved=reserved
                )
            if now >= _instant(policy["start_at"]):
                raise ValueError("plan observation missing before start")
            _verify_dependencies(session, event, reserved)
        else:
            if not _instant(policy["frozen_at"]) <= now < _instant(policy["start_at"]):
                raise ValueError("counterfactual plan registration must precede start")
            if _source_hash() != _LOADED_SOURCE:
                raise RuntimeError("counterfactual source changed; reload modules")
            configuration = _configuration(session, policy)
            method = comparison_registry._method(session, policy, now)
            model = None if cold else comparison_registry._model(session, policy, now, reserved)
            if _instant(method["recorded_at"]) > _instant(policy["frozen_at"]) or (
                model is not None
                and _instant(model["receipt_observed_at"]) > _instant(policy["frozen_at"])
            ):
                raise ValueError("plan dependencies were not available at freeze")
            recorded = _instant(session.clock())
            if recorded < now or recorded >= _instant(policy["start_at"]):
                raise ValueError("counterfactual plan registration crossed start")
            identity = {
                "policy": policy,
                "configuration": configuration,
                "nav_method": method,
                "model": model,
                "source_sha256": _LOADED_SOURCE,
            }
            event = {
                "schema": _SCHEMA_V3 if automatic else _SCHEMA_V2 if cold else _SCHEMA,
                "plan_id": _digest(identity),
                "event_id": uuid.uuid4().hex,
                "identity": identity,
                "policy_sha256": _digest(policy),
                "recorded_at": recorded.isoformat(),
            }
            event["event_sha256"] = _digest(event)
            session.ledger._append(_EVENTS, event)
            comparison_registry._sync(session.ledger, _EVENTS, check)
        _verify_dependencies(session, event, reserved)
        if automatic:
            _automatic_guard(reserved)
        observed = _instant(session.clock())
        if not _instant(event["recorded_at"]) <= observed < _instant(policy["start_at"]):
            raise ValueError("counterfactual observation must precede start")
        receipt = {
            "schema": _RECEIPT_SCHEMA,
            "receipt_id": uuid.uuid4().hex,
            "event_id_ref": event["event_id"],
            "plan_id": event["plan_id"],
            "event_sha256_ref": event["event_sha256"],
            "observed_at": observed.isoformat(),
        }
        receipt["receipt_sha256"] = _digest(receipt)
        session.ledger._append(_RECEIPTS, receipt)
        comparison_registry._sync(session.ledger, _RECEIPTS, check)
        _verify_dependencies(session, event, reserved)
        if automatic:
            _automatic_guard(reserved)
        confirmed = _instant(session.clock())
        if not observed <= confirmed < _instant(policy["start_at"]):
            raise ValueError("counterfactual confirmation must precede start")
        confirmation = {
            "confirmation_id": uuid.uuid4().hex,
            "event_id_ref": event["event_id"],
            "plan_id": event["plan_id"],
            "event_sha256_ref": event["event_sha256"],
            "receipt_sha256_ref": receipt["receipt_sha256"],
            "confirmed_at": confirmed.isoformat(),
        }
        confirmation["confirmation_sha256"] = _digest(confirmation)
        session.ledger._append(_CONFIRMATIONS, confirmation)
        comparison_registry._sync(session.ledger, _CONFIRMATIONS, check)
        if automatic:
            seal = _seal_automatic(session, event, confirmation, _automatic_guard, reserved, check)
            _complete_automatic(session, event, seal, _automatic_guard, reserved, check)
        return _result(
            session, event, receipt, confirmation, created=not matches, reserved=reserved
        )


def read_plan(session, plan_id):
    """核验已登记内容和依赖，展示事件及可能尚缺的回执。"""
    if not isinstance(plan_id, str) or re.fullmatch(r"[a-f0-9]{64}", plan_id) is None:
        raise ValueError("invalid counterfactual plan identity")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        events, receipts, confirmations = _records(session.ledger, now)
        event = events.get(plan_id)
        if event is None:
            raise ValueError("counterfactual plan unavailable")
        comparison_registry._sync(session.ledger, _EVENTS, check)
        _verify_bound_records(session, event, now)
        receipt = receipts.get(event["event_id"])
        confirmation = confirmations.get(event["event_id"])
        if receipt:
            comparison_registry._sync(session.ledger, _RECEIPTS, check)
        if confirmation:
            comparison_registry._sync(session.ledger, _CONFIRMATIONS, check)
            if _automatic(event["identity"]["policy"]):
                comparison_registry._sync(session.ledger, _AUTOMATIC_SEALS, check)
                comparison_registry._sync(session.ledger, _AUTOMATIC_COMPLETIONS, check)
        return _result(session, event, receipt, confirmation, created=False)
