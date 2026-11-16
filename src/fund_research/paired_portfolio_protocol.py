# 功能概述：将连续配对模拟组合的前向协议固定到现有 Ledger，保留版本与登记时间。
# 主要职责：PairedProtocol 校验范围、预算、费用及日期规则；register/replay 在 Ledger
# 文件锁内追加与核验完整版本链。相同内容重试复用，变更生成新版本，不回写历史。
# 代码库关系：复用 FundRules、Ledger JSONL/fsync 与注入时钟；模型、基线和动作方法
# 当前均是调用者声明，身份状态保持 unavailable，禁止将本协议当作已认证执行授权。
# 输入输出与副作用：仅写指定 Ledger 的协议事件；不创建账户、订单或训练模型。
# 损坏或半截 JSONL 报错并保留原文件；时间须来自调用者提供的 Ledger 可信时钟。

import hashlib
import json
import uuid
from datetime import date, datetime, time
from decimal import Decimal
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from .paper import FundRules, _instant

_NAME = "paired_portfolio_protocols"
_FUNDS = {"003096", "022653", "023520"}


class IdentityDeclaration(BaseModel):
    """调用者声明的模型或动作规则身份，认证状态由外部另行核验。"""

    model_config = ConfigDict(extra="forbid")
    identity: str = Field(min_length=1, max_length=200)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class FundProtocol(BaseModel):
    """一只基金的初始资金与冻结的交易规则。"""

    model_config = ConfigDict(extra="forbid")
    initial_budget: Decimal = Field(gt=0, allow_inf_nan=False)
    rules: FundRules


class EvaluationThresholds(BaseModel):
    """评价样本、净收益差及风险门槛，均由登记者预先声明。"""

    model_config = ConfigDict(extra="forbid")
    min_completed: int = Field(ge=1, strict=True)
    min_dates: int = Field(ge=1, strict=True)
    min_excess_return: Decimal = Field(allow_inf_nan=False)
    max_drawdown: Decimal = Field(ge=0, le=1, allow_inf_nan=False)
    max_unknown_fraction: Decimal = Field(ge=0, le=1, allow_inf_nan=False)


class PairedProtocol(BaseModel):
    """固定完整未来比较输入；所有身份与交易规则均为声明。"""

    model_config = ConfigDict(extra="forbid")
    group: str = Field(pattern=r"^\S+$", max_length=120)
    candidate_model: IdentityDeclaration
    baseline_method: IdentityDeclaration
    candidate_action_rule: IdentityDeclaration
    baseline_action_rule: IdentityDeclaration
    funds: dict[str, FundProtocol]
    start_at: AwareDatetime
    end_date: date
    observation_cutoff: time
    timezone: Literal["Asia/Shanghai"]
    thresholds: EvaluationThresholds

    @model_validator(mode="after")
    def validate_scope(self):
        from zoneinfo import ZoneInfo

        if set(self.funds) != _FUNDS:
            raise ValueError("three configured fund codes required")
        if self.observation_cutoff.tzinfo is not None:
            raise ValueError("cutoff must use declared timezone")
        final_cutoff = datetime.combine(
            self.end_date, self.observation_cutoff, tzinfo=ZoneInfo(self.timezone)
        )
        if self.start_at > final_cutoff:
            raise ValueError("no calendar cutoff opportunity within protocol window")
        return self


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _read(ledger, now):
    events = ledger._read(_NAME)
    latest, seen = {}, set()
    for event in events:
        try:
            content = PairedProtocol.model_validate(event["protocol"]).model_dump(mode="json")
            group = content["group"]
            prior = latest.get(group)
            if (
                event["event_id"] in seen
                or event["protocol_sha256"] != _digest(content)
                or event["event_sha256"]
                != _digest({k: v for k, v in event.items() if k != "event_sha256"})
                or event["previous_event_id"] != (prior["event_id"] if prior else None)
                or type(event["version"]) is not int
                or event["version"] < 1
                or event["version"] != (prior["version"] + 1 if prior else 1)
                or event["identity_status"] != "unavailable"
                or not _instant(event["recorded_at"]) < _instant(content["start_at"])
                or _instant(event["recorded_at"]) > now
                or (prior and _instant(event["recorded_at"]) < _instant(prior["recorded_at"]))
            ):
                raise ValueError("invalid paired protocol chain")
            uuid.UUID(event["event_id"])
            seen.add(event["event_id"])
            latest[group] = event
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid paired protocol chain") from exc
    return events, latest


def register(ledger, protocol):
    """在锁内登记未来协议，身份未认证时保持 unavailable。"""
    content = PairedProtocol.model_validate(protocol).model_dump(mode="json")
    with ledger.lock:
        now = _instant(ledger.clock())
        _, latest = _read(ledger, now)
        prior = latest.get(content["group"])
        digest = _digest(content)
        if prior and prior["protocol_sha256"] == digest:
            return dict(prior, created=False)
        if _instant(content["start_at"]) <= now:
            raise ValueError("registration must precede start")
        event = dict(
            event_id=uuid.uuid4().hex,
            protocol=content,
            protocol_sha256=digest,
            previous_event_id=prior["event_id"] if prior else None,
            version=prior["version"] + 1 if prior else 1,
            recorded_at=now.isoformat(),
            identity_status="unavailable",
        )
        event["event_sha256"] = _digest(event)
        ledger._append(_NAME, event)
        return dict(event, created=True)


def replay(ledger):
    """读取完整链及当前版本；身份不可认证时不能触发模拟。"""
    with ledger.lock:
        events, latest = _read(ledger, _instant(ledger.clock()))
        return dict(events=events, latest=latest, identity_status="unavailable")
