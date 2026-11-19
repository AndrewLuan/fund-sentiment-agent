"""固定暂定模拟组合比较协议，并计算 NAV 基线和净盈利门控动作。

ProvisionalComparisonPolicy 复用配对组合的基金费率、模拟本金和比较阈值模型，
固定未来窗口、NAV 方法、候选模型及买入门槛；基金范围由调用方配置。
compare_actions 接收已冻结的 Forecast、候选收益信号和本机观察时间，复用
paired_action_rules 计算两个动作；复用 PaperStore 的基金日历核对预测基准日、
目标日以及提交观察和截止时刻，保证目标日与模拟器可提交的下一开放日一致。
信号缺失、身份或时序不匹配时，候选动作回退
到 NAV 基线；卖出与持有使用 NAV 原规则。净盈利概率和 NAV 上涨概率分别保留。

本模块是无副作用的纯计算层：调用方负责读取并核验账本、模型和时间，提供的
信号及模型状态标记为调用方声明；该层不创建模拟账户、写事件、下单或切换策略。
协议内容哈希、预测和信号身份随结果返回，便于未来比较入口固定输入及版本。
"""

import uuid
from datetime import date
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, model_validator

from . import paired_action_rules as rules
from . import provisional_future_signal as signals
from .models import Forecast
from .paired_portfolio_protocol import EvaluationThresholds, FundProtocol, _digest
from .paper import _instant, _offset, _session


class ProvisionalComparisonPolicy(BaseModel):
    """声明可配置基金、未来窗口、收益门控及配对评价阈值。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["provisional_comparison_policy_v1"] = "provisional_comparison_policy_v1"
    policy_name: str = Field(pattern=r"^\S+$", max_length=120)
    nav_method_id: str = Field(pattern=r"^\S+$")
    candidate_model_id: str = Field(pattern=r"^\S+$")
    candidate_model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    frozen_at: AwareDatetime
    start_at: AwareDatetime
    end_date: date
    timezone: Literal["Asia/Shanghai"] = "Asia/Shanghai"
    funds: dict[str, FundProtocol]
    buy_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    sell_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    min_net_profit_probability: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    evaluation: EvaluationThresholds
    min_groups: int = Field(ge=1, strict=True)
    min_per_class: int = Field(ge=1, strict=True)
    min_brier_improvement: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    max_single_loss: Decimal = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_scope(self):
        rules.nav_intent(0.5, buy_threshold=self.buy_threshold, sell_threshold=self.sell_threshold)
        if (
            not self.funds
            or any(
                len(code) != 6 or not code.isascii() or not code.isdigit() for code in self.funds
            )
            or _instant(self.frozen_at) >= _instant(self.start_at)
            or self.start_at.astimezone(ZoneInfo(self.timezone)).date() > self.end_date
        ):
            raise ValueError("invalid future comparison scope")
        return self


def _signal_probability(signal, prediction, policy, model_status, now):
    """验证调用方提供的信号结构及时间，返回可用概率或明确的回退原因。"""
    if signal is None:
        return None, "signal_missing", None
    if not isinstance(signal, dict):
        return None, "signal_invalid", None
    if not isinstance(model_status, dict) or (
        model_status.get("model_id") != policy.candidate_model_id
        or model_status.get("status") != "available"
    ):
        return None, "model_unavailable", None
    try:
        event_keys = {
            "schema",
            "signal_id",
            "event_id",
            "identity",
            "dependency_sha256",
            "started_at",
            "recorded_at",
            "deadline",
            "result",
            "event_sha256",
        }
        event = {key: signal[key] for key in event_keys}
        identity, result, receipt = event["identity"], event["result"], signal["durability_receipt"]
        if (
            not isinstance(identity, dict)
            or not isinstance(result, dict)
            or not isinstance(receipt, dict)
        ):
            raise ValueError("invalid signal content")
        if set(identity) != {"model_id", "intent_id", "prediction_id", "protocol"}:
            raise ValueError("signal identity invalid")
        if set(receipt) != {
            "event_id",
            "signal_id",
            "event_sha256",
            "observed_at",
            "receipt_sha256",
        }:
            raise ValueError("signal receipt invalid")
        uuid.UUID(event["event_id"])
        probability = result["net_profit_probability"]
        if (
            event["schema"] != signals._SCHEMA
            or identity["protocol"] != signals._SCHEMA
            or event["signal_id"] != _digest(identity)
            or event["event_sha256"]
            != _digest({k: v for k, v in event.items() if k != "event_sha256"})
            or receipt["receipt_sha256"]
            != _digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
            or receipt["event_id"] != event["event_id"]
            or receipt["signal_id"] != event["signal_id"]
            or receipt["event_sha256"] != event["event_sha256"]
            or signal.get("timing_status") != "within_deadline"
            or identity["model_id"] != policy.candidate_model_id
            or identity["prediction_id"] != prediction.prediction_id
            or result["model_sha256"] != policy.candidate_model_sha256
            or result["probability_target"] != signals._TARGET
            or result["label_quality"] != signals._QUALITY
            or result["formal_model_authorization"] is not False
            or result["fund_code"] != prediction.fund_code
            or result["target_nav_date"] != prediction.target_nav_date.isoformat()
            or result["evidence_ids"] != prediction.evidence_ids
            or not rules._probability(result["nav_p_up"])
            or result["nav_p_up"] != prediction.p_up
            or _instant(result["information_cutoff"]) != _instant(prediction.information_cutoff)
            or _instant(event["deadline"]) != _instant(prediction.deadline)
            or not rules._probability(probability)
        ):
            raise ValueError("signal identity mismatch")
        observed = _instant(receipt["observed_at"])
        if not (
            _instant(prediction.issued_at)
            <= _instant(event["started_at"])
            <= _instant(event["recorded_at"])
            <= observed
            < now
            <= _instant(prediction.deadline)
        ):
            return None, "signal_time_unavailable", event["signal_id"]
        return float(probability), "signal_available", event["signal_id"]
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return None, "signal_invalid", None


def compare_actions(policy, prediction, *, signal=None, model_status=None, observed_at):
    """计算同一预测的两臂动作，并标记本机暂定比较及收益信号回退。"""
    policy = ProvisionalComparisonPolicy.model_validate(policy)
    prediction = Forecast.model_validate(prediction)
    now = _instant(observed_at)
    if (
        prediction.fund_code not in policy.funds
        or prediction.method_id != policy.nav_method_id
        or prediction.mode != "forward"
        or prediction.late
        or not _instant(policy.start_at)
        <= _instant(prediction.information_cutoff)
        <= _instant(prediction.issued_at)
        <= now
        <= _instant(prediction.deadline)
        or prediction.target_nav_date > policy.end_date
    ):
        raise ValueError("forecast does not belong to the active future comparison")
    # 与 PaperStore.submit_order 一致，模拟申请按北京时间的下一基金开放日成交。
    fund_rules = policy.funds[prediction.fund_code].rules
    local_zone = ZoneInfo(policy.timezone)
    deadline_day = _instant(prediction.deadline).astimezone(local_zone).date()
    observed_day = now.astimezone(local_zone).date()
    if (
        not _session(prediction.base_nav_date, fund_rules)
        or _offset(prediction.base_nav_date, 1, fund_rules) != prediction.target_nav_date
        or _offset(observed_day, 1, fund_rules) != prediction.target_nav_date
        or _offset(deadline_day, 1, fund_rules) != prediction.target_nav_date
    ):
        raise ValueError("forecast target is not the next eligible fund session")
    baseline = rules.nav_intent(
        prediction.p_up, buy_threshold=policy.buy_threshold, sell_threshold=policy.sell_threshold
    )
    q, signal_reason, signal_id = _signal_probability(signal, prediction, policy, model_status, now)
    candidate = baseline
    reason = "nav_threshold"
    if baseline == "buy":
        if q is None:
            reason = signal_reason
        else:
            result = rules.paired_candidate_intent(
                prediction.p_up,
                q,
                buy_threshold=policy.buy_threshold,
                sell_threshold=policy.sell_threshold,
                min_net_profit_probability=policy.min_net_profit_probability,
            )
            candidate, reason = result["action"], result["reason"]
    policy_identity = policy.model_dump(mode="json")
    return {
        "schema": "provisional_comparison_action_v1",
        "policy_sha256": _digest(policy_identity),
        "policy_frozen_at": policy.frozen_at.isoformat(),
        "nav_method_id": policy.nav_method_id,
        "candidate_model_id": policy.candidate_model_id,
        "candidate_model_sha256": policy.candidate_model_sha256,
        "prediction_id": prediction.prediction_id,
        "fund_code": prediction.fund_code,
        "target_nav_date": prediction.target_nav_date.isoformat(),
        "information_cutoff": prediction.information_cutoff.isoformat(),
        "prediction_issued_at": prediction.issued_at.isoformat(),
        "deadline": prediction.deadline.isoformat(),
        "data_snapshot_sha256": prediction.data_snapshot_sha256,
        "evidence_ids": list(prediction.evidence_ids),
        "observed_at": now.isoformat(),
        "nav_p_up": prediction.p_up,
        "net_profit_probability": q,
        "signal_id": signal_id,
        "signal_status": signal_reason,
        "baseline_action": baseline,
        "candidate_action": candidate,
        "candidate_reason": reason,
        "label_quality": "provisional_simulated_ledger",
        "probability_target": signals._TARGET,
        "input_authentication": "caller_supplied",
        "formal_model_authorization": False,
    }
