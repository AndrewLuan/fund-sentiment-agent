"""声明固定期限模型的未来配对门控规则，并计算两臂模拟动作。

FixedHorizonPairedPolicy 固定基金预算与规则、NAV 方法、影子计划、事前评价计划、
模型字节、持有开放日、窗口、门限及缺失信号回退。compare_fixed_horizon_actions
接收前向预测和 v2 评价绑定信号，重验本机记录形状、哈希、模型/预测身份与时间，
复用 paired_action_rules 和 PaperStore 日历计算基线及候选动作。固定期限净利
概率仅用于待检验的 NAV 买入门控；卖出和持有沿用 NAV 规则。

该纯计算入口由未来配对执行器在事前登记和持锁重验之后调用；输入和观察时间为
调用方声明，本文件不读取账本、认证来源、冻结协议、创建账户或订单，也不赋予
策略推广或真实交易权限。独立时钟及运行内存和磁盘一致性保持未知。
"""

from datetime import date, datetime, time
from types import SimpleNamespace
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, model_validator

from . import paired_action_rules as actions
from . import shadow_counterfactual_evaluation_signal as signals
from . import shadow_counterfactual_protocol as shadow_plans
from .models import Forecast
from .paired_portfolio_protocol import FundProtocol, _digest
from .paper import _instant, _offset, _session


class FixedHorizonPairedPolicy(BaseModel):
    """未来配对研究的声明身份、费用规则、持有期限和动作映射。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["fixed_horizon_paired_policy_v1"] = "fixed_horizon_paired_policy_v1"
    policy_name: str = Field(pattern=r"^\S+$", max_length=120)
    shadow_plan_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    evaluation_plan_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    nav_method_id: str = Field(pattern=r"^\S+$")
    frozen_at: AwareDatetime
    start_at: AwareDatetime
    end_date: date
    observation_cutoff: time
    timezone: Literal["Asia/Shanghai"] = "Asia/Shanghai"
    funds: dict[str, FundProtocol] = Field(min_length=1)
    holding_sessions: int = Field(ge=1, le=1000, strict=True)
    buy_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    sell_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    min_fixed_horizon_probability: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    unavailable_buy_fallback: Literal["nav_baseline", "hold"]
    probability_target: Literal[shadow_plans._SHADOW_TARGET] = shadow_plans._SHADOW_TARGET
    candidate_mapping: Literal["fixed_horizon_probability_buy_gate_experimental"] = (
        "fixed_horizon_probability_buy_gate_experimental"
    )
    sell_and_hold_rule: Literal["nav_thresholds_unchanged"] = "nav_thresholds_unchanged"

    @model_validator(mode="after")
    def validate_scope(self):
        actions.nav_intent(
            0.5, buy_threshold=self.buy_threshold, sell_threshold=self.sell_threshold
        )
        if (
            _instant(self.frozen_at) >= _instant(self.start_at)
            or self.start_at.astimezone(ZoneInfo(self.timezone)).date() > self.end_date
            or self.observation_cutoff.tzinfo is not None
            or any(
                len(code) != 6 or not code.isascii() or not code.isdigit() for code in self.funds
            )
        ):
            raise ValueError("invalid fixed-horizon paired scope")
        return self


def _signal_probability(report, forecast, policy, intent_id, model_status, now):
    """核验 v2 信号的声明身份和时序；外部账本/模型真实性由调用方核验。"""
    if report is None:
        return None, "signal_missing", None
    if not isinstance(report, dict):
        return None, "signal_invalid", None
    if not isinstance(model_status, dict) or (
        model_status.get("status") != "available"
        or model_status.get("model_id") != policy.model_id
        or model_status.get("model_sha256") != policy.model_sha256
        or model_status.get("target") != policy.probability_target
    ):
        return None, "model_unavailable", None
    try:
        if (
            report.get("status") != "predicted"
            or report.get("opportunity_timing") != "within_deadline"
        ):
            return None, "signal_unavailable", None
        event = report["opportunity"]
        receipt = report["opportunity_receipt"]
        result_event = report["result_event"]
        result_receipt = report["result_receipt"]
        completion = report["completion"]
        completion_observation = report["completion_observation"]
        records = {
            signals._OPPORTUNITIES: [event],
            signals._OPPORTUNITY_RECEIPTS: [receipt],
            signals._RESULTS: [result_event],
            signals._RESULT_RECEIPTS: [result_receipt],
            signals._COMPLETIONS: [completion],
            signals._COMPLETION_OBSERVATIONS: [completion_observation],
        }
        ledger = SimpleNamespace(_read=lambda name: records[name])
        events, receipts, results, observations, completions = signals._records(ledger, now)
        key = event["opportunity_id"]
        identity, context = event["identity"], event["dependencies"]
        binding, result = context["evaluation"], result_event["result"]
        signal_policy = shadow_plans.parse_protocol(context["protocol"])
        fund = signal_policy.funds[forecast.fund_code]
        protocol = binding["protocol"]
        if (
            events.get(key) != event
            or receipts.get(event["event_id"]) != receipt
            or results.get(key) != result_event
            or observations.get(key) != result_receipt
            or completions.get(key) != completion
            or report.get("result") != result
            or identity["evaluation_plan_id"] != policy.evaluation_plan_id
            or identity["plan_id"] != policy.shadow_plan_id
            or identity["model_id"] != policy.model_id
            or identity["intent_id"] != intent_id
            or identity["prediction_id"] != forecast.prediction_id
            or binding["evaluation_plan_id"] != policy.evaluation_plan_id
            or protocol["plan_id"] != policy.shadow_plan_id
            or protocol["model_id"] != policy.model_id
            or _instant(protocol["start_at"]) > _instant(forecast.information_cutoff)
            or forecast.target_nav_date.isoformat() > protocol["end_target_date"]
            or binding["model_sha256"] != policy.model_sha256
            or binding["model_event_id"] != result["model_event_id"]
            or binding["model_completion_sha256"] != result["model_completion_sha256"]
            or result["model_sha256"] != policy.model_sha256
            or result["probability_target"] != policy.probability_target
            or signal_policy.holding_sessions != policy.holding_sessions
            or signal_policy.nav_method_id != policy.nav_method_id
            or signal_policy.buy_threshold != policy.buy_threshold
            or fund.rules.model_dump(mode="json")
            != policy.funds[forecast.fund_code].rules.model_dump(mode="json")
            or context["forecast"] != forecast.model_dump(mode="json")
            or _instant(context["deadline"]) != _instant(forecast.deadline)
            or _instant(binding["completed_at"]) >= _instant(policy.frozen_at)
            or _instant(binding["model_completed_at"]) >= _instant(policy.frozen_at)
            or _instant(binding["completed_at"]) >= _instant(forecast.information_cutoff)
            or _instant(binding["model_completed_at"]) >= _instant(forecast.information_cutoff)
            or not _instant(forecast.issued_at)
            <= _instant(event["recorded_at"])
            <= _instant(receipt["observed_at"])
            <= _instant(result_event["started_at"])
            <= _instant(result_event["recorded_at"])
            <= _instant(result_receipt["observed_at"])
            <= _instant(completion["observed_at"])
            <= _instant(completion_observation["observed_at"])
            < now
            <= _instant(forecast.deadline)
        ):
            raise ValueError("signal proof or binding mismatch")
        return result["fixed_horizon_net_profit_probability"], "signal_available", key
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None, "signal_invalid", None


def compare_fixed_horizon_actions(
    policy, prediction, *, intent_id, signal=None, model_status=None, observed_at
):
    """按冻结规则返回两臂动作；信号不可用时执行协议声明的买入回退。"""
    policy = FixedHorizonPairedPolicy.model_validate(policy)
    prediction = Forecast.model_validate(prediction)
    if not isinstance(intent_id, str) or not intent_id.strip() or intent_id != intent_id.strip():
        raise ValueError("forecast intent identity required")
    now = _instant(observed_at)
    zone = ZoneInfo(policy.timezone)
    local = now.astimezone(zone)
    cutoff = datetime.combine(local.date(), policy.observation_cutoff, zone)
    deadline = _instant(prediction.deadline)
    if (
        prediction.fund_code not in policy.funds
        or prediction.method_id != policy.nav_method_id
        or prediction.mode != "forward"
        or prediction.late
        or not _instant(policy.start_at)
        <= _instant(prediction.information_cutoff)
        <= _instant(prediction.issued_at)
        <= now
        <= deadline
        or now > _instant(cutoff)
        or deadline > _instant(cutoff)
        or prediction.target_nav_date > policy.end_date
    ):
        raise ValueError("forecast outside fixed-horizon comparison window")
    rules = policy.funds[prediction.fund_code].rules
    if (
        not _session(prediction.base_nav_date, rules)
        or not _session(local.date(), rules)
        or _offset(prediction.base_nav_date, 1, rules) != prediction.target_nav_date
        or _offset(local.date(), 1, rules) != prediction.target_nav_date
        or deadline.astimezone(zone).date() != local.date()
    ):
        raise ValueError("forecast target does not match the next fund session")
    baseline = actions.nav_intent(
        prediction.p_up, buy_threshold=policy.buy_threshold, sell_threshold=policy.sell_threshold
    )
    probability, signal_status, signal_id = _signal_probability(
        signal, prediction, policy, intent_id, model_status, now
    )
    candidate, reason = baseline, "nav_threshold"
    if baseline == "buy":
        if probability is None:
            candidate = baseline if policy.unavailable_buy_fallback == "nav_baseline" else "hold"
            reason = signal_status
        else:
            decision = actions.paired_candidate_intent(
                prediction.p_up,
                probability,
                buy_threshold=policy.buy_threshold,
                sell_threshold=policy.sell_threshold,
                min_net_profit_probability=policy.min_fixed_horizon_probability,
            )
            candidate = decision["action"]
            reason = (
                "fixed_horizon_gate_met" if candidate == "buy" else "fixed_horizon_gate_not_met"
            )
    return {
        "schema": "fixed_horizon_paired_action_v1",
        "policy_sha256": _digest(policy.model_dump(mode="json")),
        "policy_frozen_at": _instant(policy.frozen_at).isoformat(),
        "shadow_plan_id": policy.shadow_plan_id,
        "evaluation_plan_id": policy.evaluation_plan_id,
        "model_id": policy.model_id,
        "model_sha256": policy.model_sha256,
        "holding_sessions": policy.holding_sessions,
        "probability_target": policy.probability_target,
        "candidate_mapping": policy.candidate_mapping,
        "intent_id": intent_id,
        "prediction_id": prediction.prediction_id,
        "fund_code": prediction.fund_code,
        "target_nav_date": prediction.target_nav_date.isoformat(),
        "information_cutoff": _instant(prediction.information_cutoff).isoformat(),
        "deadline": deadline.isoformat(),
        "observed_at": now.isoformat(),
        "nav_p_up": prediction.p_up,
        "fixed_horizon_net_profit_probability": probability,
        "signal_id": signal_id,
        "signal_status": signal_status,
        "baseline_action": baseline,
        "candidate_action": candidate,
        "candidate_reason": reason,
        "input_authentication": "caller_declared",
        "independent_time_authentication": "unknown",
        "formal_model_authorization": False,
        "strategy_improvement_validated": False,
    }
