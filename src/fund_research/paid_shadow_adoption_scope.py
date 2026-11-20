# 功能概述：核对采用研究的预测、阈值与下一基金开放日。
# 主要职责：以冻结的载体政策和动作时间重验预测适用范围。
# 代码库关系：供回退动作和配对执行器共用基金规则与 NAV 阈值。
# 输入输出与副作用：只读计算，返回 NAV 基线动作。

from datetime import date
from decimal import Decimal
from zoneinfo import ZoneInfo

from . import paired_action_rules
from .paper import FundRules, _instant, _offset, _session


def validate_forecast(policy, forecast, *, decision_at, deadline, baseline=None):
    """检查时间与基金范围，并按载体冻结阈值计算基线动作。"""
    decision = _instant(decision_at)
    end = _instant(deadline)
    rules = FundRules.model_validate(policy["funds"][forecast.fund_code]["rules"])
    zone = ZoneInfo(policy.get("timezone", "Asia/Shanghai"))
    direction = paired_action_rules.nav_intent(
        forecast.p_up,
        buy_threshold=policy["buy_threshold"],
        sell_threshold=policy["sell_threshold"],
    )
    if (
        forecast.method_id != policy["nav_method_id"]
        or forecast.target_nav_date > date.fromisoformat(policy["end_date"])
        or _instant(forecast.deadline) != end
        or _instant(forecast.information_cutoff) < _instant(policy["start_at"])
        or not _instant(forecast.information_cutoff)
        <= _instant(forecast.issued_at)
        <= decision
        < end
        or not _session(forecast.base_nav_date, rules)
        or _offset(forecast.base_nav_date, 1, rules) != forecast.target_nav_date
        or _offset(decision.astimezone(zone).date(), 1, rules) != forecast.target_nav_date
        or _offset(end.astimezone(zone).date(), 1, rules) != forecast.target_nav_date
        or forecast.mode != "forward"
        or forecast.late
        or (baseline is not None and direction != baseline)
    ):
        raise ValueError("prediction_carrier_scope_mismatch")
    return direction


def match_action(forecast, identity):
    """核对已固定动作与预测身份。"""
    if (
        forecast.fund_code != identity["fund_code"]
        or forecast.target_nav_date.isoformat() != identity["target_date"]
        or Decimal(str(forecast.p_up)) != Decimal(identity["nav_p_up"])
    ):
        raise ValueError("prediction_carrier_scope_mismatch")
