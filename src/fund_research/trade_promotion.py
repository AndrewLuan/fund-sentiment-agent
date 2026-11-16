"""对已认证未来观察提出开发候选状态转换，不写账本或改变策略。

调用方负责认证模型、基线、策略使用、事件覆盖及逐笔收益；本函数仅校验
投影和时间。协议在未来窗口前冻结，20 笔账户提醒采用独立口径。
"""

import math
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .paper import _instant
from .trade_research import _digest


class PromotionProtocol(BaseModel):
    """冻结的未来样本、配对指标和风险门槛。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
    candidate_id: str = Field(min_length=1)
    baseline_id: str = Field(min_length=1)
    frozen_at: str
    window_start: date
    window_end: date
    min_groups: int = Field(ge=1, strict=True)
    min_dates: int = Field(ge=1, strict=True)
    min_per_class: int = Field(ge=1, strict=True)
    min_brier_improvement: float = Field(ge=0, allow_inf_nan=False)
    min_mean_net_return: float = Field(allow_inf_nan=False)
    max_single_loss: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_window(self):
        if (
            self.candidate_id == self.baseline_id
            or self.window_start > self.window_end
            or _instant(self.frozen_at).astimezone(ZoneInfo("Asia/Shanghai")).date()
            >= self.window_start
        ):
            raise ValueError("protocol must precede a valid future window")
        return self


def propose_transition(
    protocol: PromotionProtocol,
    current: Literal["observing", "eligible", "active", "suspended", "rolled_back"],
    snapshot: dict,
    *,
    now,
):
    """对调用方已认证快照提出转换；标签、来源及使用证明缺失时保持未知。"""
    if not isinstance(protocol, PromotionProtocol) or current not in (
        "observing",
        "eligible",
        "active",
        "suspended",
        "rolled_back",
    ):
        raise ValueError("invalid protocol or current state")
    instant = _instant(now)
    protocol_hash = _digest(protocol.model_dump(mode="json"))
    result = dict(
        current=current,
        proposed="suspended" if current == "active" else current,
        execution_target="baseline",
        status="unknown",
        reasons=[],
        protocol_sha256=protocol_hash,
        metrics=None,
    )
    if current == "rolled_back":
        result.update(status="terminal", reasons=["already_rolled_back"])
        return result
    try:
        if (
            snapshot["candidate_id"] != protocol.candidate_id
            or snapshot["baseline_id"] != protocol.baseline_id
        ):
            raise ValueError("identity mismatch")
        observed = _instant(snapshot["observed_at"])
        if observed > instant:
            raise ValueError("snapshot from future")
        rows = snapshot["rows"]
        if not isinstance(rows, list):
            raise ValueError("invalid rows")
        if current in ("active", "suspended"):
            identities = Counter(
                row.get("case_id")
                for row in rows
                if isinstance(row, dict) and isinstance(row.get("case_id"), str)
            )
            for row in rows:
                try:
                    identity = row["case_id"]
                    day_raw = row["target_nav_date"]
                    day = date.fromisoformat(day_raw)
                    signal_at = _instant(row["signal_recorded_at"])
                    available = _instant(row["label_available_at"])
                    net = Decimal(str(row["net_return"]))
                    if (
                        not isinstance(identity, str)
                        or not identity
                        or identities[identity] != 1
                        or day.isoformat() != day_raw
                        or not protocol.window_start <= day <= protocol.window_end
                        or row.get("coverage_verified") is not True
                        or row.get("strategy_usage_verified") is not True
                        or row.get("status") != "completed"
                        or not _instant(protocol.frozen_at)
                        <= signal_at
                        <= _instant(row["deadline"])
                        or signal_at > observed
                        or signal_at.astimezone(ZoneInfo("Asia/Shanghai")).date() >= day
                        or available > observed
                        or available.astimezone(ZoneInfo("Asia/Shanghai")).date() < day
                        or not net.is_finite()
                    ):
                        continue
                    if net < -Decimal(str(protocol.max_single_loss)):
                        result.update(
                            proposed="rolled_back",
                            status="risk_triggered",
                            reasons=["single_loss_limit_exceeded"],
                        )
                        return result
                except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError):
                    continue
        valid, seen, groups = [], set(), {}
        incomplete = False
        for row in rows:
            identity = row["case_id"]
            if not isinstance(identity, str) or not identity or identity in seen:
                raise ValueError("duplicate case identity")
            seen.add(identity)
            day_raw = row["target_nav_date"]
            day = date.fromisoformat(day_raw)
            if (
                day.isoformat() != day_raw
                or not protocol.window_start <= day <= protocol.window_end
            ):
                raise ValueError("case outside window")
            group = row["independence_group"]
            if not isinstance(group, str) or not group:
                raise ValueError("independence group unavailable")
            if group in groups and groups[group] != day:
                raise ValueError("independence group spans dates")
            groups[group] = day
            if (
                row.get("coverage_verified") is not True
                or row.get("strategy_usage_verified") is not True
                or row.get("source_independence") != "candidate_independent"
                or row.get("status") != "completed"
            ):
                incomplete = True
                continue
            available = _instant(row["label_available_at"])
            if available > observed or available.astimezone(ZoneInfo("Asia/Shanghai")).date() < day:
                raise ValueError("label availability invalid")
            signal_at = _instant(row["signal_recorded_at"])
            if (
                signal_at > _instant(row["deadline"])
                or signal_at < _instant(protocol.frozen_at)
                or signal_at > observed
                or signal_at.astimezone(ZoneInfo("Asia/Shanghai")).date() >= day
            ):
                raise ValueError("signal timing invalid")
            p, b = row["candidate_probability"], row["baseline_probability"]
            if any(
                isinstance(x, bool)
                or not isinstance(x, (int, float))
                or not math.isfinite(x)
                or not 0 <= x <= 1
                for x in (p, b)
            ):
                raise ValueError("paired probabilities invalid")
            net = Decimal(str(row["net_return"]))
            if not net.is_finite():
                raise ValueError("net return unavailable")
            if net.is_zero():
                incomplete = True
                continue
            valid.append((day, group, int(net > 0), float(p), float(b), net))
        if current in ("active", "suspended") and any(
            row[5] < -Decimal(str(protocol.max_single_loss)) for row in valid
        ):
            result.update(
                proposed="rolled_back",
                status="risk_triggered",
                reasons=["single_loss_limit_exceeded"],
            )
            return result
        if incomplete:
            result["reasons"].append("coverage_pairing_or_strategy_use_unknown")
            return result
        if observed.astimezone(ZoneInfo("Asia/Shanghai")).date() <= protocol.window_end:
            result["reasons"].append("evaluation_window_open")
            return result
        group_labels = defaultdict(set)
        for row in valid:
            group_labels[row[1]].add(row[2])
        counts = [sum(labels == {label} for labels in group_labels.values()) for label in (0, 1)]
        dates = defaultdict(list)
        for row in valid:
            dates[row[0]].append(row)
        if (
            len(groups) < protocol.min_groups
            or len(dates) < protocol.min_dates
            or min(counts, default=0) < protocol.min_per_class
        ):
            result["reasons"].append("independent_sample_threshold_unmet")
            return result

        def brier(index):
            return sum(
                sum((r[index] - r[2]) ** 2 for r in group) / len(group) for group in dates.values()
            ) / len(dates)

        candidate, baseline = brier(3), brier(4)
        mean_net = sum(sum(r[5] for r in group) / len(group) for group in dates.values()) / len(
            dates
        )
        improvement = baseline - candidate
        result["metrics"] = dict(
            groups=len(groups),
            dates=len(dates),
            brier=candidate,
            baseline_brier=baseline,
            improvement=improvement,
            mean_net_return=str(mean_net),
        )
        if (
            mean_net < Decimal(str(protocol.min_mean_net_return))
            or improvement < protocol.min_brier_improvement
        ):
            if current in ("active", "suspended"):
                result.update(
                    proposed="rolled_back",
                    status="risk_triggered",
                    reasons=["performance_threshold_failed"],
                )
            else:
                result.update(
                    proposed="observing",
                    status="threshold_unmet",
                    reasons=["performance_threshold_failed"],
                )
        else:
            if current == "suspended":
                result.update(
                    proposed="suspended",
                    status="eligible",
                    reasons=["new_resume_transition_required"],
                )
            else:
                result.update(
                    proposed="active" if current == "active" else "eligible",
                    execution_target="candidate" if current == "active" else "baseline",
                    status="eligible",
                    reasons=[],
                )
        return result
    except (KeyError, TypeError, ValueError, InvalidOperation, ArithmeticError) as exc:
        result["reasons"].append(f"invalid_or_unknown: {type(exc).__name__}: {exc}")
        return result
