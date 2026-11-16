"""将已保存概率交给现有基金模拟引擎，研究晚间信号的成交时延和费用。

ReplayProbability绑定基金、基准/目标日及各候选概率；replay_saved_probabilities先检查
完整共同面板、下一开放日及NAV覆盖，再创建独占研究目录。模拟时钟逐日推进，原NAV
observed_at保留为实际获取范围；传给引擎的时间显式采用当日晚间可得的档案假设。
LiveSession._orders复用现有阈值、等额预算及未完成订单规则，PaperStore负责成交、
确认、可赎回份额、手续费、到账与权益曲线。每个候选及现金/买入持有各有独立账户。
结果保存全部订单、期末份额及待处理资金，期末按最后目标日估值。该入口只消费给定
概率，输出为development_reuse、archive_assumption及暂定单位净值场景。
副作用限定为调用者指定的新目录中的研究数据库；已有目录拒绝复用。代码不获取行情、
训练模型、登记正式预测或调用LiveSession.cycle/refresh/apply_sentiment。
研究运行器负责冻结输入、时限、失败及结果保存；测试用合成NAV验证经济时序。
"""

from datetime import date, datetime, time, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from pydantic import model_validator

from .experiment import _date_column
from .ledger import validate_history
from .live import SHANGHAI, LiveSession, LiveSettings
from .models import ArchiveCaseWindow, FundCode, Nonempty, Probability, Record
from .paper import _offset, _session


class ReplayProbability(Record):
    fund_code: FundCode
    base_nav_date: date
    target_nav_date: date
    probabilities: dict[Nonempty, Probability]

    @model_validator(mode="after")
    def ordered_dates(self):
        if self.base_nav_date >= self.target_nav_date or not self.probabilities:
            raise ValueError("回放概率须包含候选及递增的基准/目标日期")
        if {"cash", "buy_hold"} & self.probabilities.keys():
            raise ValueError("cash与buy_hold保留给对照账户")
        return self


def replay_saved_probabilities(
    history: pd.DataFrame,
    samples: list[ReplayProbability],
    *,
    settings: LiveSettings,
    destination: Path,
    development_target_before: date,
) -> dict:
    """消费冻结概率并返回现有引擎报告；真实获取时间与假定历史可得时间分别保存。"""
    settings = LiveSettings.model_validate(settings.model_dump())
    rows = [ReplayProbability.model_validate(row.model_dump()) for row in samples]
    if not rows:
        raise ValueError("需要非空的保存概率")
    start = min(row.base_nav_date for row in rows)
    end = max(row.target_nav_date for row in rows)
    ArchiveCaseWindow(
        base_date=start, target_date=end, development_target_before=development_target_before
    )
    at = time.fromisoformat(settings.forecast_time)
    if at.tzinfo is not None or at < time(15):
        raise ValueError("回放采用北京时间收盘后的无时区本地时刻")
    funds = {fund.code: fund for fund in settings.fund_codes}
    candidates = sorted(rows[0].probabilities)
    by_base = {}
    for row in rows:
        if row.fund_code not in funds or sorted(row.probabilities) != candidates:
            raise ValueError("回放基金或候选概率列不一致")
        day = by_base.setdefault(row.base_nav_date, {})
        if row.fund_code in day:
            raise ValueError("基金基准日概率重复")
        if row.target_nav_date != _offset(row.base_nav_date, 1, funds[row.fund_code].rules):
            raise ValueError("目标须为配置中的下一开放日")
        day[row.fund_code] = row
    days = sorted({start, *(row.target_nav_date for row in rows)})
    if sorted(by_base) != days[:-1]:
        raise ValueError("概率须覆盖每个共同基准日")
    for day in days:
        if any(not _session(day, fund.rules) for fund in funds.values()):
            raise ValueError("回放日期须为全部基金开放日")
        if day != end and set(by_base[day]) != set(funds):
            raise ValueError("每个基准日须包含全部基金")
        if day != end and len({row.target_nav_date for row in by_base[day].values()}) != 1:
            raise ValueError("基金目标开放日不一致")

    # 先裁日期后转换净值；保留区间外的价格文字不参与任何计算。
    nav_dates = _date_column(history.nav_date, "nav_date")
    selected = history.loc[nav_dates.between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    frame = validate_history(selected, datetime.now(timezone.utc))
    expected = {(code, day) for code in funds for day in days}
    if set(frame[["fund_code", "nav_date"]].itertuples(index=False, name=None)) != expected:
        raise ValueError("回放区间净值须覆盖完整共同日期且基金一致")
    original_observed = {
        "min": frame.observed_at.min().isoformat(),
        "max": frame.observed_at.max().isoformat(),
    }
    frame["observed_at"] = frame.nav_date.map(lambda day: datetime.combine(day, at, SHANGHAI))

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    clock = [datetime.combine(start, at, SHANGHAI)]
    live = LiveSession(
        settings.model_copy(update={"root": "simulation"}), destination, clock=lambda: clock[0]
    )
    accounts = [*candidates, "cash", "buy_hold"]
    policy = {**live._initial_policy(), "research_mode": "archive_assumption"}
    for account in accounts:
        live.paper.create_account(account, account, settings.initial_cash, policy)
    for day in days:
        clock[0] = datetime.combine(day, at, SHANGHAI)
        available = frame.loc[frame.nav_date.le(day)].copy()
        live.paper.advance(live._paper_history(available))
        if day == end:
            continue
        day_rows = by_base[day]
        target = next(iter(day_rows.values())).target_nav_date
        deadline = live._deadline()
        for candidate in candidates:
            predictions = [
                SimpleNamespace(
                    fund_code=code,
                    p_up=day_rows[code].probabilities[candidate],
                    prediction_id=f"archive:{candidate}:{code}:{day}",
                )
                for code in funds
            ]
            live._orders(candidate, predictions, available, target, deadline)
        live._orders("buy_hold", [], available, target, deadline)
    reports = [live.paper.report(account, live._paper_history(frame)) for account in accounts]
    return {
        "status": "completed",
        "evaluation_status": "development_reuse",
        "time_mode": "archive_assumption",
        "nav_accounting": "unit_nav_with_unaudited_corporate_actions",
        "source_observed_at": original_observed,
        "assumed_nav_available_time": f"{settings.forecast_time} Asia/Shanghai on NAV date",
        "base_start": str(start),
        "last_target": str(end),
        "probability_cases": len(rows),
        "target_dates": len(days) - 1,
        "candidates": candidates,
        "accounts": reports,
        "simulation_database": str(destination / "simulation" / "paper.sqlite3"),
        "formal_forecasts_created": False,
        "auto_adoption": False,
    }
