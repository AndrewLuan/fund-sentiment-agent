# 功能概述：按事前冻结的基金窗口检查实际建议覆盖并配对到账影子结果。
# 主要职责：coverage 读取本机账户建议、逐建议绑定与信号；evaluate 从实际到账案例计算同例指标。
# 代码库关系：复用未来计划/信号、基金交易日历、期限归档、日期等权指标和来源 URL 归一化。
# 输入输出与副作用：读取模拟账户；到账案例需要时使用已有归档入口记录当前复核，绝不补造历史信号。
# 待开始、未见建议、受阻、过期、未到账和来源未知逐项保留，主账户胜率及策略晋升独立。

import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import experiment, trade_learning
from . import local_event_proofs as proofs
from . import paid_shadow_future as future
from . import paid_shadow_model as models
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_research as research
from .paper import FundRules, PaperStore, _instant, _offset, _session
from .shadow import holding_control_identity

_ZONE = ZoneInfo("Asia/Shanghai")


def _expected(spec, policy):
    """仅按冻结的起止时刻、预测时间及基金日历形成预期窗口。"""
    start, end = _instant(spec.start_at), _instant(spec.end_at)
    day, last = start.astimezone(_ZONE).date(), end.astimezone(_ZONE).date()
    if (last - day).days > 3660:
        raise ValueError("future window too large")
    rows = []
    while day <= last:
        opening = _instant(datetime.combine(day, spec.forecast_start_time, _ZONE))
        if start <= opening < end:
            for code in spec.fund_codes:
                rules = FundRules.model_validate(policy["funds"][code]["rules"])
                if _session(day, rules):
                    rows.append(
                        {
                            "fund_code": code,
                            "target_date": _offset(day, 1, rules).isoformat(),
                            "window_start": opening.isoformat(),
                            "window_end": (
                                opening + timedelta(minutes=spec.forecast_window_minutes)
                            ).isoformat(),
                        }
                    )
        day += timedelta(days=1)
    if len({(row["fund_code"], row["target_date"]) for row in rows}) != len(rows):
        raise ValueError("expected fund and target date ambiguous")
    return rows


def _account_advices(session):
    """在一个 SQLite 只读事务中读取两个账户的本机建议。"""
    from . import forward_cycle_registry as cycles
    from . import main_strategy_policy as identity

    path, info = cycles._paper_path(session.paper)
    with closing(session.paper._connect()) as db:
        db.execute("BEGIN")
        try:
            identity._connection_identity(db, path, info)
            rows = []
            for account in ("frequency", "sentiment"):
                state = session.paper._load(db, account)
                rows.extend(
                    {"account_id": account, **advice} for advice in state.get("advices", [])
                )
            identity._connection_identity(db, path, info)
            return rows
        finally:
            db.rollback()


def _settlement(session, item, binding_id):
    """只读检查退出订单状态；付款事实留待到账审计入口核验。"""
    path = session.root / "shadow.sqlite3"
    if path.is_symlink() or not path.is_file():
        return {"status": "unknown", "reason": "shadow_store_unavailable"}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        try:
            if db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone() != (
                "shadow-v1",
            ):
                raise ValueError("shadow_store_identity_unavailable")
            scenario = item["scenario_id"]
            exit_account = (
                scenario
                if item["action"] == "buy"
                else holding_control_identity(scenario, binding_id)
            )
            request_id = (
                f"horizon-exit:{binding_id}"
                if item["action"] == "buy"
                else f"control-exit:{binding_id}"
            )
            request = db.execute(
                "SELECT order_id FROM requests WHERE account=? AND request=?",
                (exit_account, request_id),
            ).fetchone()
            if not request:
                return {"status": "waiting_exit", "reason": "exit_not_submitted"}
            state = PaperStore._load(db, exit_account)
            exits = [row for row in state["orders"] if row["order_id"] == request[0]]
            if len(exits) != 1:
                return {"status": "unknown", "reason": "exit_order_unavailable"}
            original = None
            if item["action"] == "sell":
                original_state = PaperStore._load(db, scenario)
                originals = [
                    row for row in original_state["orders"] if row["order_id"] == item["order_id"]
                ]
                if len(originals) != 1:
                    return {"status": "unknown", "reason": "original_sale_unavailable"}
                original = originals[0]["status"]
            if exits[0]["status"] != "paid" or original is not None and original != "paid":
                return {
                    "status": "pending_payment",
                    "exit_order_status": exits[0]["status"],
                    "original_order_status": original,
                }
            return {"status": "paid_unverified", "exit_order_id": exits[0]["order_id"]}
        finally:
            db.rollback()


def coverage(session, plan_id):
    """按预期窗口匹配本机实际建议；每条建议、缺口和来源状态分别返回。"""
    try:
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            plan = future.read_plan(session, plan_id)
            if plan.get("status") != "locally_recorded":
                return {
                    "status": "unknown",
                    "reason": "future_plan_unavailable",
                    "plan": plan,
                    "rows": [],
                }
            identity = plan["event"]["identity"]
            spec = future.FuturePlan.model_validate(identity["plan"])
            expected = _expected(spec, identity["horizon_policy"])
            advices = _account_advices(session)
            bindings_events, _, _ = bindings._records(session, now)
            signal_events, _, _ = proofs._records(session.ledger, now, *future._SIGNAL)
            rows = []
            for window in expected:
                observed_advices = [
                    advice
                    for advice in advices
                    if advice.get("intent", {}).get("fund_code") == window["fund_code"]
                    and advice.get("intent", {}).get("execution_date") == window["target_date"]
                ]
                matching = [
                    advice
                    for advice in observed_advices
                    if advice.get("intent", {}).get("action") == spec.action
                ]
                if not matching:
                    status = (
                        "other_action_observed"
                        if observed_advices
                        else "not_started"
                        if now < _instant(window["window_start"])
                        else "waiting_advice"
                        if now < _instant(window["window_end"])
                        else "no_advice_record_observed"
                    )
                    rows.append(
                        {
                            **window,
                            "status": status,
                            "advice_id": None,
                            "other_action_count": len(observed_advices),
                        }
                    )
                    continue
                for advice in matching:
                    intent = advice["intent"]
                    row = {
                        **window,
                        "account_id": advice["account_id"],
                        "advice_id": intent["request_id"],
                        "account_advice_status": advice.get("status"),
                        "advice_recorded_at": advice.get("recorded_at"),
                    }
                    if (
                        _instant(advice["recorded_at"])
                        <= _instant(plan["sync_observation"]["observed_at"])
                        or _instant(advice["recorded_at"]) > now
                    ):
                        rows.append(
                            {**row, "status": "unknown", "reason": "advice_time_unavailable"}
                        )
                        continue
                    candidates = [
                        event
                        for event in bindings_events.values()
                        if event.get("identity", {}).get("binding", {}).get("protocol_id")
                        == spec.horizon_protocol_id
                        and event["identity"]["binding"].get("strategy_account")
                        == advice["account_id"]
                        and event["identity"]["binding"].get("request_id") == intent["request_id"]
                    ]
                    if len(candidates) > 1:
                        rows.append({**row, "status": "unknown", "reason": "binding_ambiguous"})
                        continue
                    if not candidates:
                        rows.append(
                            {
                                **row,
                                "status": "expired"
                                if now >= _instant(intent["deadline"])
                                else "waiting_binding",
                                "reason": "binding_not_observed",
                            }
                        )
                        continue
                    binding_id = candidates[0]["record_id"]
                    verified = bindings.read_binding(session, binding_id)
                    if verified.get("status") != "ready":
                        rows.append(
                            {
                                **row,
                                "binding_id": binding_id,
                                "status": "unknown",
                                "reason": "binding_unavailable",
                            }
                        )
                        continue
                    item = verified["event"]["identity"]["binding"]
                    signals = [
                        event
                        for event in signal_events.values()
                        if event["identity"].get("plan_id") == plan_id
                        and event["identity"].get("binding_id") == binding_id
                    ]
                    if len(signals) > 1:
                        rows.append(
                            {
                                **row,
                                "binding_id": binding_id,
                                "status": "unknown",
                                "reason": "signal_ambiguous",
                            }
                        )
                        continue
                    if not signals:
                        rows.append(
                            {
                                **row,
                                "binding_id": binding_id,
                                "status": "expired"
                                if now >= _instant(intent["deadline"])
                                else "waiting_signal",
                                "reason": "signal_not_observed",
                            }
                        )
                        continue
                    signal = future.read_signal(session, signals[0]["record_id"])
                    if signal.get("status") != "locally_recorded":
                        rows.append(
                            {
                                **row,
                                "binding_id": binding_id,
                                "status": "unknown",
                                "reason": "signal_unavailable",
                            }
                        )
                        continue
                    settlement = _settlement(session, item, binding_id)
                    rows.append(
                        {
                            **row,
                            "binding_id": binding_id,
                            "signal_id": signals[0]["record_id"],
                            "status": settlement["status"],
                            "settlement": settlement,
                        }
                    )
            return {
                "status": "observed",
                "observed_at": now.isoformat(),
                "plan_id": plan_id,
                "scope": "local_account_advice_records",
                "absence_authentication": "unknown",
                "blocked_count": sum(row.get("account_advice_status") == "blocked" for row in rows),
                "status_counts": dict(Counter(row["status"] for row in rows)),
                "rows": rows,
                "main_account_win_rate": "excluded",
                "formal_model_authorization": False,
            }
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return {
            "status": "unknown",
            "reason": "coverage_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
            "rows": [],
        }


def _overlap(training_samples, evidence):
    """以已知 URL 比较来源；保留缺失和重复材料。"""
    if not evidence:
        return "no_evidence"
    try:
        observed = {trade_learning._source_url(row.get("url")) for row in evidence}
        training = {url for row in training_samples for url in row["source_urls"]}
    except (KeyError, TypeError, ValueError):
        return "unknown"
    return "common_url" if observed & training else "no_common_url"


def _metrics(rows):
    if not rows:
        return None
    labels = pd.Series([row["label"] for row in rows])
    dates = pd.Series([row["target_date"] for row in rows])
    return {
        name: experiment._metrics(labels, np.asarray([row[name] for row in rows]), dates)
        for name in ("model_probability", "baseline_probability")
    }


def evaluate(session, plan_id, *, review_budget_seconds=3600):
    """结合当前复核的已到账案例输出配对分数与完整机会覆盖。"""
    if type(review_budget_seconds) is not int or not 1 <= review_budget_seconds <= 86400:
        raise ValueError("invalid review budget")
    with session.lock, session.ledger.lock:
        view = coverage(session, plan_id)
        if view.get("status") != "observed":
            return {"status": "unknown", "reason": "coverage_unavailable", "coverage": view}
        try:
            plan = future.read_plan(session, plan_id)
            spec = future.FuturePlan.model_validate(plan["event"]["identity"]["plan"])
            model = models.read_model(session, spec.model_id)
            if model.get("status") != "locally_recorded":
                raise ValueError("model_unavailable")
            _, _, evaluation = models._dependencies(
                session, model["event"]["identity"]["selection_id"]
            )
            training = evaluation["event"]["identity"]["evaluation"]["samples"]
            pending = [row for row in view["rows"] if row["status"] == "paid_unverified"]
            deadline = _instant(session.clock()) + timedelta(seconds=review_budget_seconds)
            cases = research.collect_research_cases(
                session, [row["binding_id"] for row in pending], training_cutoff=deadline
            )
            if cases.get("status") != "observed":
                return {
                    "status": "waiting" if cases.get("status") == "waiting" else "unknown",
                    "reason": "paid_case_review_unavailable",
                    "coverage": view,
                    "review": cases,
                }
            by_binding = {
                row.get("binding_id") or row.get("case", {}).get("binding_id"): row
                for row in cases["cases"]
            }
            pairs, outcomes = [], []
            for row in pending:
                reviewed = by_binding.get(row["binding_id"], {})
                if reviewed.get("status") != "observed":
                    outcomes.append(
                        {
                            "binding_id": row["binding_id"],
                            "status": "unknown",
                            "reason": reviewed.get("reason", "paid_case_unavailable"),
                        }
                    )
                    continue
                case = reviewed["case"]
                signal = future.read_signal(session, row["signal_id"])
                if (
                    signal.get("status") != "locally_recorded"
                    or case["target"] != spec.target
                    or case["action"] != spec.action
                    or case["prediction_id"]
                    != signal["event"]["identity"]["signal"]["prediction_id"]
                ):
                    outcomes.append(
                        {
                            "binding_id": row["binding_id"],
                            "status": "unknown",
                            "reason": "paid_case_or_signal_mismatch",
                        }
                    )
                    continue
                if case["label"] is None:
                    outcomes.append(
                        {
                            "binding_id": row["binding_id"],
                            "status": "zero_outcome",
                            "net_value_exact": case["net_value_exact"],
                        }
                    )
                    continue
                payload = signal["event"]["identity"]["signal"]
                pairs.append(
                    {
                        "binding_id": row["binding_id"],
                        "fund_code": row["fund_code"],
                        "target_date": row["target_date"],
                        "action": spec.action,
                        "target": spec.target,
                        "account_advice_status": row["account_advice_status"],
                        "label": case["label"],
                        "net_value_exact": case["net_value_exact"],
                        "label_observed_at": case["label_observed_at"],
                        "model_probability": payload["model_probability"],
                        "baseline_probability": payload["baseline_probability"],
                        "source_overlap": _overlap(training, payload["features"]["evidence"]),
                    }
                )
            observed = _instant(session.clock())
            if observed >= deadline:
                return {
                    "status": "unknown",
                    "reason": "paid_case_review_budget_elapsed",
                    "coverage": view,
                }
            return {
                "status": "observed" if pairs else "waiting",
                "reason": None if pairs else "no_paid_nonzero_pairs",
                "observed_at": observed.isoformat(),
                "target": spec.target,
                "coverage": view,
                "outcomes": outcomes,
                "paired_cases": pairs,
                "paired_metrics": _metrics(pairs),
                "no_common_url_metrics": _metrics(
                    [row for row in pairs if row["source_overlap"] == "no_common_url"]
                ),
                "source_overlap_counts": dict(Counter(row["source_overlap"] for row in pairs)),
                "formal_model_authorization": False,
                "main_strategy_promotion": "not_established",
                "main_account_win_rate": "excluded",
                "independent_time_authentication": "unknown",
                "corporate_action_coverage": "unknown",
            }
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            ArithmeticError,
            sqlite3.Error,
        ) as exc:
            return {
                "status": "unknown",
                "reason": "evaluation_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
                "coverage": view,
            }
