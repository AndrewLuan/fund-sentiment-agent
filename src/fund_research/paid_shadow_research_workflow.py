# 功能概述：按日推进已授权的到账影子研究与未来评价准备。
# 主要职责：run_research_workflow 按顺序准备研究、登记未来信号并评分，逐阶段保存状态。
# 代码库关系：组合已有计划、研究、未来信号、采用政策、独立配对账户和评分入口。
# 输入输出与副作用：逐阶段调用本机研究入口并返回状态；单阶段异常不遮盖其他结果。

from . import (
    paid_shadow_adoption_daily,
    paid_shadow_adoption_prepare,
    paid_shadow_adoption_runner,
    paid_shadow_future_daily,
    paid_shadow_future_defaults,
    paid_shadow_plan_defaults,
    paid_shadow_research_daily,
    shadow_advice_horizon_discovery,
    shadow_advice_horizon_run,
    shadow_counterfactual_rearchive,
    shadow_v3_orchestration,
    workflow_alert_refresh,
)


def run_research_workflow(session, *, project_root):
    """顺序推进研究与未来评价，分别保留等待、异常和完成状态。"""
    stages = []

    def run(name, callback):
        try:
            result = callback()
            if not isinstance(result, dict) or not isinstance(result.get("status"), str):
                raise ValueError("stage result unavailable")
        except Exception as exc:
            result = {
                "status": "unknown",
                "reason": "stage_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        stages.append({"stage": name, "result": result})
        return result

    def prepare():
        defaults, selection_policy = paid_shadow_plan_defaults.load_defaults(project_root)
        return paid_shadow_plan_defaults.prepare_default_plans(
            session, defaults=defaults, selection_policy=selection_policy
        )

    def prepare_adoption():
        return paid_shadow_adoption_daily.prepare_policies(
            session, defaults=paid_shadow_adoption_daily.load_defaults(project_root)
        )

    def refresh_alert():
        result = workflow_alert_refresh.refresh_workflow_alert(session)
        return {"status": "unknown" if result["inspection_error"] else "observed", **result}

    def summarize_items(result):
        if result.get("status") != "observed":
            return result
        items = result.get("items", [])
        daily = [item["daily_supervision"] for item in items if "daily_supervision" in item]
        freshness = [item["daily_freshness"] for item in items if "daily_freshness" in item]
        coverage = [item["daily_coverage"] for item in items if "daily_coverage" in item]
        if (
            any(item.get("status") == "unknown" for item in items)
            or any(
                not isinstance(view, dict) or view.get("status") not in {"observed", "waiting"}
                for view in daily
            )
            or any(
                not isinstance(view, dict)
                or view.get("status") not in {"current", "ended", "waiting"}
                for view in freshness
            )
            or any(
                not isinstance(view, dict) or view.get("status") not in {"observed", "waiting"}
                for view in coverage
            )
        ):
            return {**result, "status": "partial"}
        if any(item.get("status") in {"waiting", "submitted"} for item in items) or any(
            view.get("status") == "waiting" for view in daily
        ):
            return {**result, "status": "waiting"}
        if any(view.get("status") == "waiting" for view in freshness):
            return {**result, "status": "waiting"}
        if any(view.get("status") == "waiting" for view in coverage):
            return {**result, "status": "waiting"}
        return result

    # 先处理已有绑定中的紧急信号，再绑定截止前的建议。
    run(
        "future_signal_urgent",
        lambda: paid_shadow_future_daily.advance_signals(session, urgent_only=True),
    )
    run(
        "shadow_binding_urgent",
        lambda: summarize_items(
            shadow_advice_horizon_discovery.discover_registered_advice(session, timely_only=True)
        ),
    )
    run(
        "future_signal_after_urgent_binding",
        lambda: paid_shadow_future_daily.advance_signals(session),
    )
    run("v3_shadow_recover", lambda: shadow_v3_orchestration.scan_actions(session))
    run(
        "shadow_binding",
        lambda: summarize_items(
            shadow_advice_horizon_discovery.discover_registered_advice(session, timely_only=True)
        ),
    )
    # 新绑定先形成信号，再推进可能耗时的历史监督。
    run("future_signal_after_binding", lambda: paid_shadow_future_daily.advance_signals(session))
    run("adoption_accounts", lambda: paid_shadow_adoption_runner.advance_registered(session))
    run(
        "shadow_horizon",
        lambda: summarize_items(shadow_advice_horizon_run.advance_registered_advice(session)),
    )
    run("adoption_refresh", lambda: paid_shadow_adoption_runner.refresh_latest(session))
    run("workflow_alert", refresh_alert)
    run("future_plan", lambda: paid_shadow_future_defaults.prepare_future_plans(session))
    run("adoption_plan", prepare_adoption)
    run("research_plan", prepare)
    run("research_advance", lambda: paid_shadow_research_daily.advance_research(session))
    # 刚登记的新模型可在仍有时间时获得未来窗口；已有窗口保持原身份。
    run(
        "future_plan_after_research",
        lambda: paid_shadow_future_defaults.prepare_future_plans(session),
    )
    run("adoption_plan_after_research", prepare_adoption)
    run("future_score", lambda: paid_shadow_future_daily.score_registered(session))
    assessed = run(
        "adoption_assessment", lambda: paid_shadow_adoption_daily.assess_policies(session)
    )
    run(
        "adoption_prepare_accounts", lambda: paid_shadow_adoption_prepare.prepare(session, assessed)
    )
    run("historical_rearchive", lambda: shadow_counterfactual_rearchive.rearchive_stale(session))
    superseded = {"future_signal_urgent", "future_signal_after_urgent_binding"}
    final_binding = next(item["result"] for item in stages if item["stage"] == "shadow_binding")
    statuses = [
        item["result"]["status"]
        for item in stages
        if item["stage"] not in superseded
        and not (
            item["stage"] == "shadow_binding_urgent"
            and item["result"]["status"] == "waiting"
            and final_binding["status"] == "observed"
        )
    ]
    return {
        "status": "partial"
        if any(
            status not in {"observed", "ready", "locally_recorded", "waiting"}
            for status in statuses
        )
        else "waiting"
        if "waiting" in statuses
        else "observed",
        "stages": stages,
        "main_account_win_rate": "excluded",
        "formal_model_authorization": False,
    }
