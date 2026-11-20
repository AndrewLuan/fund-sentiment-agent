# 功能概述：为广域采集汇合报告补充子会话报告状态。
# 主要职责：summarize_with_report_status 复用既有汇合，并按结果事件和写后观察标注每条采集。
# 代码库关系：供 forward-collection-summary 使用；冻结的缺证决策继续使用原始汇合接口。
# 输入输出与副作用：在账本锁内读取已有计划、事件和观察，返回附加字段的报告。

from . import collection_dispatch as dispatch
from .paper import _instant


def summarize_with_report_status(ledger, dispatch_id):
    """区分截止前、截止后、观察缺失和未报告的采集引用。"""
    with ledger.lock:
        summary = dispatch.summarize_dispatch(ledger, dispatch_id)
        now = _instant(ledger.clock())
        plan = dispatch._read_plan(ledger, dispatch_id)
        _, events = dispatch._results(ledger, plan, now)
        _, observations = dispatch._existing_observations(
            ledger, dispatch._RESULTS, dispatch._RESULT_OBSERVATIONS, now
        )
        cutoff = _instant(plan["information_cutoff"])
        for worker in summary["workers"]:
            reports = [
                event for event in events.values() if event["worker_id"] == worker["worker_id"]
            ]
            for capture in worker["captures"]:
                matching = [
                    event for event in reports if capture["search_run_id"] in event["capture_ids"]
                ]
                times = [
                    _instant(observations[event["event_id"]]["observed_at"])
                    for event in matching
                    if event["event_id"] in observations
                ]
                capture["worker_report_status"] = (
                    "reported_before_cutoff"
                    if any(stamp <= cutoff for stamp in times)
                    else "reported_after_cutoff"
                    if times
                    else "report_observation_missing"
                    if matching
                    else "unreported"
                )
        return summary
