# 功能概述：组合主账户暂定胜率观察、公告覆盖发现和待发送事件读取。
# 主要职责：refresh_workflow_alert 复用既有发现入口记录观察，返回覆盖详情与全部待处理事件。
# 代码库关系：使用 reviewed_workflow_discovery 和 provisional_alert_outbox；由日常调用方接线。
# 输入输出与副作用：在周期锁内读取模拟账本并写本机 outbox；复核失败返回错误，读取失败向上传递。
# 事件由调用方交接和确认；复核失败时已提交的历史事件仍可读取。

from .provisional_alert_outbox import pending_events
from .reviewed_workflow_discovery import inspect_discovered_workflow


def refresh_workflow_alert(session, capture_dirs=()):
    """记录当前观察；复核失败时保留错误和已提交的待处理事件。"""
    with session.lock:
        try:
            inspection = inspect_discovered_workflow(session, capture_dirs, record_provisional=True)
            inspection_error = None
        except Exception as exc:
            inspection = None
            inspection_error = {"type": type(exc).__name__, "message": str(exc)}
        events = pending_events(session.root / "provisional-alerts.sqlite3")
    return {
        "schema": "workflow_alert_refresh_v1",
        "inspection": inspection,
        "inspection_error": inspection_error,
        "pending_events": events,
        "delivery_status": "unknown",
    }
