# 功能概述：将 Terra 日常研究交接绑定到已有前向会话的周期和账本。
# 主要职责：freeze、capture 和 status 依次取得周期锁及账本锁；当前周期通过
# LiveSession 行情快照、基线预测及基金规则校验后调用 terra_handoff 的对应入口。
# 代码库关系：会话由 CLI 的既有账户工厂提供；复用 LiveSession、Ledger 和
# terra_handoff；CLI 只传入预算、已登记采集身份及原件路径。
# 输入输出与副作用：freeze/capture 写入交接账本，status 只读；均不取数、预测或下单。
# 新 v2 周期将 ready 清单原字节保存于内容寻址目录，供历史核验；旧计划原样保留。
# 历史周期保留账本摘要并标记 historical/unknown；目录和时钟真实性依赖运行环境。

import json
from hashlib import sha256

from . import terra_handoff
from .live import valuation_dates
from .paper import _instant


def _current(session):
    path = session.root / "cycle-latest.json"
    raw = path.read_bytes()
    cycle = json.loads(raw)
    if cycle.get("baseline_status") != "ready":
        raise ValueError("cycle baseline not ready")
    base, target = valuation_dates(session.settings, session.clock())
    if cycle.get("base_nav_date") != str(base) or cycle.get("target_nav_date") != str(target):
        raise ValueError("cycle date differs from current session")
    expected_rules = {
        code: fund.rules.model_dump(mode="json") for code, fund in session.funds.items()
    }
    if cycle.get("fund_rules") != expected_rules:
        raise ValueError("cycle fund rules differ from configuration")
    snapshot, _ = session._cycle_history_with_legacy_location(cycle)
    digest = sha256(snapshot.read_bytes()).hexdigest()
    if digest != cycle.get("snapshot_sha256"):
        raise ValueError("cycle snapshot changed")
    predictions = session._baseline_predictions(cycle, digest)
    session.ledger.validate_forecast_dependencies(predictions)
    if path.read_bytes() != raw or sha256(snapshot.read_bytes()).hexdigest() != digest:
        raise ValueError("cycle changed during verification")
    return path, raw, cycle


def _matches(plan, path, raw):
    source = plan.get("cycle_source")
    return bool(
        source
        and source["path"] == str(path.resolve())
        and source["sha256"] == sha256(raw).hexdigest()
    )


def freeze(session, budget):
    """固定现有准时周期及预算，返回已保存计划。"""
    with session.lock, session.ledger.lock:
        path, raw, cycle = _current(session)
        if _instant(session.clock()) > _instant(cycle["deadline"]):
            raise ValueError("cycle deadline passed")
        preserve_cycle = cycle.get("registry", {}).get("schema") == "forward_cycle_registry_v2"
        if preserve_cycle and session._cycle_registry_gate(cycle)["status"] != "complete":
            raise ValueError("v2 cycle registration incomplete")
        result = terra_handoff.freeze_plan(
            session.ledger,
            cycle=cycle,
            fund_codes=list(session.funds),
            budget=budget,
            cycle_path=path,
            preserve_cycle=preserve_cycle,
        )
        if path.read_bytes() != raw:
            raise ValueError("cycle changed during plan")
        _current(session)
        return result


def capture(session, plan_id, kind, search_run_id, path):
    """关联现有周期的一次已登记调用，保留迟到状态。"""
    with session.lock, session.ledger.lock:
        cycle_path, raw, _ = _current(session)
        plan = terra_handoff._read_plan(session.ledger, plan_id)
        if not _matches(plan, cycle_path, raw):
            raise ValueError("historical or unknown plan")
        result = terra_handoff.record_capture(
            session.ledger, plan_id=plan_id, kind=kind, search_run_id=search_run_id, path=path
        )
        if cycle_path.read_bytes() != raw:
            raise ValueError("cycle changed during capture")
        _current(session)
        return result


def status(session, plan_id):
    """读取交接摘要并区分当前周期与历史或不可核验周期。"""
    with session.lock, session.ledger.lock:
        result = terra_handoff.summarize(session.ledger, plan_id)
        try:
            path, raw, _ = _current(session)
            current = _matches(result["plan"], path, raw)
        except (OSError, ValueError, KeyError, TypeError):
            current = False
        result["cycle_relation"] = "current" if current else "historical_or_unknown"
        if not current:
            for fund in result["funds"].values():
                fund["prediction_plan_binding"] = "unknown"
                fund["prediction_evidence_membership"] = "unknown"
        return result
