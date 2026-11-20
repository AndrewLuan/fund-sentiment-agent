# 功能概述：从已登记周期和原始资料复核缺证决策的历史频率基线。
# 代码库关系：复用周期登记、派发交接归档、Ledger 方法与预测依赖验证。
# 输入输出与副作用：只读返回冻结周期、原清单和基线；缺少原件或冲突时抛错。
# 历史基金和回看长度取登记时冻结内容，当前运行配置不参与解释。

import hashlib
import json
from pathlib import Path

from . import collection_dispatch as dispatch
from . import forward_cycle_registry as cycles
from . import terra_handoff as handoff_module
from .ledger import _forecast_snapshot_history
from .models import Forecast, Method, method_content_id
from .paper import _instant


def read_frozen_baseline(session, cycle_id, fund_code, *, dispatch_id):
    """复核一个完整历史基线批次，保留冻结方法和预测的原始身份。"""
    now = _instant(session.clock())
    cycle = cycles.read_cycle(session.ledger, cycle_id)
    context = cycle["context"]
    plan = dispatch._read_plan(session.ledger, dispatch_id)
    handoff = handoff_module._read_plan(session.ledger, plan["handoff_plan_id"])
    source = Path(handoff["cycle_source"]["path"])
    source_raw = source.read_bytes()
    current = json.loads(source_raw)
    is_current = current.get("registry", {}).get("cycle_id") == cycle_id
    archived = handoff.get("schema") == handoff_module._HISTORY_SCHEMA
    if archived:
        manifest = handoff_module._stored_cycle(handoff)
        if is_current:
            if not handoff_module._sources_match(handoff):
                raise ValueError("current handoff source unavailable")
        elif not handoff_module.historical_sources_match(
            session.ledger, handoff, expected_cycle_id=cycle_id
        ):
            raise ValueError("historical cycle archive unavailable")
        proof = handoff_module._registered_cycle(session.ledger, manifest, cycle_id)
        if cycles.cycle_order_authentication(proof, handoff["recorded_at"]) != "recorded_before":
            raise ValueError("handoff cycle timing unavailable")
    elif is_current and handoff_module._sources_match(handoff):
        manifest = current
    else:
        raise ValueError("historical cycle archive unavailable")
    if (
        manifest["registry"]["cycle_id"] != cycle_id
        or manifest["registry"]["context"] != context
        or manifest["snapshot"] != context["snapshot_path"]
        or manifest["snapshot_sha256"] != context["snapshot_sha256"]
        or manifest["frequency_method_id"] != context["method_id"]
        or manifest["base_nav_date"] != context["base_nav_date"]
        or manifest["target_nav_date"] != context["target_nav_date"]
        or _instant(manifest["deadline"]) != _instant(context["deadline"])
        or _instant(manifest["information_cutoff"]) != _instant(context["information_cutoff"])
    ):
        raise ValueError("historical cycle manifest differs from registered context")
    raw = Path(context["snapshot_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != context["snapshot_sha256"]:
        raise ValueError("historical cycle snapshot changed")
    archive_path = session.ledger.root / "snapshots" / f"{context['snapshot_sha256']}.csv"
    if archive_path.read_bytes() != raw:
        raise ValueError("historical prediction snapshot differs")
    method_rows = session.ledger._read("methods")
    prediction_rows = session.ledger._read("predictions")
    methods = [
        Method.model_validate(item)
        for item in method_rows
        if item.get("method_id") == context["method_id"]
    ]
    if len(methods) != 1:
        raise ValueError("historical frequency method unavailable")
    method = methods[0]
    definition = method.model_dump(include={"name", "hypothesis", "files", "parent_method_id"})
    if (
        method.name != "pooled_recent_up_frequency"
        or method_content_id(**definition) != method.method_id
    ):
        raise ValueError("historical frequency method identity changed")
    protocol_raw = method.files["protocol.json"]
    method_protocol = json.loads(protocol_raw)
    funds = sorted(context["funds"])
    if (
        set(method_protocol) != {"fund_codes", "lookback_dates"}
        or method_protocol["fund_codes"] != funds
        or type(method_protocol["lookback_dates"]) is not int
        or method_protocol["lookback_dates"] < 1
        or protocol_raw != json.dumps(method_protocol, sort_keys=True)
    ):
        raise ValueError("historical frequency protocol unavailable")
    forecasts = [
        Forecast.model_validate(item)
        for item in prediction_rows
        if item.get("mode") == "forward"
        and item.get("method_id") == method.method_id
        and item.get("target_nav_date") == context["target_nav_date"]
    ]
    if (
        len(forecasts) != len(funds)
        or {item.fund_code for item in forecasts} != set(funds)
        or any(
            item.base_nav_date.isoformat() != context["base_nav_date"]
            or item.data_snapshot_sha256 != context["snapshot_sha256"]
            or _instant(item.deadline) != _instant(context["deadline"])
            or _instant(item.information_cutoff) != _instant(context["information_cutoff"])
            or _instant(item.issued_at) < _instant(context["information_cutoff"])
            or _instant(item.issued_at) > _instant(context["deadline"])
            or _instant(item.issued_at) > now
            or item.late
            for item in forecasts
        )
    ):
        raise ValueError("historical frequency prediction batch invalid")
    session.ledger.validate_forecast_dependencies(forecasts)
    for prediction in forecasts:
        _forecast_snapshot_history(session.ledger, prediction, now)
    selected = [item for item in forecasts if item.fund_code == fund_code]
    if len(selected) != 1:
        raise ValueError("historical frequency prediction unavailable")
    if (
        _instant(session.clock()) < now
        or Path(context["snapshot_path"]).read_bytes() != raw
        or archive_path.read_bytes() != raw
        or source.read_bytes() != source_raw
        or archived
        and handoff_module._stored_cycle(handoff) != manifest
        or cycles.read_cycle(session.ledger, cycle_id) != cycle
        or dispatch._read_plan(session.ledger, dispatch_id) != plan
        or handoff_module._read_plan(session.ledger, plan["handoff_plan_id"]) != handoff
        or session.ledger._read("methods") != method_rows
        or session.ledger._read("predictions") != prediction_rows
    ):
        raise ValueError("historical baseline dependencies changed")
    return cycle, manifest, selected[0]
