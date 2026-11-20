# 功能概述：从受控归档源码计算已命名函数的原始源码摘要。
# 代码库关系：供逐建议影子订单的历史实现证明复用内容寻址存储。
# 输入输出与副作用：仅静态解析字节，不导入或执行历史代码。

import ast
import hashlib
from pathlib import Path

from . import trusted_model_bytes as trusted


def archived_function_hash(directory, files, module, qualified):
    """验证源码文件摘要后，重算函数原始源码片段摘要。"""
    raw = trusted.read_bytes(Path(directory), files[module])
    source = raw.decode("utf-8")
    node = ast.parse(source)
    for name in qualified.split("."):
        candidates = [item for item in node.body if getattr(item, "name", None) == name]
        if len(candidates) != 1:
            raise ValueError("archived implementation function unavailable")
        node = candidates[0]
    segment = ast.get_source_segment(source, node)
    if not segment:
        raise ValueError("archived implementation function source unavailable")
    return hashlib.sha256(segment.encode()).hexdigest()


_BINDING = {
    "shadow.identity": ("shadow", "scenario_identity"),
    "shadow.control_identity": ("shadow", "holding_control_identity"),
    "shadow.control_create": ("shadow", "ShadowStore._create_hold_control_tx"),
    "shadow.holding_state": ("shadow", "ShadowStore._initial_holding_state"),
    "shadow.order": ("shadow_advice", "find_verified_order"),
    "cycle.read": ("forward_cycle_registry", "read_cycle"),
    "historical_missing.read": ("sentiment_missing_history", "read_historical_missing_decision"),
    "missing.advice": ("sentiment_missing_apply", "_advice"),
    "sentiment_freeze.records": ("sentiment_advice_freeze", "_records"),
    "sentiment_freeze.verify": ("sentiment_advice_freeze", "_verified"),
    "paper.load": ("paper", "PaperStore._load"),
    "paper.close": ("paper", "_close"),
    "paper.offset": ("paper", "_offset"),
    "ledger.snapshot": ("ledger", "_forecast_snapshot_history"),
    "action.nav_intent": ("paired_action_rules", "nav_intent"),
}
_PROTOCOL = {
    "proof.save": ("local_event_proofs", "_save"),
    "proof.records": ("local_event_proofs", "_records"),
    "proof.sync": ("local_event_proofs", "_sync"),
    "cycle.guard": ("forward_cycle_registry", "_paper_guard"),
    "cycle.path": ("forward_cycle_registry", "_paper_path"),
    "account.identity": ("main_strategy_policy", "_account"),
    "account.sources": ("main_strategy_policy", "_sources"),
    "account.connection": ("main_strategy_policy", "_connection_identity"),
    "account.policy": ("paper", "policy_sha256"),
    "ledger.digest": ("paired_portfolio_protocol", "_digest"),
}
_BINDING_FROZEN = tuple(_BINDING.items())
_PROTOCOL_FROZEN = tuple(_PROTOCOL.items())


def verify_function_records(directory, files, recorded, current):
    """比较实现完整字段，并用归档原件核对每个已记录函数摘要。"""
    if tuple(_BINDING.items()) != _BINDING_FROZEN or tuple(_PROTOCOL.items()) != _PROTOCOL_FROZEN:
        raise ValueError("shadow implementation function mapping changed")
    cache = {}

    def function(module, qualified):
        if module not in cache:
            raw = trusted.read_bytes(Path(directory), files[module])
            text = raw.decode("utf-8")
            cache[module] = (text, ast.parse(text))
        text, node = cache[module]
        for name in qualified.split("."):
            matches = [item for item in node.body if getattr(item, "name", None) == name]
            if len(matches) != 1:
                raise ValueError("archived implementation function unavailable")
            node = matches[0]
        segment = ast.get_source_segment(text, node)
        if not segment:
            raise ValueError("archived implementation function source unavailable")
        return hashlib.sha256(segment.encode()).hexdigest()

    def walk(saved, expected, field=None):
        if isinstance(expected, dict):
            if not isinstance(saved, dict) or set(saved) != set(expected):
                raise ValueError("shadow implementation identity fields changed")
            for name in expected:
                if field == "loaded_dependencies" and not name.endswith(
                    (".sha256", ".source_sha256")
                ):
                    module, qualified = name.split(".", 1)
                    if saved[name] != function(module, qualified):
                        raise ValueError("shadow implementation function hash changed")
                elif field == "loaded_functions":
                    module, qualified = _BINDING[name]
                    if saved[name] != function(module, qualified):
                        raise ValueError("shadow implementation function hash changed")
                elif field == "functions":
                    module, qualified = _PROTOCOL[name]
                    if saved[name] != function(module, qualified):
                        raise ValueError("shadow implementation function hash changed")
                elif field == "paper_functions":
                    if saved[name] != function("paper", f"PaperStore.{name}"):
                        raise ValueError("shadow implementation function hash changed")
                elif name == "precheck_function":
                    if saved[name] != function("shadow_advice_horizon_exit_check", "inspect_exit"):
                        raise ValueError("shadow implementation function hash changed")
                else:
                    walk(saved[name], expected[name], field=name)
        elif not isinstance(saved, str) or len(saved) != 64:
            raise ValueError("shadow implementation digest invalid")

    walk(recorded, current)
    return {"status": "matched", "scope": "recorded_function_hashes"}
