# 功能概述：按版本化证据契约复核已冻结缺证回退的历史关联。
# 主要职责：核对政策、时序、采集原件、基线和账户身份；v4 复核已归档源码及本机绑定。
# 代码库关系：复用原 Ledger 验证、周期归档和账户快照；新申请继续使用当前执行校验。
# 输入输出与副作用：仅读本地记录；不执行旧源码、不写证明、不创建模拟订单。
# 保留已发布的 v4 校验器摘要供历史追溯；现行实现继续验证原 v4 源码归档契约。
# 本机账本、独立时钟、来源真实性和最后一层持久性仍保留未知状态。

import ast
import hashlib
import importlib
import json
import types
from contextlib import closing
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from . import forward_cycle_registry as cycles
from . import local_event_proofs as proofs
from . import sentiment_input_registry as inputs
from . import sentiment_missing_decision as decisions
from . import sentiment_missing_frozen_baseline as frozen_baseline
from . import sentiment_missing_policy as policies
from .models import Forecast, Method, method_content_id
from .paper import _instant, policy_sha256

_CONTRACT = "sentiment_missing_proof_v2"
_CONTRACT_V3 = "sentiment_missing_proof_v3"
_CONTRACT_V4 = "sentiment_missing_proof_v4"
_V4_PREVIOUS_SOURCE_CONTRACT_SHA256 = (
    "e4a2dead53c2db0ddd8d1da6a7a38cfb339238f09c48aa1f7e1afc6b053cb825"
)
_V4_SOURCE_CONTRACT_SHA256 = "2f5a3df91daeb0bae2398eebeb36ecfed6c2db344f2ae6c8476ce8a921f6d412"
_POLICY_MODEL = policies.MissingPolicyRequest
_POLICY_VALIDATOR = _POLICY_MODEL.__pydantic_validator__
_POLICY_MODEL_VALIDATE = _POLICY_MODEL.model_validate.__func__
_METHOD_VALIDATOR = Method.__pydantic_validator__
_POLICY_SCHEMA_SHA256 = "75e422fdbac3738b82a70fbf122f2876c01556df24b61d44ae1b8aa2f4b35f9a"
_POLICY_CLASS_AST_SHA256 = "0328cea32bd649227757325f0b529ff935dfcb08f10b0a557d177c72dedb3751"
_HISTORY_CONFIGURATION_SHA256 = "2555587c2a4e47a465485af2f0fb4c8903665d04f0a23f6a83c81a76ca2b5cad"
_V1_POLICY_SOURCES = {
    "local_event_proofs.py": "12a94c00976e2f84eb139013b4368b4283570a1e3a428f5ab910664a80cfbdf6",
    "paired_portfolio_protocol.py": "0ba80f125484acc6daa833193859680fec95a19f40de532eee6c633c8d5ef063",
    "forward.py": "587180ae73d1377bb1321a948082f75c48b334ebe0ed2ddcf81348b05aaa1384",
    "forward_cycle_registry.py": "4922e7f3a371fcfcdd2277ee5f8249daea5c108d834b8ed74da960a71c8310f7",
    "models.py": "5ac92f36be75728128a051d75423b4102339f79c4fb0f64b3c74bb890c83c241",
    "paper.py": "8e4ca1bb1955890e9cf9f38f0385b78a7f186981635afb87b0d8edb5bae88682",
    "sentiment_missing_policy.py": "4e768c1aa687c79b7cd3982b21a2ecf7ef3de53149fd2fe3ee5d2aac4501ea09",
}
_V1_DECISION_SOURCES = {
    "collection_dispatch.py": "ca8cbec6fa2b4e20864dc12dd84cfea4060d5336898cdc439f73b6976fd2465b",
    "collection_input_audit.py": "ea09e1254b86168523db436984e2e744fc03f455f459a764754976a1cc5bfccd",
    "terra_handoff.py": "8b72e91c59fe09c300cb759674ef66b975b9f5c1fba98db011f1f764f55f28d4",
    "sentiment_input_registry.py": "f8f9ab958edd3ba64b5211d14e611e9ecec26d884e1c10346b433f1e7414fb15",
    "paired_action_rules.py": "f408bae6018b32c48c0abaa1be75d9c0dfa02291acb5efa06d7f458985e8fccd",
    "live.py": "d6e18cd1e48e539f5e08ac1534660ef324f7ea2adcf8e0d0e40060e8022e23a4",
    "sentiment_missing_decision.py": "3c6f003b74671606098a50c7b0e5eb4f1e91a06908deada74c40892caa9a863e",
}
_V1_DECISION_SOURCES_23 = {
    **_V1_DECISION_SOURCES,
    "live.py": "38452431933256409dc8b2f825ab6fa2dfaea79d5f5062b385877caed1ed3ba9",
    "sentiment_missing_decision.py": "6a9b20162113bddd7d18cecb9c439669b4e273250eb3eb1a0f8dbf35da178286",
}
_V2_POLICY_SOURCES = {
    **_V1_POLICY_SOURCES,
    "sentiment_missing_policy.py": "4df608ab273adafbf4f9f85a84eefd02dc7570914f28baa5564b904d0023ad37",
}
_V2_DECISION_SOURCES = {
    **_V1_DECISION_SOURCES_23,
    "sentiment_missing_decision.py": "c7b758ad758efcbdd27c33b3906eeedda6e66ce527f288e6c727ccac233e320a",
}
_V3_DECISION_SOURCES = {
    **_V2_DECISION_SOURCES,
    "sentiment_missing_decision.py": "d7e3dff9e7ad272fbba459be97ff2bada2b6c029d107cb00b0fadd126fa7a363",
}
_CONTRACT_SOURCES = {
    "sentiment_missing_proof_v1_known_12f9fa3": (_V1_POLICY_SOURCES, _V1_DECISION_SOURCES),
    "sentiment_missing_proof_v1_known_23d82df": (_V1_POLICY_SOURCES, _V1_DECISION_SOURCES_23),
    _CONTRACT: (_V2_POLICY_SOURCES, _V2_DECISION_SOURCES),
    _CONTRACT_V3: (_V2_POLICY_SOURCES, _V3_DECISION_SOURCES),
}
_ADDITIONAL_RUNTIME_SOURCES = {
    "ledger.py": "e6a83992546e67c50273b4f9829484b7fc775e0fc8f2bc2ab1101333f126ab9d",
    "trusted_model_bytes.py": "70875955d31ade5ab790d365f17b64a243912307eacc25c44c57757911f4994e",
    "sentiment_timing_score.py": "d8459bad45dd6d192226c54e6f5629f3f4164e3e0718296e415fe8a8cc9d291a",
    "workflow_trade_audit.py": "86705e1f0998b72ba5e94eb3df67323fb6cfadc3f8b6f477e8aa0d8869d0b133",
}
_SEMANTICS = {
    "sentiment_missing_frozen_baseline.py": {
        "read_frozen_baseline": "c4b065425dd7da2d707b55bfedbe21ec42c5c0da9c92bd768f6414c2b1b9c7fb",
    },
    "sentiment_missing_history.py": {
        "_semantic_digest": "5576e82c1a7a1bbb5e2a6ff85358120884f1db9337dd97951b3b8743d3f88bd5",
        "_compatible_runtime": "ecde3d1fd67041d6405f446282fbffa734b41fd3f3baef4e5f2d16fd83317d2a",
        "_contract": "3474b64e1bf4c05042421f4eeddd3b112e84242a911f560ec264ef1309927374",
        "_v4_source_contract": "5a955c3dd982d18d5c10be89c77fce196cca40f0ec2e1d9cb2d2dae835857724",
        "_verify_v1_collection": "1e2b584fc433c6b88aa260e139c2400bda3e865b0ddd8b0810ce57619ed9c939",
        "_verified": "92ebf9443e741d40e16d4af7db359c98a7bb63422f57d87c10c3145e54079c73",
        "read_historical_missing_decision": "19f890fc56fd96ae904d199f38cbda4f27ad7d523f3058c4d7b6aef6e8c85929",
    },
    "sentiment_missing_decision.py": {
        "_cycle_baseline": "af0662a4f68f149af45b6c326dfe4d733ba8dd6d768b0d14cca10f6071a55ab6",
        "_reviewed_material": "3a93ab45ed18169802ef74e3409451b8de90f27e182ba74eef0e4d64016f6e00",
        "_collection_snapshot": "0798513b6386e7b3de7259d0193ee039a6065d017bcb3cba9b8b411b39e3862c",
        "_verify_collection": "ab952d7e34fe7030a789baad2085351fd6591e995e4739ce93034e5ebe9a0ee8",
    },
    "sentiment_missing_policy.py": {
        "_all": "08941f672a4d0bde4e0e5b16b0dc89fd89d30bff08190334ce86681bf85f54fc",
        "MissingPolicyRequest.valid_window": "298b32c9f166bc6dcd2d1557c36142eded25c3d75ec8d228ed40f71ea91c23dc",
    },
    "live.py": {
        "LiveSession._cycle_history": "9b7d2633debc41f6c866ed215e22fd6e137b677167d546fd4d12d90db3415a33",
        "LiveSession._baseline_predictions": "9ce38da6c7feaa83e2bbcb75f45824005641001e8f2121e8b2e62bedfa77dec9",
    },
}
_V3_SEMANTICS = {
    "_capture_declarations": "b65220a703b489d48902b0782782edb75bd0161e354e4b4729f0742656af3491",
    "_verify_capture_declarations": "776773184e018440e45b2538a0a0a0834855249a657f40cdf696cee49ec81806",
}
_LOADED_CHECKS = {
    "ledger.py": (
        "Ledger._read",
        "Ledger.records",
        "Ledger.validate_forecast_dependencies",
        "validate_history",
        "_forecast_snapshot_history",
    ),
    "models.py": ("method_content_id",),
    "trusted_model_bytes.py": ("read_bytes",),
    "sentiment_timing_score.py": ("_check_account_cycle", "_account_view", "_paper_identity"),
    "workflow_trade_audit.py": ("_check_cycle", "audit_workflow"),
    "local_event_proofs.py": ("_records",),
    "paired_portfolio_protocol.py": ("_digest",),
    "paper.py": ("_instant", "policy_sha256", "PaperStore._load"),
    "collection_dispatch.py": (
        "_read_plan",
        "_worker_captures",
        "_runs",
        "_results",
        "_existing_observations",
    ),
    "collection_input_audit.py": ("_same_cycle", "_cycle_sources_match"),
    "terra_handoff.py": (
        "_read_plan",
        "_stored_cycle",
        "_registered_cycle",
        "_sources_match",
        "_sync_v2_plan",
        "historical_sources_match",
    ),
    "forward_cycle_registry.py": (
        "read_cycle",
        "_paper_guard",
        "cycle_proof_lower_bound",
        "cycle_order_authentication",
    ),
    "sentiment_input_registry.py": ("_registry",),
    "paired_action_rules.py": ("nav_intent",),
}


def _semantic_digest(node):
    """规范化空可选字段，保留 AST 节点、非空字段和列表中的全部元素。"""

    def normalize(value):
        if isinstance(value, ast.AST):
            fields = {
                key: normalize(item)
                for key, item in ast.iter_fields(value)
                if item is not None and not (isinstance(item, list) and not item)
            }
            return {"type": type(value).__name__, "fields": fields}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, bytes):
            return {"bytes_hex": value.hex()}
        if isinstance(value, complex):
            return {"complex": [value.real, value.imag]}
        return value

    payload = json.dumps(
        normalize(node), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _compatible_runtime(version=None):
    """拒绝未经审查的验证语义，并核对已加载函数与本机源码。"""
    configuration = {
        "contracts": _CONTRACT_SOURCES,
        "runtime": _ADDITIONAL_RUNTIME_SOURCES,
        "semantics": _SEMANTICS,
        "v3_semantics": _V3_SEMANTICS,
        "checks": _LOADED_CHECKS,
        "policy_schema": _POLICY_SCHEMA_SHA256,
        "policy_class": _POLICY_CLASS_AST_SHA256,
        "v4_source_verifier": _V4_SOURCE_CONTRACT_SHA256,
    }
    canonical = json.dumps(
        configuration, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    if hashlib.sha256(canonical).hexdigest() != _HISTORY_CONFIGURATION_SHA256:
        raise ValueError("historical verifier configuration changed")
    bindings = {
        "dispatch": "collection_dispatch",
        "collection_audit": "collection_input_audit",
        "terra_handoff": "terra_handoff",
        "cycles": "forward_cycle_registry",
        "inputs": "sentiment_input_registry",
        "actions": "paired_action_rules",
        "policies": "sentiment_missing_policy",
    }
    live_module = importlib.import_module("fund_research.live")
    ledger_module = importlib.import_module("fund_research.ledger")
    paper_module = importlib.import_module("fund_research.paper")
    models_module = importlib.import_module("fund_research.models")
    schema = json.dumps(
        _POLICY_MODEL.model_json_schema(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    if (
        any(
            getattr(decisions, attribute) is not importlib.import_module(f"fund_research.{module}")
            for attribute, module in bindings.items()
        )
        or policies.proofs is not proofs
        or decisions.proofs is not proofs
        or live_module.validate_history is not ledger_module.validate_history
        or decisions._instant is not paper_module._instant
        or policies._instant is not paper_module._instant
        or policies.policy_sha256 is not paper_module.policy_sha256
        or Forecast is not models_module.Forecast
        or Method is not models_module.Method
        or frozen_baseline
        is not importlib.import_module("fund_research.sentiment_missing_frozen_baseline")
        or Method.__pydantic_validator__ is not _METHOD_VALIDATOR
        or getattr(Method.model_validate, "__func__", None) is not BaseModel.model_validate.__func__
        or method_content_id is not models_module.method_content_id
        or frozen_baseline.dispatch
        is not importlib.import_module("fund_research.collection_dispatch")
        or frozen_baseline.cycles is not cycles
        or frozen_baseline.handoff_module
        is not importlib.import_module("fund_research.terra_handoff")
        or frozen_baseline.Forecast is not Forecast
        or frozen_baseline.Method is not Method
        or frozen_baseline.method_content_id is not method_content_id
        or frozen_baseline._forecast_snapshot_history
        is not ledger_module._forecast_snapshot_history
        or frozen_baseline._instant is not paper_module._instant
        or frozen_baseline.Path is not Path
        or frozen_baseline.json is not json
        or frozen_baseline.hashlib is not hashlib
        or decisions.Evidence is not models_module.Evidence
        or policies.MissingPolicyRequest is not _POLICY_MODEL
        or _POLICY_MODEL.__pydantic_validator__ is not _POLICY_VALIDATOR
        or getattr(_POLICY_MODEL.model_validate, "__func__", None) is not _POLICY_MODEL_VALIDATE
        or _POLICY_MODEL_VALIDATE is not BaseModel.model_validate.__func__
        or hashlib.sha256(schema).hexdigest() != _POLICY_SCHEMA_SHA256
    ):
        raise ValueError("historical verifier dependency binding changed")
    exact = {
        **_V1_POLICY_SOURCES,
        **_V1_DECISION_SOURCES,
        **_ADDITIONAL_RUNTIME_SOURCES,
    }
    for name in _SEMANTICS:
        exact.pop(name, None)
    selected = {name: dict(items) for name, items in _SEMANTICS.items()}
    if version in {_CONTRACT_V3, _CONTRACT_V4}:
        selected["sentiment_missing_decision.py"].update(_V3_SEMANTICS)
    for filename in sorted(set(exact) | set(selected)):
        module = importlib.import_module(f"fund_research.{filename[:-3]}")
        path = Path(module.__file__)
        raw = path.read_bytes()
        if filename in exact and hashlib.sha256(raw).hexdigest() != exact[filename]:
            raise ValueError("historical verifier dependency version unavailable")
        tree = ast.parse(raw, filename=str(path))
        if filename == "sentiment_missing_policy.py":
            classes = [
                item for item in tree.body if getattr(item, "name", None) == "MissingPolicyRequest"
            ]
            if len(classes) != 1 or _semantic_digest(classes[0]) != _POLICY_CLASS_AST_SHA256:
                raise ValueError("historical policy model semantic version unavailable")
        compiled = compile(raw, str(path), "exec")
        checks = {name: None for name in _LOADED_CHECKS.get(filename, ())}
        checks.update(selected.get(filename, {}))
        for qualified, expected in checks.items():
            node, code, loaded = tree, compiled, module
            for part in qualified.split("."):
                candidates = [item for item in node.body if getattr(item, "name", None) == part]
                codes = [
                    item
                    for item in code.co_consts
                    if isinstance(item, types.CodeType) and item.co_name == part
                ]
                if len(candidates) != 1 or len(codes) != 1:
                    raise ValueError("historical verifier dependency unavailable")
                node, code, loaded = candidates[0], codes[0], getattr(loaded, part, None)
            if getattr(loaded, "__code__", None) != code or getattr(
                loaded, "__globals__", None
            ) is not vars(module):
                raise ValueError("historical verifier loaded dependency differs from source")
            if expected and _semantic_digest(node) != expected:
                raise ValueError("historical verifier semantic version unavailable")


def _contract(policy_identity, decision_identity):
    policy_version = policy_identity.get("proof_contract")
    decision_version = decision_identity.get("proof_contract")
    policy_sources = policy_identity["dependencies"]["direct_source_sha256"]
    decision_sources = decision_identity["decision_source_sha256"]

    if decision_version == _CONTRACT_V4:
        if (
            policy_version != _CONTRACT
            or policy_sources != _V2_POLICY_SOURCES
            or not isinstance(decision_sources, dict)
            or set(decision_sources) != set(_V3_DECISION_SOURCES)
        ):
            raise ValueError("historical v4 policy proof contract unavailable")
        return _CONTRACT_V4

    for version, (expected_policy, expected_decision) in _CONTRACT_SOURCES.items():
        policy_marker = _CONTRACT if version in {_CONTRACT, _CONTRACT_V3} else None
        decision_marker = version if policy_marker is not None else None
        if (
            policy_version == policy_marker
            and decision_version == decision_marker
            and policy_sources == expected_policy
            and decision_sources == expected_decision
        ):
            return version
    raise ValueError("historical missing-evidence proof contract unavailable")


def _v4_source_contract():
    """独立核对 v4 源码契约的载入实现、常量及直接全局绑定。"""
    module = importlib.import_module("fund_research.sentiment_missing_source_contract")
    raw = Path(module.__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _V4_SOURCE_CONTRACT_SHA256:
        raise ValueError("historical v4 source contract unavailable")
    tree = ast.parse(raw, filename=module.__file__)
    compiled = compile(raw, module.__file__, "exec")
    names = (
        "_self_check",
        "_live_scope",
        "_live_projection",
        "verify_loaded_bindings",
        "_validate_contents",
        "_boundary",
        "archive_sources",
        "verify_sources",
    )
    for name in names:
        matches = [
            item
            for item in compiled.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        actual = getattr(module, name, None)
        if (
            len(matches) != 1
            or getattr(actual, "__code__", None) != matches[0]
            or getattr(actual, "__globals__", None) is not vars(module)
        ):
            raise ValueError("historical v4 source contract implementation binding unavailable")
    assignments = {}
    for item in tree.body:
        if (
            isinstance(item, ast.Assign)
            and len(item.targets) == 1
            and isinstance(item.targets[0], ast.Name)
        ):
            name = item.targets[0].id
            if name in {"_SCHEMA", "_LIVE", "_LIVE_PROJECTION", "_CONTRACT_SHA256", "_EXACT"}:
                if name in assignments:
                    raise ValueError("historical v4 source contract constant ambiguous")
                assignments[name] = ast.literal_eval(item.value)
            elif name == "_ROOT_METHODS":
                if (
                    name in assignments
                    or not isinstance(item.value, ast.Call)
                    or not isinstance(item.value.func, ast.Name)
                    or item.value.func.id != "frozenset"
                    or len(item.value.args) != 1
                ):
                    raise ValueError("historical v4 source contract methods unavailable")
                assignments[name] = frozenset(ast.literal_eval(item.value.args[0]))
    if set(assignments) != {
        "_SCHEMA",
        "_LIVE",
        "_LIVE_PROJECTION",
        "_CONTRACT_SHA256",
        "_EXACT",
        "_ROOT_METHODS",
    } or any(getattr(module, name, None) != value for name, value in assignments.items()):
        raise ValueError("historical v4 source contract constants changed")
    if (
        module._LOADED_SOURCE != _V4_SOURCE_CONTRACT_SHA256
        or module.history is not importlib.import_module(__name__)
        or module.artifacts is not importlib.import_module("fund_research.trusted_model_bytes")
        or module.directories
        is not importlib.import_module("fund_research.paired_portfolio_protocol")
        or module._SEMANTIC is not _semantic_digest
        or module._COMPATIBLE_RUNTIME is not _compatible_runtime
        or module.ast is not ast
        or module.hashlib is not hashlib
        or module.json is not json
        or module.importlib is not importlib
        or module.stat is not importlib.import_module("stat")
        or module.Path is not Path
        or module.CodeType is not types.CodeType
        or module.SimpleNamespace is not types.SimpleNamespace
        or module.Decimal is not importlib.import_module("decimal").Decimal
        or module.Context is not importlib.import_module("decimal").Context
        or module.localcontext is not importlib.import_module("decimal").localcontext
        or module.ROUND_HALF_EVEN != importlib.import_module("decimal").ROUND_HALF_EVEN
    ):
        raise ValueError("historical v4 source contract global binding unavailable")
    return module


def _verify_v1_collection(session, cycle, identity):
    saved = identity["collection"]
    plan = decisions.dispatch._read_plan(session.ledger, identity["dispatch_id"])
    handoff = decisions.terra_handoff._read_plan(session.ledger, plan["handoff_plan_id"])
    if (
        not decisions.collection_audit._same_cycle(handoff, cycle["context"])
        or not decisions.collection_audit._cycle_sources_match(
            session.ledger, handoff, identity["cycle_id"]
        )
        or plan["handoff_plan_id"] != saved["handoff_plan_id"]
        or _instant(plan["information_cutoff"]) != _instant(saved["information_cutoff"])
    ):
        raise ValueError("historical collection binding changed")
    cutoff = _instant(saved["information_cutoff"])
    if decisions._collection_snapshot(session, plan, cutoff) != saved["proof_snapshot"]:
        raise ValueError("historical collection snapshot changed")
    material = decisions._reviewed_material(
        session,
        plan,
        identity["fund_code"],
        cutoff,
        identity["rejected_evidence"],
        identity["direct_evidence_ids"],
    )
    if material.pop("capture_review"):
        raise ValueError("historical capture semantic review unavailable")
    material["assessment"] = "caller_declared_no_usable_evidence"
    if material != saved["material_review"]:
        raise ValueError("historical collection review changed")


def _verified(session, db, decision_id):
    _compatible_runtime()
    live_type = importlib.import_module("fund_research.live").LiveSession
    ledger_type = importlib.import_module("fund_research.ledger").Ledger
    paper_type = importlib.import_module("fund_research.paper").PaperStore
    if (
        any(
            getattr(getattr(session, name), "__func__", None) is not getattr(live_type, name)
            for name in ("_cycle_history", "_baseline_predictions")
        )
        or session.paper._load is not paper_type._load
        or getattr(session.ledger.validate_forecast_dependencies, "__func__", None)
        is not ledger_type.validate_forecast_dependencies
    ):
        raise ValueError("historical cycle reader identity changed")
    now = _instant(session.clock())
    events, observations, finals = proofs._records(
        session.ledger, now, decisions._EVENTS, decisions._OBSERVATIONS, decisions._FINALS
    )
    matched = [item for item in events.values() if item["record_id"] == decision_id]
    if len(matched) != 1:
        raise ValueError("historical missing decision unavailable")
    event = matched[0]
    event_id, identity = event["event_id"], event["identity"]
    observation, final = observations.get(event_id), finals.get(event_id)
    if observation is None or final is None or identity["schema"] != decisions._SCHEMA:
        raise ValueError("historical missing decision incomplete")
    sync = [
        item
        for item in session.ledger._read(decisions._FINALS + "_sync_observations")
        if item["event_id"] == event_id
    ]
    if len(sync) != 1:
        raise ValueError("historical missing decision observation unavailable")
    policy_events, policy_observations, policy_finals = policies._all(session.ledger, now)
    matched_policy = [
        item for item in policy_events.values() if item["record_id"] == identity["policy_id"]
    ]
    if len(matched_policy) != 1:
        raise ValueError("historical missing policy unavailable")
    policy_event = matched_policy[0]
    policy_id = policy_event["event_id"]
    policy_final = policy_finals.get(policy_id)
    policy_sync = [
        item
        for item in session.ledger._read(policies._FINALS + "_sync_observations")
        if item["event_id"] == policy_id
    ]
    if (
        policy_id not in policy_observations
        or policy_final is None
        or len(policy_sync) != 1
        or policy_event["event_sha256"] != identity["policy_event_sha256"]
        or policy_final["final_sha256"] != identity["policy_final_sha256"]
        or policy_sync[0]["sync_observation_sha256"] != identity["policy_final_sync_sha256"]
    ):
        raise ValueError("historical missing policy proof unavailable")
    policy_identity = policy_event["identity"]
    version = _contract(policy_identity, identity)
    if version != _CONTRACT_V4 and "source_manifest" in identity:
        raise ValueError("source manifest unavailable in prior contract")
    _compatible_runtime(version)
    spec = policies.MissingPolicyRequest.model_validate(policy_identity["spec"])
    deps = policy_identity["dependencies"]
    cycle, _, baseline = frozen_baseline.read_frozen_baseline(
        session,
        identity["cycle_id"],
        identity["fund_code"],
        dispatch_id=identity["dispatch_id"],
    )
    context = cycle["context"]
    cycle_time = _instant(cycle["event"]["recorded_at"])
    if (
        cycles.cycle_order_authentication(cycle, baseline.issued_at) != "recorded_before"
        or not _instant(context["information_cutoff"])
        <= _instant(baseline.issued_at)
        < _instant(event["recorded_at"])
        or _instant(baseline.issued_at) > _instant(context["deadline"])
        or _instant(baseline.issued_at) > now
    ):
        raise ValueError("historical baseline decision timing unavailable")
    zone = ZoneInfo("Asia/Shanghai")
    scheduled = datetime.combine(
        cycle_time.astimezone(zone).date(), time.fromisoformat(deps["forecast_time"]), zone
    )
    state = session.paper._load(db, "sentiment")
    account = deps["account"]
    if (
        cycles._paper_guard(session.paper, db) != account["guard"]
        or state["account_id"] != account["account_id"]
        or state["name"] != account["name"]
        or state["initial_cash"] != account["initial_cash"]
        or policy_sha256(state["policy"]) != account["policy_sha256"]
        or cycle["event"]["guard"] != account["guard"]
        or context["funds"] != deps["funds"]
        or context["thresholds"] != deps["thresholds"]
        or context["method_id"] != deps["baseline_method_id"]
        or baseline.model_dump(mode="json") != identity["baseline_prediction"]
        or identity["fund_code"] not in context["funds"]
        or identity["target_date"] != context["target_nav_date"]
        or _instant(identity["scheduled_start"]) != _instant(scheduled)
        or _instant(identity["decision"]["deadline"]) != _instant(context["deadline"])
        or not _instant(spec.start_at) <= cycle_time < _instant(spec.end_at)
        or not _instant(spec.start_at) <= _instant(scheduled) < _instant(spec.end_at)
        or not _instant(policy_final["observed_at"]) < cycle_time
        or not _instant(policy_sync[0]["observed_at"]) < _instant(scheduled)
        or not _instant(identity["collection"]["information_cutoff"])
        <= _instant(event["recorded_at"])
        < _instant(context["deadline"])
    ):
        raise ValueError("historical missing policy or cycle binding changed")
    action = (
        decisions.actions.nav_intent(baseline.p_up, **context["thresholds"])
        if spec.action == "baseline"
        else "hold"
    )
    if (
        identity["mode"] != spec.action
        or identity["action"] != action
        or identity["label_scope"] != "frequency_baseline_fallback"
        or identity["sentiment_success_eligible"] is not False
    ):
        raise ValueError("historical missing action or label changed")
    if any(
        item["cycle_id"] == identity["cycle_id"] and item["fund_code"] == identity["fund_code"]
        for item in inputs._registry(session.ledger, now)[0].values()
    ):
        raise ValueError("historical sentiment input conflicts with fallback")
    for raw in session.ledger._read("predictions"):
        prediction = Forecast.model_validate(raw)
        if (
            prediction.mode == "forward"
            and prediction.fund_code == identity["fund_code"]
            and prediction.target_nav_date.isoformat() == identity["target_date"]
            and prediction.method_id != context["method_id"]
        ):
            raise ValueError("historical sentiment prediction conflicts with fallback")
    if version == _CONTRACT_V4:
        source_contract = _v4_source_contract()
        manifest = identity.get("source_manifest")
        archive = session.ledger.root / "missing-source-artifacts-v4"
        if archive.is_symlink():
            raise ValueError("historical v4 source archive unavailable")
        source_check = source_contract.verify_sources(archive, manifest)
        runtime_check = source_contract.verify_loaded_bindings(session)
        if (
            source_check.get("static_source_scope") != "matched"
            or runtime_check.get("runtime_binding_scope")
            != "matched_for_listed_functions_and_globals"
            or not isinstance(manifest, dict)
            or not isinstance(manifest.get("files"), dict)
            or any(
                manifest["files"].get(name) != digest
                for name, digest in identity["decision_source_sha256"].items()
            )
            or any(
                manifest["files"].get(name) != digest
                for name, digest in deps["direct_source_sha256"].items()
            )
        ):
            raise ValueError("historical v4 source or runtime binding unavailable")
    if version in {_CONTRACT, _CONTRACT_V3, _CONTRACT_V4}:
        decisions._verify_collection(session, cycle, identity)
        if version in {_CONTRACT_V3, _CONTRACT_V4}:
            decisions._verify_capture_declarations(identity)
        elif "capture_declarations" in identity:
            raise ValueError("capture declarations unavailable in prior contract")
    else:
        if "capture_declarations" in identity:
            raise ValueError("capture declarations unavailable in prior contract")
        _verify_v1_collection(session, cycle, identity)
    if _instant(session.clock()) < now:
        raise ValueError("historical missing decision clock moved backwards")
    _compatible_runtime(version)
    return {
        "status": "recorded",
        "event": event,
        "observation": observation,
        "final": final,
        "final_sync_observation": sync[0],
        "proof_contract": version,
        "execution_authorized": False,
        "independent_time_authentication": "unknown",
        **(
            {
                "source_authentication": "missing_decision_sources_and_listed_runtime_bindings",
                "shadow_source_authentication": "unknown",
                "runtime_dependency_authentication": "unknown",
                "noncooperative_write_authentication": "unknown",
                "final_observation_durability_authentication": "unknown",
            }
            if version == _CONTRACT_V4
            else {}
        ),
    }


def read_historical_missing_decision(session, decision_id, *, db=None):
    """读取历史证明；db 为调用方持有的同一账户只读事务。"""
    with session.lock, session.ledger.lock:
        if db is not None:
            if not db.in_transaction:
                raise ValueError("active account snapshot required")
            return _verified(session, db, decision_id)
        with closing(session.paper._connect()) as connection:
            connection.execute("BEGIN")
            try:
                return _verified(session, connection, decision_id)
            finally:
                connection.rollback()
