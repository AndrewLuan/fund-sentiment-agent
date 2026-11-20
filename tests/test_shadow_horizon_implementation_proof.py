# 功能概述：核对影子订单记录的源码身份与归档字节清单。
# 代码库关系：独立测试递归身份结构；业务订单验证由相应账本测试覆盖。
# 输入输出与副作用：仅使用合成摘要，不读取外部文件或金融数据。

import pytest
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_contract as contract
from fund_research import shadow_advice_horizon_control as control
from fund_research import shadow_advice_horizon_control_execution as control_execution
from fund_research import shadow_advice_horizon_execution as execution
from fund_research import shadow_advice_horizon_protocol as protocols
from fund_research import shadow_horizon_function_hashes as function_hashes
from fund_research.shadow_horizon_implementation_proof import (
    freeze_implementation,
    historical_implementation_matches,
    verify_implementation_sources,
)


def test_nested_implementation_source_matches_archived_files():
    files = {
        "shadow_advice_horizon_control": "a" * 64,
        "shadow_advice_horizon_binding": "b" * 64,
        "shadow_advice_horizon_protocol": "c" * 64,
        "paper": "d" * 64,
    }
    implementation = {
        "module_sha256": files["shadow_advice_horizon_control"],
        "binding": {
            "module_sha256": files["shadow_advice_horizon_binding"],
            "dependency_sha256": {"paper.py": files["paper"]},
            "loaded_functions": {},
        },
        "protocol": {
            "module_sha256": files["shadow_advice_horizon_protocol"],
            "dependencies": {"paper.py": files["paper"]},
            "functions": {},
        },
        "loaded_dependencies": {"paper.sha256": files["paper"]},
    }
    assert (
        verify_implementation_sources(
            implementation, "shadow_advice_horizon_control", {"source_files": files}
        )["status"]
        == "matched"
    )
    implementation["binding"]["dependency_sha256"]["paper.py"] = "e" * 64
    with pytest.raises(ValueError, match="does not match archived"):
        verify_implementation_sources(
            implementation, "shadow_advice_horizon_control", {"source_files": files}
        )
    with pytest.raises(ValueError, match="schema unavailable"):
        verify_implementation_sources(
            {"module_sha256": files["shadow_advice_horizon_control"]},
            "shadow_advice_horizon_control",
            {"source_files": files},
        )


def test_real_implementation_structures_match_source_archive(configured):
    live, _, _ = configured
    captured = contract.capture_contract(live.root / "synthetic-source-archive")
    for module, implementation in (
        ("shadow_advice_horizon_execution", execution._implementation()),
        ("shadow_advice_horizon_control", control._implementation()),
        ("shadow_advice_horizon_control_execution", control_execution._implementation()),
    ):
        assert (
            verify_implementation_sources(implementation, module, captured)["status"] == "matched"
        )


def test_order_records_its_frozen_source_before_historical_use(configured):
    live, _, _ = configured
    directory = live.root / "shadow-horizon-sources"
    initial = contract.capture_contract(directory)
    plan = {
        "event": {
            "identity": {
                "policy": {"schema_version": "shadow_advice_horizon_v2"},
                "semantic_contract": initial,
            }
        }
    }
    implementation = execution._implementation()
    module = "shadow_advice_horizon_execution"
    frozen = freeze_implementation(live, plan, implementation, module)
    assert historical_implementation_matches(
        live, plan, implementation, implementation, frozen, module
    )
    assert not historical_implementation_matches(
        live, plan, implementation, implementation, None, module
    )
    altered = {**implementation, "module_sha256": "0" * 64}
    with pytest.raises(ValueError, match="does not match archived"):
        historical_implementation_matches(live, plan, altered, implementation, frozen, module)
    missing = {**implementation, "loaded_dependencies": {}}
    with pytest.raises(ValueError, match="fields changed"):
        historical_implementation_matches(live, plan, missing, implementation, frozen, module)
    dependencies = dict(implementation["loaded_dependencies"])
    dependencies["paper._offset"] = "0" * 64
    changed = {**implementation, "loaded_dependencies": dependencies}
    with pytest.raises(ValueError, match="function hash changed"):
        historical_implementation_matches(live, plan, changed, implementation, frozen, module)


def test_runtime_alias_replacement_is_rejected(monkeypatch):
    monkeypatch.setitem(function_hashes._BINDING, "paper.offset", ("paper", "_close"))
    with pytest.raises(ValueError, match="mapping changed"):
        protocols._source()
