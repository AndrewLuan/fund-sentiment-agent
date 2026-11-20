# 功能概述：关联影子订单写入时的实现摘要与已归档源码。
# 代码库关系：由期限影子协议消费；交易条件和账本由对应业务模块复核。
# 输入输出与副作用：只校验固定结构和 SHA256 对应关系，不执行源码或写入文件。


def _match_hash(files, module, digest):
    if not isinstance(digest, str) or files.get(module) != digest:
        raise ValueError("shadow implementation source does not match archived bytes")


def _source(value, module, files):
    if not isinstance(value, dict):
        raise ValueError("shadow implementation identity unavailable")
    schemas = {
        "shadow_advice_horizon_execution": {
            "module_sha256",
            "precheck_sha256",
            "precheck_function",
            "paper_functions",
            "loaded_dependencies",
            "binding",
            "protocol",
        },
        "shadow_advice_horizon_control": {
            "module_sha256",
            "binding",
            "protocol",
            "loaded_dependencies",
        },
        "shadow_advice_horizon_control_execution": {
            "module_sha256",
            "control_check_sha256",
            "control_check",
            "order_core",
        },
        "shadow_advice_horizon_control_check": {"module_sha256", "control", "execution"},
        "shadow_advice_horizon_binding": {
            "module_sha256",
            "dependency_sha256",
            "loaded_functions",
        },
        "shadow_advice_horizon_protocol": {"module_sha256", "dependencies", "functions"},
    }
    if set(value) != schemas.get(module):
        raise ValueError("shadow implementation schema unavailable")
    _match_hash(files, module, value.get("module_sha256"))
    for key in ("dependencies", "dependency_sha256"):
        if key in value:
            if not isinstance(value[key], dict):
                raise ValueError("shadow implementation dependencies unavailable")
            for name, digest in value[key].items():
                _match_hash(files, name.removesuffix(".py"), digest)
    loaded = value.get("loaded_dependencies", {})
    if not isinstance(loaded, dict):
        raise ValueError("shadow implementation loaded dependencies unavailable")
    for name, digest in loaded.items():
        if name.endswith(".source_sha256"):
            _match_hash(files, name.removesuffix(".source_sha256"), digest)
        elif name.endswith(".sha256"):
            _match_hash(files, name.removesuffix(".sha256"), digest)
    if "precheck_sha256" in value:
        _match_hash(files, "shadow_advice_horizon_exit_check", value["precheck_sha256"])
    if "control_check_sha256" in value:
        _match_hash(files, "shadow_advice_horizon_control_check", value["control_check_sha256"])
    for key, nested_module in (
        ("binding", "shadow_advice_horizon_binding"),
        ("protocol", "shadow_advice_horizon_protocol"),
        ("control_check", "shadow_advice_horizon_control_check"),
        ("order_core", "shadow_advice_horizon_execution"),
        ("control", "shadow_advice_horizon_control"),
        ("execution", "shadow_advice_horizon_execution"),
    ):
        if key in value:
            _source(value[key], nested_module, files)


def verify_implementation_sources(implementation, module, source_contract):
    """验证事件内所有列明的源码摘要对应同一份已归档源码清单。"""
    if module not in {
        "shadow_advice_horizon_execution",
        "shadow_advice_horizon_control",
        "shadow_advice_horizon_control_execution",
    } or not isinstance(source_contract, dict):
        raise ValueError("unknown shadow implementation scope")
    files = source_contract.get("source_files")
    if not isinstance(files, dict):
        raise ValueError("shadow source archive identities unavailable")
    _source(implementation, module, files)
    return {"status": "matched", "scope": "recorded_source_hashes"}


def freeze_implementation(session, plan, implementation, module):
    """将实际写入实现的源码原件绑定到未来期限协议。"""
    from . import shadow_advice_horizon_contract as contract
    from . import shadow_horizon_function_hashes as function_hashes

    identity = plan["event"]["identity"]
    if identity["policy"]["schema_version"] == "shadow_advice_horizon_v1":
        return None
    directory = session.root / "shadow-horizon-sources"
    frozen = contract.capture_contract(directory)
    contract.verify_archived_contract(identity["semantic_contract"], directory)
    if not contract.compatible(identity["semantic_contract"], frozen):
        raise ValueError("shadow implementation differs from frozen semantic contract")
    verify_implementation_sources(implementation, module, frozen)
    function_hashes.verify_function_records(
        directory, frozen["source_files"], implementation, implementation
    )
    return frozen


def historical_implementation_matches(session, plan, saved, current, frozen, module):
    """复核事件写入版本和当前加载版本，留存完整源码摘要。"""
    from . import shadow_advice_horizon_contract as contract
    from . import shadow_horizon_function_hashes as function_hashes

    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    identity = plan["event"]["identity"]
    if identity["policy"]["schema_version"] == "shadow_advice_horizon_v1":
        return saved == current
    if not isinstance(frozen, dict):
        return False
    directory = session.root / "shadow-horizon-sources"
    contract.verify_archived_contract(identity["semantic_contract"], directory)
    contract.verify_archived_contract(frozen, directory)
    if not contract.compatible(identity["semantic_contract"], frozen):
        return False
    verify_implementation_sources(saved, module, frozen)
    function_hashes.verify_function_records(directory, frozen["source_files"], saved, current)
    return contract.verify_compatible(frozen, directory)["status"] == "compatible"
