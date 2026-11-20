# 功能概述：独立核对缺证回退 v4 已归档源码的静态内容。
# 主要职责：verify_v4_archive 读取内容寻址材料，复用原契约检查文件摘要及 live 投影。
# 代码库关系：复用 sentiment_missing_source_contract 的受审常量、静态投影和自检，
# sentiment_missing_history 的 AST 摘要，以及 trusted_model_bytes 的受控只读接口。
# 输入输出与副作用：接收现有归档目录及原始清单，返回静态匹配或未知；不执行归档代码、
# 不验证历史事件、账户或当前执行器，不写入资料。调用方负责目录祖先和并发写入控制。

import ast
import hashlib
import json
import types
from pathlib import Path
from types import SimpleNamespace

from . import paired_portfolio_protocol as directories
from . import sentiment_missing_history as history
from . import sentiment_missing_source_contract as contract
from . import trusted_model_bytes as artifacts

_CONTRACT_ID = "f126b7108d39208cb216edadff7840b89e4f0fceb14cdba41ad064796dc314e9"
_CONTRACT_SOURCE_ID = "2f5a3df91daeb0bae2398eebeb36ecfed6c2db344f2ae6c8476ce8a921f6d412"
_SEMANTIC_SOURCE_ID = "03ed5fc37fdf523e72d3fdb248d7bd9d86e16045a4adc3846f4fb0388a99f9e4"


def _check_static_verifier():
    """固定原静态契约与 AST 摘要函数，独立于旧运行时的完整源码检查。"""
    contract_raw = Path(contract.__file__).read_bytes()
    compiled_contract = compile(contract_raw, contract.__file__, "exec")
    if (
        hashlib.sha256(contract_raw).hexdigest() != _CONTRACT_SOURCE_ID
        or contract._CONTRACT_SHA256 != _CONTRACT_ID
        or contract._SEMANTIC is not history._semantic_digest
        or contract.history is not history
        or contract.ast is not ast
        or contract.json is not json
        or contract.hashlib is not hashlib
    ):
        raise ValueError("archived source verifier binding changed")
    for name in ("_self_check", "_live_scope", "_live_projection"):
        codes = [
            item
            for item in compiled_contract.co_consts
            if isinstance(item, types.CodeType) and item.co_name == name
        ]
        function = getattr(contract, name, None)
        if (
            len(codes) != 1
            or getattr(function, "__code__", None) != codes[0]
            or getattr(function, "__globals__", None) is not vars(contract)
        ):
            raise ValueError("archived source verifier implementation changed")
    contract._self_check()
    raw = Path(history.__file__).read_text(encoding="utf-8")
    tree = ast.parse(raw, filename=history.__file__)
    nodes = [item for item in tree.body if getattr(item, "name", None) == "_semantic_digest"]
    code = compile(raw, history.__file__, "exec")
    codes = [
        item
        for item in code.co_consts
        if isinstance(item, types.CodeType) and item.co_name == "_semantic_digest"
    ]
    if (
        len(nodes) != 1
        or len(codes) != 1
        or history._semantic_digest.__code__ != codes[0]
        or history._semantic_digest.__globals__ is not vars(history)
        or history.ast is not ast
        or history.json is not json
        or history.hashlib is not hashlib
        or hashlib.sha256(ast.get_source_segment(raw, nodes[0]).encode()).hexdigest()
        != _SEMANTIC_SOURCE_ID
    ):
        raise ValueError("archived AST verifier identity changed")


def verify_v4_archive(archive_root, manifest):
    """只核对 v4 源码归档；缺失、变更及不可读取均返回 unknown。"""
    result = {
        "status": "unknown",
        "scope": "v4_archived_static_source_only",
        "static_source_scope": "unknown",
        "historical_event_authentication": "unknown",
        "account_authentication": "unknown",
        "runtime_dependency_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "execution_authorized": False,
    }
    try:
        _check_static_verifier()
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"schema", "files", "live_projection_sha256"}
            or manifest["schema"] != contract._SCHEMA
            or manifest["live_projection_sha256"] != contract._LIVE_PROJECTION
            or not isinstance(manifest["files"], dict)
            or set(manifest["files"]) != set(contract._EXACT) | {contract._LIVE}
        ):
            raise ValueError("v4 source manifest unavailable")
        root = Path(archive_root).resolve(strict=True)
        with directories._pinned_root(SimpleNamespace(root=root)) as check:
            contents = {
                name: artifacts.read_bytes(root, digest)
                for name, digest in manifest["files"].items()
            }
            if (
                any(
                    hashlib.sha256(contents[name]).hexdigest() != digest
                    for name, digest in contract._EXACT.items()
                )
                or contract._live_projection(contents[contract._LIVE]) != contract._LIVE_PROJECTION
            ):
                raise ValueError("v4 archived source differs from reviewed contract")
            _check_static_verifier()
            check()
        return {**result, "static_source_scope": "matched"}
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, AttributeError) as exc:
        return {
            **result,
            "reason": "static_source_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        }
