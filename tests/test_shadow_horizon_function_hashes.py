# 功能概述：验证影子订单的历史函数源码摘要计算。
# 代码库关系：复用内容寻址存储；历史源码只作为文本解析。
# 输入输出与副作用：临时目录仅保存合成源码字节。

import hashlib

import pytest
from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_contract as contract
from fund_research import shadow_advice_horizon_control as control
from fund_research import shadow_advice_horizon_control_execution as control_execution
from fund_research import shadow_advice_horizon_execution as execution
from fund_research import trusted_model_bytes
from fund_research.shadow_horizon_function_hashes import (
    archived_function_hash,
    verify_function_records,
)


def test_archived_function_hash_reads_verified_source_without_execution(tmp_path):
    source = (
        b"raise RuntimeError('must not execute')\n\nclass A:\n    def f(self):\n        return 1\n"
    )
    digest = trusted_model_bytes.put_bytes(tmp_path, source)
    files = {"sample": digest}
    expected = hashlib.sha256(b"def f(self):\n        return 1").hexdigest()
    assert archived_function_hash(tmp_path, files, "sample", "A.f") == expected
    with pytest.raises(ValueError, match="function unavailable"):
        archived_function_hash(tmp_path, files, "sample", "A.missing")
    (tmp_path / f"{digest}.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        archived_function_hash(tmp_path, files, "sample", "A.f")


def test_implementation_requires_all_actual_function_hashes(configured):
    live, _, _ = configured
    directory = live.root / "synthetic-function-sources"
    sources = contract.capture_contract(directory)
    current = execution._implementation()
    for identity in (current, control._implementation(), control_execution._implementation()):
        assert (
            verify_function_records(directory, sources["source_files"], identity, identity)[
                "status"
            ]
            == "matched"
        )
    removed = {**current, "loaded_dependencies": {}}
    with pytest.raises(ValueError, match="fields changed"):
        verify_function_records(directory, sources["source_files"], removed, current)
    dependencies = dict(current["loaded_dependencies"])
    dependencies["paper._offset"] = "0" * 64
    changed = {**current, "loaded_dependencies": dependencies}
    with pytest.raises(ValueError, match="function hash changed"):
        verify_function_records(directory, sources["source_files"], changed, current)
