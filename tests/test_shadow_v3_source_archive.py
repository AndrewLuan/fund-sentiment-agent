# 功能概述：验证 V3 影子来源源码归档和历史语义兼容。
# 代码库关系：复用本机内容寻址存储及版本化静态源码核验，不执行旧源码。
# 输入输出与副作用：仅使用 pytest 临时目录和合成注释/关键逻辑变化。

from copy import deepcopy
from types import SimpleNamespace

import pytest

from fund_research import shadow_horizon_semantic_compile as semantics
from fund_research import shadow_v3_link as link
from fund_research import trusted_model_bytes as trusted


def test_archived_v3_source_accepts_comment_and_rejects_semantic_change(tmp_path):
    session = SimpleNamespace(root=tmp_path)
    captured = link.capture_source(session)
    directory = tmp_path / "shadow-horizon-v3-sources"
    module = "main_strategy_order_identity"
    saved = deepcopy(captured)
    raw = trusted.read_bytes(directory, saved["dependencies"][module]["source_sha256"])
    comment = raw + b"\n# synthetic comment-only revision\n"
    changed = saved["dependencies"][module]
    changed["source_sha256"] = trusted.put_bytes(directory, comment)
    changed["semantic_sha256"] = semantics.module_semantic(comment, link._DEPENDENCIES[module])
    changed["functions"] = semantics.archived_functions(comment, link._DEPENDENCIES[module])
    assert (
        link.verify_historical_source(session, saved, link.source_identity())["status"]
        == "compatible"
    )
    unrelated = raw + b"\ndef unrelated_presentation_helper():\n    return 'display'\n"
    changed["source_sha256"] = trusted.put_bytes(directory, unrelated)
    changed["semantic_sha256"] = semantics.module_semantic(unrelated, link._DEPENDENCIES[module])
    changed["functions"] = semantics.archived_functions(unrelated, link._DEPENDENCIES[module])
    assert (
        link.verify_historical_source(session, saved, link.source_identity())["status"]
        == "compatible"
    )

    altered = raw.replace(b"return _valid_pending(order)", b"return True", 1)
    assert altered != raw
    changed["source_sha256"] = trusted.put_bytes(directory, altered)
    changed["semantic_sha256"] = semantics.module_semantic(altered, link._DEPENDENCIES[module])
    changed["functions"] = semantics.archived_functions(altered, link._DEPENDENCIES[module])
    with pytest.raises(ValueError, match="semantic version unavailable"):
        link.verify_historical_source(session, saved, link.source_identity())
    (directory / f"{changed['source_sha256']}.bin").unlink()
    with pytest.raises(OSError):
        link.verify_historical_source(session, saved, link.source_identity())
