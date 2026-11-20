# 功能概述：核对已有期限协议 v1 的读取契约。
# 代码库关系：复用真实协议登记和冻结账户，不依赖真实基金数据。
# 输入输出与副作用：仅写入 pytest 临时账户，保留原有源码严格身份。

from test_shadow_advice_horizon_protocol import configured as configured

from fund_research import shadow_advice_horizon_protocol as protocols


def test_v1_keeps_its_original_identity_and_reads_without_new_contract(configured):
    live, _, policy = configured
    policy["schema_version"] = "shadow_advice_horizon_v1"
    saved = protocols.register_protocol(live, policy)
    assert saved["status"] == "ready"
    assert "semantic_contract" not in saved["event"]["identity"]
    read = protocols.read_historical_protocol(live, saved["protocol_id"])
    assert read["status"] == "ready"
    assert read["event"] == saved["event"]
