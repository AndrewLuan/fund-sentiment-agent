# 功能概述：检查固定期限配对历史记录的局部身份与时间链接，建立未来版本化审计入口。
# 主要职责：inspect_candidate_links 检查调用方提供的政策、载体、动作和执行观察投影；
# 每条记录重算规范哈希并核对父子身份、实际观察顺序、截止与中断标记。
# 代码库关系：复用 paired_portfolio_protocol 的规范哈希和 paper 的带时区时间解析；
# 记录形状对应 fixed_horizon_paired_guard、evidence 和 executor 的当前事件结构。
# 输入输出与副作用：只读取调用方传入的数据，不读取或执行账本内容，不写磁盘和账户。
# 该候选只检查链接；订单、净值、费用、模型、控制库及原始记录尚需独立验证。
# 目前没有已审阅的生产写入器版本，所有结果均为 unknown，不授权策略切换或交易。

from collections.abc import Mapping

from . import paired_portfolio_protocol as directories
from .paper import _instant

# 新增生产版本须在代码评审中固定写入器身份及其完整独立验证实现；调用方不能配置。
_REVIEWED_WRITERS = frozenset()


def _record(value, keys, hash_name):
    """校验一条已解码记录的字段集合和规范哈希。"""
    if not isinstance(value, dict) or set(value) != set(keys) | {hash_name}:
        raise ValueError("historical record shape invalid")
    if value[hash_name] != directories._digest({k: v for k, v in value.items() if k != hash_name}):
        raise ValueError("historical record hash mismatch")
    return value


def _event(value):
    """核对事件的记录身份、内容身份及事件哈希。"""
    item = _record(value, {"event_id", "record_id", "identity", "recorded_at"}, "event_sha256")
    if not isinstance(item["event_id"], str) or not item["event_id"]:
        raise ValueError("historical event id unavailable")
    if not isinstance(item["identity"], dict) or item["record_id"] != directories._digest(
        item["identity"]
    ):
        raise ValueError("historical event identity mismatch")
    return item


def _event_chain(event, observation, final, sync, deadline):
    """核对事件、观察和最终同步记录；时间必须在对应截止之前。"""
    _event(event)
    _record(observation, {"event_id", "event_sha256", "observed_at"}, "observation_sha256")
    _record(final, {"event_id", "observation_sha256", "observed_at"}, "final_sha256")
    _record(sync, {"event_id", "final_sha256", "observed_at"}, "sync_observation_sha256")
    if (
        observation["event_id"] != event["event_id"]
        or observation["event_sha256"] != event["event_sha256"]
        or final["event_id"] != event["event_id"]
        or final["observation_sha256"] != observation["observation_sha256"]
        or sync["event_id"] != event["event_id"]
        or sync["final_sha256"] != final["final_sha256"]
        or not _instant(event["recorded_at"])
        <= _instant(observation["observed_at"])
        <= _instant(final["observed_at"])
        <= _instant(sync["observed_at"])
        < _instant(deadline)
    ):
        raise ValueError("historical event observation mismatch")


def _candidate_links(bundle):
    """验证一个策略与一个动作的投影链接，不校验订单或收益真实性。"""
    names = {
        "policy_event",
        "policy_observation",
        "policy_final",
        "policy_sync",
        "claim",
        "guard",
        "activation",
        "action_event",
        "action_observation",
        "action_final",
        "action_sync",
        "execution",
        "execution_observation",
        "execution_completion",
        "execution_completion_observation",
        "uncertainties",
    }
    if not isinstance(bundle, Mapping) or set(bundle) != names:
        raise ValueError("historical bundle fields invalid")
    if not isinstance(bundle["uncertainties"], list) or bundle["uncertainties"]:
        raise ValueError("historical uncertainty unavailable or present")
    p = bundle["policy_event"]
    a = bundle["action_event"]
    policy = p["identity"]["policy"]
    deadline = a["identity"]["decision"]["deadline"]
    _event_chain(
        p,
        bundle["policy_observation"],
        bundle["policy_final"],
        bundle["policy_sync"],
        policy["start_at"],
    )
    _event_chain(
        a, bundle["action_observation"], bundle["action_final"], bundle["action_sync"], deadline
    )
    claim = _record(
        bundle["claim"], {"schema", "claim_id", "identity", "recorded_at"}, "event_sha256"
    )
    g = _record(
        bundle["guard"],
        {
            "schema",
            "claim_id",
            "claim_event_sha256",
            "identity",
            "state",
            "claimed_at",
            "activated_at",
            "policy_record_id",
            "policy_event_sha256",
            "policy_final_sha256",
        },
        "guard_sha256",
    )
    act = _record(
        bundle["activation"], {"claim_id", "guard_sha256", "observed_at"}, "observation_sha256"
    )
    gi, pi, ai = g["identity"], p["identity"], a["identity"]
    if (
        claim["claim_id"] != directories._digest(claim["identity"])
        or g["state"] != "active"
        or g["claim_id"] != claim["claim_id"]
        or g["claim_event_sha256"] != claim["event_sha256"]
        or g["identity"] != claim["identity"]
        or g["claimed_at"] != claim["recorded_at"]
        or gi["policy"] != policy
        or gi["policy_sha256"] != directories._digest(policy)
        or gi["carrier_protocol_id"] != pi["carrier_protocol_id"]
        or gi["carrier_binding_sha256"] != pi["carrier_binding_sha256"]
        or gi["store_sha256"] != pi["carrier_store_sha256"]
        or gi["executor_identity"] != pi["executor_identity"]
        or g["policy_record_id"] != p["record_id"]
        or g["policy_event_sha256"] != p["event_sha256"]
        or g["policy_final_sha256"] != bundle["policy_final"]["final_sha256"]
        or act["claim_id"] != claim["claim_id"]
        or act["guard_sha256"] != g["guard_sha256"]
        or ai["policy_id"] != p["record_id"]
        or ai["carrier_protocol_id"] != pi["carrier_protocol_id"]
        or ai["policy_event_sha256"] != p["event_sha256"]
        or ai["policy_final_sha256"] != bundle["policy_final"]["final_sha256"]
        or ai["fund_code"] != ai["decision"]["fund_code"]
        or ai["target_date"] != ai["decision"]["target_nav_date"]
        or not _instant(policy["frozen_at"])
        <= _instant(claim["recorded_at"])
        <= _instant(p["recorded_at"])
        <= _instant(bundle["policy_sync"]["observed_at"])
        <= _instant(g["activated_at"])
        <= _instant(act["observed_at"])
        < _instant(policy["start_at"])
        <= _instant(ai["decision"]["observed_at"])
        <= _instant(a["recorded_at"])
    ):
        raise ValueError("historical carrier or policy link mismatch")
    result = _record(bundle["execution"], {"action_id", "event_sha256", "arms"}, "payload_sha256")
    observed = _record(
        bundle["execution_observation"],
        {"action_id", "payload_sha256", "observed_at"},
        "observation_sha256",
    )
    complete = _record(
        bundle["execution_completion"],
        {"action_id", "observation_sha256", "completed_at"},
        "completion_sha256",
    )
    checked = _record(
        bundle["execution_completion_observation"],
        {"action_id", "completion_sha256", "observed_at"},
        "observation_sha256",
    )
    if (
        result["action_id"] != a["record_id"]
        or result["event_sha256"] != a["event_sha256"]
        or not isinstance(result["arms"], dict)
        or set(result["arms"]) != {"baseline", "candidate"}
        or observed["action_id"] != a["record_id"]
        or observed["payload_sha256"] != result["payload_sha256"]
        or complete["action_id"] != a["record_id"]
        or complete["observation_sha256"] != observed["observation_sha256"]
        or checked["action_id"] != a["record_id"]
        or checked["completion_sha256"] != complete["completion_sha256"]
        or not _instant(bundle["action_sync"]["observed_at"])
        <= _instant(observed["observed_at"])
        <= _instant(complete["completed_at"])
        <= _instant(checked["observed_at"])
        <= _instant(deadline)
    ):
        raise ValueError("historical execution link mismatch")
    return gi["executor_identity"]


def inspect_candidate_links(bundle):
    """返回候选链接检查；输出始终未知且不会授权执行或策略切换。"""
    result = {
        "status": "unknown",
        "scope": "caller_supplied_partial_links_only",
        "execution_authorized": False,
        "historical_trade_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "source_authentication": "unknown",
    }
    try:
        writer = _candidate_links(bundle)
        writer_id = directories._digest(writer)
        result.update(
            reason="unreviewed_writer_identity"
            if writer_id not in _REVIEWED_WRITERS
            else "full_historical_replay_unavailable",
            local_links="consistent_caller_supplied",
            writer_identity_sha256=writer_id,
        )
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        result.update(
            reason="historical_linkage_unavailable", local_links="unknown", detail=str(exc)
        )
    return result
