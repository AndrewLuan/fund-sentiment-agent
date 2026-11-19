# 功能概述：为新建自动比较协议保存事前清算条款交接计划和实际写后观察。
# 主要职责：create_plan 为新登记协议固定完整条款及协议回执；read_plan 校验
# 本地计划；observe_plan 在账户初始化之前按真实时间恢复缺失的计划观察。
# 代码库关系：由 provisional_comparison_defaults 在注册协议与初始化配对账户之间
# 调用，复用比较协议账本、受控账户计划和 liquidation terms 的规范化契约。
# 输入输出与副作用：写入独立 Ledger 事件与回执并同步；缺少计划的历史协议维持
# legacy。时序只提供本机记录，调用方须核验观察严格早于实际账户初始化计划。
# v1 计划保持原有身份及全仓条款；v2 计划额外固定版本与逐批清算的完整条款。

import uuid
from pathlib import Path

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_liquidation_terms as liquidation
from . import provisional_paired_control as control
from . import provisional_paired_lot_liquidation as lot_liquidation
from .paired_portfolio_protocol import _digest
from .paper import _instant

_EVENTS = "provisional_auto_liquidation_plans"
_RECEIPTS = "provisional_auto_liquidation_plan_receipts"
_SCHEMA = "provisional_auto_liquidation_plan_v1"
_SCHEMA_V2 = "provisional_auto_liquidation_plan_v2"


def plan_version(plan):
    """按原封不动的计划格式识别固定的清算版本。"""
    if plan["schema"] == _SCHEMA:
        return "v1"
    if plan["schema"] == _SCHEMA_V2 and plan["identity"].get("terms_version") == "v2":
        return "v2"
    raise ValueError("unsupported automatic liquidation plan version")


def _records(session, now):
    protocols, protocol_receipts = registry._records(session.ledger, now)
    events, ids = {}, {}
    for event in session.ledger._read(_EVENTS):
        try:
            identity = event["identity"]
            protocol = protocols[identity["protocol_id"]]
            receipt = protocol_receipts[protocol["event_id"]]
            version = plan_version(event)
            terms_model = (
                liquidation.LiquidationTerms
                if version == "v1"
                else lot_liquidation.LotLiquidationTerms
            )
            canonical = terms_model.model_validate(identity["terms"]).model_dump(mode="json")
            uuid.UUID(event["event_id"])
            if (
                set(event) != {"schema", "plan_id", "event_id", "identity", "recorded_at", "sha256"}
                or set(identity)
                != (
                    {
                        "protocol_id",
                        "protocol_event_id",
                        "protocol_event_sha256",
                        "protocol_receipt_sha256",
                        "terms",
                    }
                    | ({"terms_version"} if version == "v2" else set())
                )
                or not protocol["identity"]["policy"]["policy_name"].startswith("auto-comparison-")
                or identity["protocol_event_id"] != protocol["event_id"]
                or identity["protocol_event_sha256"] != protocol["event_sha256"]
                or identity["protocol_receipt_sha256"] != receipt["receipt_sha256"]
                or identity["terms"] != canonical
                or event["plan_id"] != _digest(identity)
                or event["sha256"] != _digest({k: v for k, v in event.items() if k != "sha256"})
                or identity["protocol_id"] in events
                or event["event_id"] in ids
                or not _instant(receipt["observed_at"])
                <= _instant(event["recorded_at"])
                < _instant(protocol["identity"]["policy"]["start_at"])
                or _instant(event["recorded_at"]) > now
            ):
                raise ValueError("automatic liquidation plan invalid")
            events[identity["protocol_id"]] = event
            ids[event["event_id"]] = event
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid automatic liquidation plan ledger") from exc
    observations = {}
    for row in session.ledger._read(_RECEIPTS):
        try:
            event = ids[row["event_id"]]
            protocol = protocols[event["identity"]["protocol_id"]]
            if (
                set(row) != {"event_id", "plan_id", "event_sha256", "observed_at", "sha256"}
                or row["plan_id"] != event["plan_id"]
                or row["event_sha256"] != event["sha256"]
                or row["sha256"] != _digest({k: v for k, v in row.items() if k != "sha256"})
                or row["event_id"] in observations
                or not _instant(event["recorded_at"])
                <= _instant(row["observed_at"])
                < _instant(protocol["identity"]["policy"]["start_at"])
                or _instant(row["observed_at"]) > now
            ):
                raise ValueError("automatic liquidation plan observation invalid")
            observations[row["event_id"]] = row
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid automatic liquidation plan receipt") from exc
    return protocols, events, observations


def read_plan(session, protocol_id):
    """读取已有计划；不存在时返回 None，损坏时显式报错。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        _, plans, observations = _records(session, _instant(session.clock()))
        plan = plans.get(protocol_id)
        if plan is None:
            check()
            return None
        control._sync(session.ledger, _EVENTS, check)
        receipt = observations.get(plan["event_id"])
        if receipt is not None:
            control._sync(session.ledger, _RECEIPTS, check)
        return {"plan": plan, "receipt": receipt}


def observe_plan(session, protocol_id):
    """账户初始化前补充已有计划的真实观察，不改变计划。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        protocols, plans, observations = _records(session, now)
        plan = plans.get(protocol_id)
        if plan is None:
            raise ValueError("automatic liquidation plan unavailable")
        prior = observations.get(plan["event_id"])
        control._sync(session.ledger, _EVENTS, check)
        if prior is not None:
            control._sync(session.ledger, _RECEIPTS, check)
            return {"plan": plan, "receipt": prior}
        control_plans, _, _ = control._records(session.ledger, now)
        path = Path(session.root) / "provisional-paired" / f"{protocol_id}.sqlite3"
        if (
            any(p["identity"]["protocol_id"] == protocol_id for p in control_plans.values())
            or path.exists()
            or path.is_symlink()
        ):
            raise ValueError("paired control already started before plan observation")
        observed = _instant(session.clock())
        if (
            not _instant(plan["recorded_at"])
            <= observed
            < _instant(protocols[protocol_id]["identity"]["policy"]["start_at"])
        ):
            raise ValueError("automatic liquidation plan observation must precede start")
        row = {
            "event_id": plan["event_id"],
            "plan_id": plan["plan_id"],
            "event_sha256": plan["sha256"],
            "observed_at": observed.isoformat(),
        }
        row["sha256"] = _digest(row)
        session.ledger._append(_RECEIPTS, row)
        control._sync(session.ledger, _RECEIPTS, check)
        return {"plan": plan, "receipt": row}


def create_plan(session, registered, *, version="v2"):
    """仅为本调用新登记的协议写计划，再记录实际观察。"""
    if registered.get("created") is not True:
        raise ValueError("new automatic comparison registration required")
    if version not in ("v1", "v2"):
        raise ValueError("unsupported automatic liquidation version")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        protocols, plans, _ = _records(session, now)
        protocol_id = registered["protocol_id"]
        event = protocols.get(protocol_id)
        if (
            event is None
            or event["event_sha256"] != registered["event_sha256"]
            or protocol_id in plans
        ):
            raise ValueError("new automatic comparison identity unavailable")
        protocol_receipt = registered["durability_receipt"]
        _, protocol_receipts = registry._records(session.ledger, now)
        if (
            not protocol_receipt
            or protocol_receipts.get(event["event_id"]) != protocol_receipt
            or event["identity"]["policy"] != registered["protocol"]
            or not event["identity"]["policy"]["policy_name"].startswith("auto-comparison-")
        ):
            raise ValueError("new automatic comparison observation unavailable")
        control_plans, _, _ = control._records(session.ledger, now)
        path = Path(session.root) / "provisional-paired" / f"{protocol_id}.sqlite3"
        if (
            any(p["identity"]["protocol_id"] == protocol_id for p in control_plans.values())
            or path.exists()
            or path.is_symlink()
        ):
            raise ValueError("paired control already started before liquidation plan")
        identity = {
            "protocol_id": protocol_id,
            "protocol_event_id": event["event_id"],
            "protocol_event_sha256": event["event_sha256"],
            "protocol_receipt_sha256": protocol_receipt["receipt_sha256"],
            "terms": (
                liquidation.LiquidationTerms()
                if version == "v1"
                else lot_liquidation.LotLiquidationTerms()
            ).model_dump(mode="json"),
        }
        if version == "v2":
            identity["terms_version"] = "v2"
        recorded = _instant(session.clock())
        if (
            not _instant(protocol_receipt["observed_at"])
            <= recorded
            < _instant(event["identity"]["policy"]["start_at"])
        ):
            raise ValueError("automatic liquidation plan must precede start")
        plan = {
            "schema": _SCHEMA if version == "v1" else _SCHEMA_V2,
            "plan_id": _digest(identity),
            "event_id": uuid.uuid4().hex,
            "identity": identity,
            "recorded_at": recorded.isoformat(),
        }
        plan["sha256"] = _digest(plan)
        session.ledger._append(_EVENTS, plan)
        control._sync(session.ledger, _EVENTS, check)
        return observe_plan(session, protocol_id)
