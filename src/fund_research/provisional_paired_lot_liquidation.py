# 功能概述：为未来受控配对协议登记独立的 FIFO 逐批清算条款，并在到期后逐批申请模拟赎回。
# 主要职责：register_lot_terms 和 read_lot_terms 固定并核验开始前的条款及真实回执；
# liquidate_lots 按基金、账户和买入批次建立幂等订单及证明，前一批到账后推进下一批。
# 代码库关系：复用 provisional_liquidation_terms 的协议/控制绑定核验、PaperStore v1
# 的提交与 FIFO 结算、paired_refresh 的共同净值及 ledger_net_audit 的持仓一致性检查。
# 输入输出与副作用：写入独立条款账本和配对 SQLite 表；每次最多为每基金每臂提交
# 一批，订单与证明同事务提交。每笔净值和费用按各自实际成交及确认日计算。
# 显式赎回状态字典缺项按未知处理，None 沿用冻结规则的模拟假设。
# 旧版清算条款和订单保持原状；同一协议出现两种条款时拒绝处理，不调用真实交易。

import json
import uuid
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from . import ledger_net_audit
from . import paired_portfolio_protocol as directories
from . import provisional_liquidation_terms as legacy
from . import provisional_paired_control as control
from . import provisional_paired_refresh as refresh
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from .paired_portfolio_protocol import _digest
from .paper import FundRules, PaperStore, _instant, _offset

_EVENTS = "provisional_paired_lot_liquidation_terms"
_RECEIPTS = "provisional_paired_lot_liquidation_term_receipts"
_V2_DONE = "generic_paired_lot_terms_completions"
_V2_OBS = "generic_paired_lot_terms_completion_observations"
_V2_UNCERTAIN = "generic_paired_lot_terms_uncertainties"
_TABLE = "paired_lot_liquidation_orders"
_SCHEMA = "provisional_paired_lot_liquidation_terms_v1"
_ORDER_SCHEMA = "provisional_paired_lot_liquidation_order_v1"


class LotLiquidationTerms(BaseModel):
    """冻结逐批顺序及实际净值、费率、到账的独立契约。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["provisional_paired_lot_liquidation_terms_v1"] = _SCHEMA
    trigger: Literal["after_end_date"] = "after_end_date"
    position_scope: Literal["all_lots_per_fund_and_arm"] = "all_lots_per_fund_and_arm"
    order_policy: Literal["oldest_remaining_fifo_lot_one_order"] = (
        "oldest_remaining_fifo_lot_one_order"
    )
    next_order: Literal["after_previous_order_paid"] = "after_previous_order_paid"
    execution_date: Literal["next_open_session_after_actual_submission"] = (
        "next_open_session_after_actual_submission"
    )
    valuation: Literal["each_order_execution_date_nav"] = "each_order_execution_date_nav"
    fee_holding_period: Literal["sale_confirmation_minus_buy_confirmation"] = (
        "sale_confirmation_minus_buy_confirmation"
    )
    pending_buys: Literal["wait_for_confirmation_and_availability"] = (
        "wait_for_confirmation_and_availability"
    )
    blocked_redemptions: Literal["wait_and_report"] = "wait_and_report"
    calendar_and_fees: Literal["frozen_protocol_fund_rules"] = "frozen_protocol_fund_rules"
    terminal_evaluation: Literal["separate_from_original_window"] = "separate_from_original_window"


def _records(session, protocols, protocol_receipts, now):
    events, by_event = {}, {}
    for event in session.ledger._read(_EVENTS):
        try:
            identity = event["identity"]
            protocol = protocols[identity["protocol_id"]]
            receipt = protocol_receipts[protocol["event_id"]]
            uuid.UUID(event["event_id"])
            if (
                set(event)
                != {"schema", "event_id", "terms_id", "identity", "recorded_at", "sha256"}
                or set(identity)
                != {
                    "protocol_id",
                    "protocol_event_id",
                    "protocol_event_sha256",
                    "protocol_receipt_sha256",
                    "binding_sha256",
                    "terms",
                }
                or event["schema"] != _SCHEMA
                or LotLiquidationTerms.model_validate(identity["terms"]).model_dump(mode="json")
                != identity["terms"]
                or identity["protocol_event_id"] != protocol["event_id"]
                or identity["protocol_event_sha256"] != protocol["event_sha256"]
                or identity["protocol_receipt_sha256"] != receipt["receipt_sha256"]
                or not isinstance(identity["binding_sha256"], str)
                or len(identity["binding_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in identity["binding_sha256"])
                or event["terms_id"] != _digest(identity)
                or event["sha256"] != _digest({k: v for k, v in event.items() if k != "sha256"})
                or identity["protocol_id"] in events
                or event["event_id"] in by_event
                or not _instant(receipt["observed_at"])
                <= _instant(event["recorded_at"])
                < _instant(protocol["identity"]["policy"]["start_at"])
                or _instant(event["recorded_at"]) > now
                or (
                    "_generic_post_sync" in protocol
                    and not _instant(protocol["_generic_post_sync"]["observed_at"])
                    < _instant(event["recorded_at"])
                )
            ):
                raise ValueError("invalid lot terms")
            events[identity["protocol_id"]] = event
            by_event[event["event_id"]] = event
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid lot liquidation terms ledger") from exc
    receipts, receipt_ids = {}, set()
    for receipt in session.ledger._read(_RECEIPTS):
        try:
            event = by_event[receipt["event_id"]]
            protocol_id = event["identity"]["protocol_id"]
            uuid.UUID(receipt["receipt_id"])
            if (
                set(receipt)
                != {"receipt_id", "event_id", "terms_id", "event_sha256", "observed_at", "sha256"}
                or receipt["terms_id"] != event["terms_id"]
                or receipt["event_sha256"] != event["sha256"]
                or receipt["sha256"] != _digest({k: v for k, v in receipt.items() if k != "sha256"})
                or protocol_id in receipts
                or receipt["receipt_id"] in receipt_ids
                or not _instant(event["recorded_at"])
                <= _instant(receipt["observed_at"])
                < _instant(protocols[protocol_id]["identity"]["policy"]["start_at"])
                or _instant(receipt["observed_at"]) > now
            ):
                raise ValueError("invalid lot terms receipt")
            receipts[protocol_id] = receipt
            receipt_ids.add(receipt["receipt_id"])
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid lot liquidation terms receipt") from exc
    return events, receipts


def local_lot_terms_boundary():
    """说明条款最终本机写入与先前失败不可独立认证。"""
    return {
        "lot_terms_completion_durability_authentication": "unknown",
        "lot_terms_prior_failure_resolution": "unknown",
    }


def _observation_boundary(protocol):
    return local_lot_terms_boundary() if "_generic_post_sync" in protocol else {}


def _generic_complete(session, protocol, event, receipt, now):
    """检查 v2 条款的写后观察；不为中断的历史记录补造观察。"""
    if "_generic_post_sync" not in protocol:
        return True
    if receipt is None:
        return False
    rows = [r for r in session.ledger._read(_V2_DONE) if r.get("terms_id") == event["terms_id"]]
    observations = [
        r for r in session.ledger._read(_V2_OBS) if r.get("terms_id") == event["terms_id"]
    ]
    uncertain = [
        r for r in session.ledger._read(_V2_UNCERTAIN) if r.get("terms_id") == event["terms_id"]
    ]
    if len(rows) != 1 or len(observations) != 1 or uncertain:
        return False
    done, obs = rows[0], observations[0]
    try:
        return (
            set(done) == {"terms_id", "receipt_sha256", "carrier_sha256", "observed_at", "sha256"}
            and set(obs) == {"terms_id", "completion_sha256", "observed_at", "sha256"}
            and done["receipt_sha256"] == receipt["sha256"]
            and done["carrier_sha256"] == protocol["_generic_post_sync"]["sha256"]
            and obs["completion_sha256"] == done["sha256"]
            and all(
                r["sha256"] == _digest({k: v for k, v in r.items() if k != "sha256"})
                for r in (done, obs)
            )
            and _instant(receipt["observed_at"])
            <= _instant(done["observed_at"])
            <= _instant(obs["observed_at"])
            < _instant(protocol["identity"]["policy"]["start_at"])
            and _instant(obs["observed_at"]) <= now
        )
    except (KeyError, TypeError, ValueError):
        return False


def _mark_uncertain(session, event, check):
    try:
        row = {"terms_id": event["terms_id"], "observed_at": _instant(session.clock()).isoformat()}
        row["sha256"] = _digest(row)
        session.ledger._append(_V2_UNCERTAIN, row)
        control._sync(session.ledger, _V2_UNCERTAIN, check)
    except (OSError, ValueError):
        pass


def _legacy_absent(session, protocol_id, protocols, receipts, now):
    old, _ = legacy._records(session.ledger, protocols, receipts, now)
    if protocol_id in old:
        raise ValueError("legacy liquidation terms already exist")


def register_lot_terms(session, protocol_id, content=None):
    """事前登记条款，未完成回执可在开始前按实际时间恢复。"""
    content = LotLiquidationTerms.model_validate({} if content is None else content).model_dump(
        mode="json"
    )
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        protocol, protocols, protocol_receipts = legacy._protocol(session, protocol_id, now)
        _legacy_absent(session, protocol_id, protocols, protocol_receipts, now)
        legacy._require_auto_plan(session, protocol_id, "v2", content, now, check)
        events, receipts = _records(session, protocols, protocol_receipts, now)
        event, receipt = events.get(protocol_id), receipts.get(protocol_id)
        if event and event["identity"]["terms"] != content:
            raise ValueError("lot liquidation terms already fixed")
        path = session.root / "provisional-paired" / f"{protocol_id}.sqlite3"
        with (
            cases._reserve_account(session) as reserved,
            refresh._database(path, session.clock) as (db, _, check_pair),
        ):
            db.execute("PRAGMA query_only = ON")
            binding = legacy._binding(session, protocol_id, event, reserved, db, path)
            if receipt:
                if not _generic_complete(session, protocol, event, receipt, now):
                    return {
                        "status": "unknown",
                        "event": event,
                        "receipt": receipt,
                        "created": False,
                        **_observation_boundary(protocol),
                    }
                control._sync(session.ledger, _EVENTS, check)
                control._sync(session.ledger, _RECEIPTS, check)
                check_pair()
                return {
                    "status": "ready",
                    "event": event,
                    "receipt": receipt,
                    "created": False,
                    **_observation_boundary(protocol),
                }
            if binding["status"] != "ready" or binding["current_model_status"] != (
                "not_applicable" if "_generic_post_sync" in protocol else "available"
            ):
                raise ValueError("comparison dependencies unavailable for lot terms")
            recorded = _instant(session.clock())
            if recorded >= _instant(protocol["identity"]["policy"]["start_at"]):
                raise ValueError("lot terms must be observed before comparison start")
            created = event is None
            if event is None:
                identity = {
                    "protocol_id": protocol_id,
                    "protocol_event_id": protocol["event_id"],
                    "protocol_event_sha256": protocol["event_sha256"],
                    "protocol_receipt_sha256": protocol_receipts[protocol["event_id"]][
                        "receipt_sha256"
                    ],
                    "binding_sha256": binding["binding"]["sha256"],
                    "terms": content,
                }
                event = {
                    "schema": _SCHEMA,
                    "event_id": uuid.uuid4().hex,
                    "terms_id": _digest(identity),
                    "identity": identity,
                    "recorded_at": recorded.isoformat(),
                }
                event["sha256"] = _digest(event)
                session.ledger._append(_EVENTS, event)
            control._sync(session.ledger, _EVENTS, check)
            current = legacy._binding(session, protocol_id, event, reserved, db, path)
            if current["status"] != "ready" or current["current_model_status"] != (
                "not_applicable" if "_generic_post_sync" in protocol else "available"
            ):
                raise ValueError("comparison dependencies changed during lot terms registration")
            observed = _instant(session.clock())
            final_protocol, final_protocols, final_protocol_receipts = legacy._protocol(
                session, protocol_id, observed
            )
            if final_protocol != protocol:
                raise ValueError("comparison protocol changed during lot terms registration")
            _legacy_absent(session, protocol_id, final_protocols, final_protocol_receipts, observed)
            legacy._require_auto_plan(session, protocol_id, "v2", content, observed, check)
            if (
                not _instant(event["recorded_at"])
                <= observed
                < _instant(protocol["identity"]["policy"]["start_at"])
            ):
                raise ValueError("lot terms must be observed before comparison start")
            receipt = {
                "receipt_id": uuid.uuid4().hex,
                "event_id": event["event_id"],
                "terms_id": event["terms_id"],
                "event_sha256": event["sha256"],
                "observed_at": observed.isoformat(),
            }
            receipt["sha256"] = _digest(receipt)
            if "_generic_post_sync" not in protocol:
                session.ledger._append(_RECEIPTS, receipt)
                control._sync(session.ledger, _RECEIPTS, check)
            else:
                try:
                    session.ledger._append(_RECEIPTS, receipt)
                    control._sync(session.ledger, _RECEIPTS, check)
                    after = _instant(session.clock())
                    final, _, _ = legacy._protocol(session, protocol_id, after)
                    current = legacy._binding(session, protocol_id, event, reserved, db, path)
                    if (
                        final != protocol
                        or current["status"] != "ready"
                        or after >= _instant(protocol["identity"]["policy"]["start_at"])
                    ):
                        raise ValueError("lot terms completion dependency or deadline changed")
                    done = {
                        "terms_id": event["terms_id"],
                        "receipt_sha256": receipt["sha256"],
                        "carrier_sha256": protocol["_generic_post_sync"]["sha256"],
                        "observed_at": after.isoformat(),
                    }
                    done["sha256"] = _digest(done)
                    session.ledger._append(_V2_DONE, done)
                    control._sync(session.ledger, _V2_DONE, check)
                    after = _instant(session.clock())
                    final, _, _ = legacy._protocol(session, protocol_id, after)
                    current = legacy._binding(session, protocol_id, event, reserved, db, path)
                    if (
                        final != protocol
                        or current["status"] != "ready"
                        or after >= _instant(protocol["identity"]["policy"]["start_at"])
                    ):
                        raise ValueError("lot terms observation dependency or deadline changed")
                    obs = {
                        "terms_id": event["terms_id"],
                        "completion_sha256": done["sha256"],
                        "observed_at": after.isoformat(),
                    }
                    obs["sha256"] = _digest(obs)
                    session.ledger._append(_V2_OBS, obs)
                    control._sync(session.ledger, _V2_OBS, check)
                    after = _instant(session.clock())
                    final, _, _ = legacy._protocol(session, protocol_id, after)
                    current = legacy._binding(session, protocol_id, event, reserved, db, path)
                    if (
                        final != protocol
                        or current["status"] != "ready"
                        or after >= _instant(protocol["identity"]["policy"]["start_at"])
                    ):
                        raise ValueError("lot terms final sync dependency or deadline changed")
                except (OSError, ValueError, KeyError):
                    _mark_uncertain(session, event, check)
                    raise
            check_pair()
            check()
            return {
                "status": "ready",
                "event": event,
                "receipt": receipt,
                "created": created,
                **_observation_boundary(protocol),
            }


def read_lot_terms(session, protocol_id):
    """读取条款并重验协议和实际绑定。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        protocol, protocols, protocol_receipts = legacy._protocol(session, protocol_id, now)
        events, receipts = _records(session, protocols, protocol_receipts, now)
        event = events.get(protocol_id)
        if event is None:
            return {
                "status": "unregistered",
                "protocol_id": protocol_id,
                **_observation_boundary(protocol),
            }
        path = session.root / "provisional-paired" / f"{protocol_id}.sqlite3"
        with (
            cases._reserve_account(session) as reserved,
            refresh._database(path, session.clock) as (db, _, check_pair),
        ):
            db.execute("PRAGMA query_only = ON")
            legacy._binding(session, protocol_id, event, reserved, db, path)
            control._sync(session.ledger, _EVENTS, check)
            receipt = receipts.get(protocol_id)
            if receipt:
                control._sync(session.ledger, _RECEIPTS, check)
            check_pair()
            check()
            return {
                "status": (
                    "ready"
                    if _generic_complete(session, protocol, event, receipt, now)
                    else "unknown"
                )
                if receipt
                else "receipt_missing",
                "event": event,
                "receipt": receipt,
                **_observation_boundary(protocol),
            }


def _table(db):
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {_TABLE} (request_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    columns = db.execute(f"PRAGMA table_info({_TABLE})").fetchall()
    if [(row[1], row[2], row[5]) for row in columns] != [
        ("request_id", "TEXT", 1),
        ("payload", "TEXT", 0),
    ]:
        raise ValueError("lot liquidation proof schema invalid")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (_TABLE,)
    ).fetchone():
        raise ValueError("lot liquidation proof triggers rejected")


def _request_id(protocol_id, terms_id, code, arm, lot_id):
    return "liquidation-lot:" + _digest([protocol_id, terms_id, code, arm, lot_id])


def _check_protocol_fund(state, code, frozen_rules):
    """核对原订单规则及批次顺序；时间相等无法证明订单先后。"""
    orders = [order for order in state["orders"] if order["fund_code"] == code]
    for order in orders:
        if order["rules"] != frozen_rules:
            raise ValueError("historical order rules differ from frozen protocol")
    for previous, following in zip(orders, orders[1:]):
        if previous["side"] == "buy" and previous["status"] == "confirmed":
            observed = previous["confirmed_recorded_at"]
        elif previous["side"] == "sell" and previous["status"] == "paid":
            observed = previous["paid_recorded_at"]
        else:
            raise ValueError("previous order settlement timing unavailable")
        if _instant(observed) >= _instant(following["submitted_at"]):
            raise ValueError("previous order settlement must precede next submission")
    confirmed_buys = [
        order["order_id"]
        for order in orders
        if order["side"] == "buy" and order["status"] == "confirmed"
    ]
    lot_order = [lot.get("buy_order_id") for lot in state["lots"] if lot["fund_code"] == code]
    if lot_order != confirmed_buys:
        raise ValueError("lot order does not match confirmed buy order chronology")


def _proofs(db, view, protocol_id, event, receipt, now):
    """核对所有批次与订单、请求及上一笔证明的顺序关系。"""
    policy = view["identity"]["protocol"]
    states = {state["policy"]["arm"]: state for state in view["accounts"].values()}
    indexed = {}
    for request_id, raw in db.execute(f"SELECT request_id, payload FROM {_TABLE}"):
        try:
            item = paired._read_json(raw)
            ident = item["identity"]
            arm, code, lot_id = ident["arm"], ident["fund_code"], ident["buy_order_id"]
            state = states[arm]
            order = next(o for o in state["orders"] if o["order_id"] == item["order_id"])
            request = db.execute(
                "SELECT payload, order_id FROM requests WHERE account=? AND request=?",
                (state["account_id"], request_id),
            ).fetchone()
            rules = FundRules.model_validate(policy["funds"][code]["rules"])
            submitted = _instant(item["submitted_at"])
            lot = next(lot for lot in state["lots"] if lot.get("buy_order_id") == lot_id)
            if (
                set(item) != {"schema", "identity", "order_id", "submitted_at", "payload_sha256"}
                or set(ident)
                != {
                    "protocol_id",
                    "protocol_event_sha256",
                    "terms_id",
                    "terms_event_sha256",
                    "terms_receipt_sha256",
                    "store_identity_sha256",
                    "fund_code",
                    "arm",
                    "account_id",
                    "request_id",
                    "execution_date",
                    "units",
                    "rules_sha256",
                    "buy_order_id",
                    "previous_request_id",
                }
                or item["schema"] != _ORDER_SCHEMA
                or item["payload_sha256"]
                != _digest({k: v for k, v in item.items() if k != "payload_sha256"})
                or ident["protocol_id"] != protocol_id
                or ident["protocol_event_sha256"] != event["identity"]["protocol_event_sha256"]
                or ident["terms_id"] != event["terms_id"]
                or ident["terms_event_sha256"] != event["sha256"]
                or ident["terms_receipt_sha256"] != receipt["sha256"]
                or ident["store_identity_sha256"] != view["identity_sha256"]
                or ident["account_id"] != state["account_id"]
                or ident["request_id"] != request_id
                or request_id != _request_id(protocol_id, event["terms_id"], code, arm, lot_id)
                or ident["rules_sha256"] != _digest(policy["funds"][code]["rules"])
                or order["fund_code"] != code
                or order["side"] != "sell"
                or order["status"] not in {"pending", "executed", "awaiting_payment", "paid"}
                or order["prediction_id"] is not None
                or order["units"] != ident["units"]
                or order["execution_date"] != ident["execution_date"]
                or order["rules"] != policy["funds"][code]["rules"]
                or _instant(order["submitted_at"]) != submitted
                or submitted > now
                or submitted.astimezone(ZoneInfo(policy["timezone"])).date()
                <= date.fromisoformat(policy["end_date"])
                or date.fromisoformat(ident["execution_date"])
                != _offset(submitted.astimezone(ZoneInfo(policy["timezone"])).date(), 1, rules)
                or request is None
                or request[1] != order["order_id"]
                or Decimal(ident["units"]) <= 0
            ):
                raise ValueError("lot order proof mismatch")
            if order["status"] == "pending":
                if Decimal(lot["units"]) != Decimal(ident["units"]):
                    raise ValueError("pending lot quantity changed")
            else:
                allocations = order["allocations"]
                if (
                    len(allocations) != 1
                    or allocations[0]["buy_order_id"] != lot_id
                    or Decimal(allocations[0]["units_exact"]) != Decimal(ident["units"])
                    or Decimal(lot["units"]) != 0
                ):
                    raise ValueError("lot liquidation FIFO allocation mismatch")
            indexed[request_id] = {"proof": item, "order": order}
        except (
            KeyError,
            ValueError,
            TypeError,
            ArithmeticError,
            StopIteration,
            AttributeError,
        ) as exc:
            raise ValueError("invalid lot liquidation order proof") from exc
    known = {(item["proof"]["identity"]["account_id"], key) for key, item in indexed.items()}
    requests = set(
        db.execute("SELECT account, request FROM requests WHERE request LIKE 'liquidation-lot:%'")
    )
    if requests != known:
        raise ValueError("lot liquidation order proof missing or ambiguous")
    groups = {}
    for item in indexed.values():
        ident = item["proof"]["identity"]
        groups.setdefault((ident["fund_code"], ident["arm"]), []).append(item)
    for group in groups.values():
        group.sort(key=lambda item: _instant(item["proof"]["submitted_at"]))
        previous = None
        for item in group:
            if item["proof"]["identity"]["previous_request_id"] != previous:
                raise ValueError("lot liquidation proof sequence invalid")
            if previous:
                prior = indexed[previous]["order"]
                if prior["status"] != "paid" or _instant(prior["paid_recorded_at"]) >= _instant(
                    item["proof"]["submitted_at"]
                ):
                    raise ValueError("previous lot payment not observed")
            previous = item["proof"]["identity"]["request_id"]
    return groups


def liquidate_lots(session, path, *, protocol_id, redemption_status=None):
    """到期后每基金每臂最多申请一笔 FIFO 批次；到账后调用可推进下一批。"""
    statuses = {} if redemption_status is None else redemption_status
    if not isinstance(statuses, dict) or any(
        not isinstance(k, str) or v not in ("open", "closed", "unknown")
        for k, v in statuses.items()
    ):
        raise ValueError("invalid redemption status")
    path = Path(path)
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        protocol, protocols, protocol_receipts = legacy._protocol(session, protocol_id, now)
        _legacy_absent(session, protocol_id, protocols, protocol_receipts, now)
        events, receipts = _records(session, protocols, protocol_receipts, now)
        event, receipt = events.get(protocol_id), receipts.get(protocol_id)
        if (
            event is None
            or receipt is None
            or not _generic_complete(session, protocol, event, receipt, now)
        ):
            raise ValueError("lot liquidation terms unavailable")
        legacy._require_auto_plan(
            session, protocol_id, "v2", event["identity"]["terms"], now, check
        )
        policy = protocol["identity"]["policy"]
        if set(statuses) - set(policy["funds"]):
            raise ValueError("redemption status fund outside protocol")
        local_day = now.astimezone(ZoneInfo(policy["timezone"])).date()
        if local_day <= date.fromisoformat(policy["end_date"]):
            raise ValueError("lot liquidation window has not started")
        control._sync(session.ledger, _EVENTS, check)
        control._sync(session.ledger, _RECEIPTS, check)
        with (
            cases._reserve_account(session) as reserved,
            refresh._database(path, session.clock) as (db, view, check_pair),
        ):
            if refresh._protocol(session, view, now) != protocol_id:
                raise ValueError("lot liquidation protocol and store mismatch")
            legacy._binding(session, protocol_id, event, reserved, db, path)
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='paired_liquidation_orders'"
            ).fetchone():
                if db.execute("SELECT 1 FROM paired_liquidation_orders LIMIT 1").fetchone():
                    raise ValueError("legacy liquidation orders already exist")
            _table(db)
            existing = _proofs(db, view, protocol_id, event, receipt, now)
            store = object.__new__(PaperStore)
            store.path, store.clock = str(path), session.clock
            states = {state["policy"]["arm"]: state for state in view["accounts"].values()}
            result, created = {}, 0
            for code in sorted(policy["funds"]):
                result[code] = {}
                rules = FundRules.model_validate(policy["funds"][code]["rules"])
                for arm in ("baseline", "candidate"):
                    state = states[arm]
                    _check_protocol_fund(state, code, policy["funds"][code]["rules"])
                    ledger_net_audit._check_fund(state, code, now)
                    old = existing.get((code, arm), [])
                    if old and old[-1]["order"]["status"] != "paid":
                        result[code][arm] = {
                            "status": "pending",
                            "reason": "previous_lot_unpaid",
                            **old[-1],
                        }
                        continue
                    orders = [order for order in state["orders"] if order["fund_code"] == code]
                    if any(order["status"] not in ("confirmed", "paid") for order in orders):
                        result[code][arm] = {"status": "pending", "reason": "existing_order"}
                        continue
                    lots = []
                    for lot in state["lots"]:
                        if lot["fund_code"] != code:
                            continue
                        try:
                            units = Decimal(str(lot["units"]))
                            if not units.is_finite() or units < 0:
                                raise ValueError("invalid lot units")
                        except (InvalidOperation, TypeError) as exc:
                            raise ValueError("invalid lot units") from exc
                        if units:
                            lots.append((lot, units))
                    if not lots:
                        result[code][arm] = {
                            "status": "no_position" if not old else "completed",
                            "orders": old,
                        }
                        continue
                    lot, units = lots[0]
                    lot_id = lot.get("buy_order_id")
                    if not isinstance(lot_id, str) or not lot_id:
                        raise ValueError("lot buy order identity unavailable")
                    if any(item["proof"]["identity"]["buy_order_id"] == lot_id for item in old):
                        raise ValueError("settled liquidation lot still has units")
                    if (
                        date.fromisoformat(lot.get("available_date", lot["confirm_date"]))
                        > local_day
                    ):
                        result[code][arm] = {
                            "status": "pending",
                            "reason": "oldest_lot_unavailable",
                        }
                        continue
                    declared = (
                        statuses.get(code, "unknown") if redemption_status is not None else None
                    )
                    if not rules.redemption_allowed or declared in ("closed", "unknown"):
                        result[code][arm] = {
                            "status": "pending",
                            "reason": "redemption_unavailable",
                        }
                        continue
                    execution = _offset(local_day, 1, rules)
                    request_id = _request_id(protocol_id, event["terms_id"], code, arm, lot_id)
                    order = store._submit_order_tx(
                        db,
                        state["account_id"],
                        request_id,
                        code,
                        "sell",
                        execution,
                        policy["funds"][code]["rules"],
                        units=str(units),
                        prediction_id=None,
                    )
                    identity = {
                        "protocol_id": protocol_id,
                        "protocol_event_sha256": protocol["event_sha256"],
                        "terms_id": event["terms_id"],
                        "terms_event_sha256": event["sha256"],
                        "terms_receipt_sha256": receipt["sha256"],
                        "store_identity_sha256": view["identity_sha256"],
                        "fund_code": code,
                        "arm": arm,
                        "account_id": state["account_id"],
                        "request_id": request_id,
                        "execution_date": execution.isoformat(),
                        "units": str(units),
                        "rules_sha256": _digest(policy["funds"][code]["rules"]),
                        "buy_order_id": lot_id,
                        "previous_request_id": old[-1]["proof"]["identity"]["request_id"]
                        if old
                        else None,
                    }
                    proof = {
                        "schema": _ORDER_SCHEMA,
                        "identity": identity,
                        "order_id": order["order_id"],
                        "submitted_at": order["submitted_at"],
                    }
                    proof["payload_sha256"] = _digest(proof)
                    db.execute(
                        f"INSERT INTO {_TABLE} VALUES (?,?)",
                        (request_id, json.dumps(proof, sort_keys=True)),
                    )
                    result[code][arm] = {
                        "status": "pending",
                        "reason": "order_submitted",
                        "proof": proof,
                        "order": order,
                    }
                    created += 1
            final_now = _instant(session.clock())
            final_protocol, final_protocols, final_protocol_receipts = legacy._protocol(
                session, protocol_id, final_now
            )
            _legacy_absent(
                session, protocol_id, final_protocols, final_protocol_receipts, final_now
            )
            final_events, final_receipts = _records(
                session, final_protocols, final_protocol_receipts, final_now
            )
            if final_protocol != protocol or final_events != events or final_receipts != receipts:
                raise ValueError("lot liquidation dependencies changed during submission")
            legacy._require_auto_plan(
                session, protocol_id, "v2", event["identity"]["terms"], final_now, check
            )
            legacy._binding(session, protocol_id, event, reserved, db, path)
            updated = paired._inspect_db(db, now=final_now)
            for state in updated["accounts"].values():
                for code in policy["funds"]:
                    _check_protocol_fund(state, code, policy["funds"][code]["rules"])
            _proofs(db, updated, protocol_id, event, receipt, final_now)
            check()
            check_pair()
            db.commit()
            check_pair()
            paired._sync_file_and_directory(path)
            return {
                "schema": "provisional_paired_lot_liquidation_v1",
                "protocol_id": protocol_id,
                "terms_id": event["terms_id"],
                "created_orders": created,
                "observed_at": final_now.isoformat(),
                "funds": result,
                "redemption_status_basis": "caller_supplied_or_frozen_simulation_rules",
                **_observation_boundary(protocol),
            }
