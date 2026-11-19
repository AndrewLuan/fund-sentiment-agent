# 功能概述：在事前清算条款生效后，为受控配对账户提交到期赎回订单。
# 主要职责：liquidate_paired 检查协议、条款回执和账户绑定，按基金及臂等待既有
# 订单和可赎回份额，在同一事务内保存清算证明与模拟卖单；_proofs 核验历史证明。
# 多批份额按足够精度合计，并预演现有 28 位 FIFO 份额运算；存在舍入则保留待处理，
# 已到账订单仍有份额时报告残余持仓。旧订单及其 FIFO 金额和费用口径保持不变。
# 代码库关系：复用 provisional_liquidation_terms、受控绑定、配对数据库事务、
# PaperStore 订单及基金日历；后续成交、确认、到账由 provisional_paired_refresh 推进。
# 输入输出与副作用：接收 LiveSession 和已有配对库；仅在条款窗口结束后创建模拟
# 卖单，不生成预测或建议。未确认、未解锁、暂停赎回和缺价保持待处理；实际渠道
# 的暂停状态需调用方提供或另行核验；显式状态字典缺项按未知处理，None 使用
# 冻结基金规则的模拟假设。

import json
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from . import provisional_liquidation_terms as terms
from . import provisional_paired_control as control
from . import provisional_paired_refresh as refresh
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from .paired_portfolio_protocol import _digest
from .paper import ALLOCATION_CONTEXT, FundRules, PaperStore, _instant, _offset

_TABLE = "paired_liquidation_orders"
_SCHEMA = "provisional_paired_liquidation_order_v1"


def _table(db):
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {_TABLE} (request_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    columns = db.execute(f"PRAGMA table_info({_TABLE})").fetchall()
    if [(r[1], r[2], r[5]) for r in columns] != [
        ("request_id", "TEXT", 1),
        ("payload", "TEXT", 0),
    ]:
        raise ValueError("liquidation proof schema invalid")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (_TABLE,)
    ).fetchone():
        raise ValueError("liquidation proof triggers rejected")


def _request_id(protocol_id, terms_id, fund_code, arm):
    return "liquidation:" + _digest([protocol_id, terms_id, fund_code, arm])


def _proofs(db, view, protocol_id, event, receipt, now):
    """检查订单与可持久化的独立清算证明，返回按基金和臂索引的记录。"""
    policy = view["identity"]["protocol"]
    states = {value["policy"]["arm"]: value for value in view["accounts"].values()}
    result = {}
    for request_id, raw in db.execute(f"SELECT request_id, payload FROM {_TABLE}"):
        try:
            item = paired._read_json(raw)
            identity = item["identity"]
            arm, code = identity["arm"], identity["fund_code"]
            state = states[arm]
            key = (code, arm)
            order = next(o for o in state["orders"] if o["order_id"] == item["order_id"])
            request = db.execute(
                "SELECT payload, order_id FROM requests WHERE account=? AND request=?",
                (state["account_id"], request_id),
            ).fetchone()
            submitted = _instant(item["submitted_at"])
            rules = FundRules.model_validate(policy["funds"][code]["rules"])
            if (
                set(item) != {"schema", "identity", "order_id", "submitted_at", "payload_sha256"}
                or set(identity)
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
                }
                or item["schema"] != _SCHEMA
                or item["payload_sha256"]
                != _digest({k: v for k, v in item.items() if k != "payload_sha256"})
                or identity["protocol_id"] != protocol_id
                or identity["protocol_event_sha256"] != event["identity"]["protocol_event_sha256"]
                or identity["terms_id"] != event["terms_id"]
                or identity["terms_event_sha256"] != event["sha256"]
                or identity["terms_receipt_sha256"] != receipt["sha256"]
                or identity["store_identity_sha256"] != view["identity_sha256"]
                or identity["account_id"] != state["account_id"]
                or identity["request_id"] != request_id
                or request_id != _request_id(protocol_id, event["terms_id"], code, arm)
                or key in result
                or identity["rules_sha256"] != _digest(policy["funds"][code]["rules"])
                or order["fund_code"] != code
                or order["side"] != "sell"
                or order["status"] not in {"pending", "executed", "awaiting_payment", "paid"}
                or order["prediction_id"] is not None
                or order["units"] != identity["units"]
                or order["execution_date"] != identity["execution_date"]
                or order["rules"] != policy["funds"][code]["rules"]
                or _instant(order["submitted_at"]) != submitted
                or submitted > now
                or submitted.astimezone(ZoneInfo(policy["timezone"])).date()
                <= date.fromisoformat(policy["end_date"])
                or date.fromisoformat(identity["execution_date"])
                != _offset(submitted.astimezone(ZoneInfo(policy["timezone"])).date(), 1, rules)
                or request is None
                or request[1] != order["order_id"]
                or json.loads(request[0])["prediction_id"] is not None
            ):
                raise ValueError("liquidation order proof mismatch")
            result[key] = {"proof": item, "order": order}
        except (KeyError, ValueError, TypeError, StopIteration, AttributeError) as exc:
            raise ValueError("invalid liquidation order proof") from exc
    known = {
        (item["proof"]["identity"]["account_id"], item["proof"]["identity"]["request_id"])
        for item in result.values()
    }
    requests = set(
        db.execute("SELECT account, request FROM requests WHERE request LIKE 'liquidation:%'")
    )
    if requests != known:
        raise ValueError("liquidation order proof missing or ambiguous")
    return result


def _units(state, code, now):
    lots, available_lots = [], []
    for lot in state["lots"]:
        if lot["fund_code"] != code:
            continue
        try:
            value = Decimal(str(lot["units"]))
            if not value.is_finite() or value < 0:
                raise ValueError("invalid liquidation lot units")
        except (InvalidOperation, TypeError) as exc:
            raise ValueError("invalid liquidation lot units") from exc
        lots.append(value)
        if date.fromisoformat(lot.get("available_date", lot["confirm_date"])) <= now:
            available_lots.append(value)
    precision = max(
        28, sum(len(value.as_tuple().digits) + abs(value.as_tuple().exponent) for value in lots) + 5
    )
    with localcontext() as exact:
        exact.prec = precision
        units = sum(lots, Decimal(0))
        available = sum(available_lots, Decimal(0))
        with localcontext(ALLOCATION_CONTEXT):
            engine_available = sum(available_lots, Decimal(0))
        safe = engine_available == available
        remaining = units
        for value in lots:
            take = min(value, remaining)
            expected = remaining - take
            with localcontext(ALLOCATION_CONTEXT):
                actual = remaining - take
                lot_remaining = value - take
            if actual != expected or lot_remaining != value - take:
                safe = False
            remaining = expected
    return units, available, safe


def liquidate_paired(session, path, *, protocol_id, redemption_status=None):
    """按冻结条款推进清算申请；成交与到账由后续配对净值刷新处理。"""
    path = Path(path)
    statuses = {} if redemption_status is None else redemption_status
    if not isinstance(statuses, dict) or any(
        not isinstance(k, str) or v not in ("open", "closed", "unknown")
        for k, v in statuses.items()
    ):
        raise ValueError("invalid redemption status")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        protocol, protocols, protocol_receipts = terms._protocol(session, protocol_id, now)
        terms._reject_lot_terms(session, protocol_id, protocols, protocol_receipts, now)
        events, receipts = terms._records(session.ledger, protocols, protocol_receipts, now)
        event, receipt = events.get(protocol_id), receipts.get(protocol_id)
        if event is None:
            raise ValueError("legacy comparison has no liquidation terms")
        if receipt is None:
            raise ValueError("liquidation terms observation unavailable")
        terms._require_auto_plan(session, protocol_id, "v1", event["identity"]["terms"], now, check)
        policy = protocol["identity"]["policy"]
        if set(statuses) - set(policy["funds"]):
            raise ValueError("redemption status fund outside protocol")
        if now.astimezone(ZoneInfo(policy["timezone"])).date() <= date.fromisoformat(
            policy["end_date"]
        ):
            raise ValueError("liquidation window has not started")
        control._sync(session.ledger, terms._EVENTS, check)
        control._sync(session.ledger, terms._RECEIPTS, check)
        with (
            cases._reserve_account(session) as reserved,
            refresh._database(path, session.clock) as (db, view, check_pair),
        ):
            if refresh._protocol(session, view, now) != protocol_id:
                raise ValueError("liquidation protocol and store mismatch")
            terms._binding(session, protocol_id, event, reserved, db, path)
            _table(db)
            existing = _proofs(db, view, protocol_id, event, receipt, now)
            store = object.__new__(PaperStore)
            store.path, store.clock = str(path), session.clock
            states = {state["policy"]["arm"]: state for state in view["accounts"].values()}
            results = {}
            created = 0
            local_day = now.astimezone(ZoneInfo(policy["timezone"])).date()
            for code in sorted(policy["funds"]):
                results[code] = {}
                rules = FundRules.model_validate(policy["funds"][code]["rules"])
                for arm in ("baseline", "candidate"):
                    state = states[arm]
                    old = existing.get((code, arm))
                    if old:
                        units, _, _ = _units(state, code, local_day)
                        if old["order"]["status"] == "paid" and units > 0:
                            results[code][arm] = {
                                "status": "pending",
                                "reason": "residual_position",
                                "remaining_units": str(units),
                                **old,
                            }
                        else:
                            results[code][arm] = {"status": old["order"]["status"], **old}
                        continue
                    orders = [o for o in state["orders"] if o["fund_code"] == code]
                    if any(o["status"] not in ("confirmed", "paid") for o in orders):
                        results[code][arm] = {"status": "pending", "reason": "existing_order"}
                        continue
                    units, available, precise = _units(state, code, local_day)
                    if units == 0:
                        results[code][arm] = {"status": "no_position"}
                        continue
                    if available != units:
                        results[code][arm] = {"status": "pending", "reason": "units_unavailable"}
                        continue
                    if not precise:
                        results[code][arm] = {
                            "status": "pending",
                            "reason": "precision_unavailable",
                            "remaining_units": str(units),
                        }
                        continue
                    declared = (
                        statuses.get(code, "unknown") if redemption_status is not None else None
                    )
                    if not rules.redemption_allowed or declared in ("closed", "unknown"):
                        results[code][arm] = {
                            "status": "pending",
                            "reason": "redemption_unavailable",
                        }
                        continue
                    execution = _offset(local_day, 1, rules)
                    request_id = _request_id(protocol_id, event["terms_id"], code, arm)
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
                    }
                    proof = {
                        "schema": _SCHEMA,
                        "identity": identity,
                        "order_id": order["order_id"],
                        "submitted_at": order["submitted_at"],
                    }
                    proof["payload_sha256"] = _digest(proof)
                    db.execute(
                        f"INSERT INTO {_TABLE} VALUES (?,?)",
                        (request_id, json.dumps(proof, sort_keys=True, allow_nan=False)),
                    )
                    results[code][arm] = {"status": "pending", "proof": proof, "order": order}
                    created += 1
            final_now = _instant(session.clock())
            current_protocol, current_protocols, current_receipts = terms._protocol(
                session, protocol_id, final_now
            )
            terms._reject_lot_terms(
                session, protocol_id, current_protocols, current_receipts, final_now
            )
            terms._require_auto_plan(
                session, protocol_id, "v1", event["identity"]["terms"], final_now, check
            )
            new_events, new_receipts = terms._records(
                session.ledger, current_protocols, current_receipts, final_now
            )
            if (
                current_protocol != protocol
                or new_events.get(protocol_id) != event
                or new_receipts.get(protocol_id) != receipt
            ):
                raise ValueError("liquidation dependencies changed during submission")
            terms._binding(session, protocol_id, event, reserved, db, path)
            updated = paired._inspect_db(db, now=final_now)
            _proofs(db, updated, protocol_id, event, receipt, final_now)
            check()
            check_pair()
            db.commit()
            check_pair()
            paired._sync_file_and_directory(path)
            return {
                "schema": "provisional_paired_liquidation_v1",
                "protocol_id": protocol_id,
                "terms_id": event["terms_id"],
                "created_orders": created,
                "observed_at": final_now.isoformat(),
                "redemption_status_basis": "caller_supplied_or_frozen_simulation_rules",
                "funds": results,
            }
