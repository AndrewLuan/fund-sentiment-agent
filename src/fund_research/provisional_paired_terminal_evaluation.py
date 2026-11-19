"""只读计算受控配对账户清算后的独立终点收益。

复用逐批订单、清算条款、净值原件、FIFO、费用和到账证明；另按账户本金、
买入扣款、卖出到账及已登记现金分红核对资金与累计手续费。两臂均完成后才
输出收益差。冻结窗口曲线和主账户胜率由原模块维护，本入口不写入这些记录。
固定期限配对账户在训练账户锁与配对库只读事务内复验独立策略案例证明；
旧配对账户继续使用原有日常订单与清算证明。
"""

import hashlib
import json
import re
from contextlib import contextmanager
from copy import deepcopy
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path
from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from . import paper
from . import provisional_liquidation_terms as terms
from . import provisional_paired_cases as paired_cases
from . import provisional_paired_control as control
from . import provisional_paired_lot_liquidation as lots
from . import provisional_paired_refresh as refresh
from . import provisional_trade_cases as cases
from .paper import _instant

_ZONE = ZoneInfo("Asia/Shanghai")


def _source_hash():
    paths = (
        Path(__file__),
        Path(paper.__file__),
        Path(paired_cases.__file__),
        Path(paired_cases.ledger_net_audit.__file__),
        Path(control.__file__),
        Path(terms.__file__),
        Path(lots.__file__),
        Path(refresh.__file__),
        Path(__file__).with_name("fixed_horizon_paired_cases.py"),
        Path(__file__).with_name("fixed_horizon_paired_evidence.py"),
        Path(__file__).with_name("fixed_horizon_paired_executor.py"),
        Path(__file__).with_name("fixed_horizon_paired_guard.py"),
        Path(__file__).with_name("paired_cash_conservation.py"),
    )
    return directories._digest(
        {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    )


_LOADED_SOURCE = _source_hash()


def _number(value, *, positive=False):
    number = Decimal(str(value))
    if not number.is_finite() or number < 0 or (positive and number <= 0):
        raise ValueError("invalid account amount")
    return number


def _precision(values):
    """按输入位数保留精确十进制加减；无法表示的异常规模直接拒绝。"""
    if not values:
        return 28
    whole = (
        max(max(value.adjusted() + 1, 1) for value in values if value != 0) if any(values) else 1
    )
    fraction = max(max(-value.as_tuple().exponent, 0) for value in values)
    precision = max(28, whole + fraction + len(str(len(values))) + 4)
    if precision > 10000:
        raise ValueError("account precision unavailable")
    return precision


@contextmanager
def _reserved_for_audit(session, path, audit):
    """先捕获固定期限信号，再按项目锁序预约账户。"""
    if audit is not None and audit.get("scope") == "fixed_horizon_paired_simulation":
        from . import fixed_horizon_paired_cases as fixed_cases
        from . import fixed_horizon_paired_evidence as evidence

        capture = fixed_cases.capture_fixed_paired(session, path)
        with evidence._reserve(session, capture["model_event"]) as (reserved, check_training):
            yield reserved, capture, check_training
    else:
        with cases._reserve_account(session) as reserved:
            yield reserved, None, lambda: None


def _snapshot(session, path, audit=None, final_result=None):
    """在主账户和配对库保留锁内取得身份、条款、全部表及账本指纹。"""
    with (
        directories._pinned_root(session.ledger) as check_ledger,
        _reserved_for_audit(session, path, audit) as (reserved, fixed_capture, check_training),
        refresh._database(path, session.clock) as (db, view, check_database),
    ):
        db.execute("PRAGMA query_only = ON")
        now = _instant(session.clock())
        protocol_id = refresh._protocol(session, view, now)
        binding = control.verify_controlled_binding(
            session, path, protocol_id, reserved_account=reserved, db=db
        )
        if binding["timing_status"] != "before_start":
            raise ValueError("paired binding unavailable")
        _, protocols, protocol_receipts = terms._protocol(session, protocol_id, now)
        legacy_events, legacy_receipts = terms._records(
            session.ledger, protocols, protocol_receipts, now
        )
        lot_events, lot_receipts = lots._records(session, protocols, protocol_receipts, now)
        legacy, lot = legacy_events.get(protocol_id), lot_events.get(protocol_id)
        if not legacy and not lot:
            return {
                "status": "unknown",
                "reason": "liquidation_terms_unavailable",
                "protocol_id": protocol_id,
            }
        if legacy and lot:
            raise ValueError("liquidation terms conflict")
        event = legacy or lot
        receipt = (legacy_receipts if legacy else lot_receipts).get(protocol_id)
        if receipt is None or event["identity"]["binding_sha256"] != binding["binding"]["sha256"]:
            raise ValueError("liquidation terms receipt or binding unavailable")
        if lot and not lots._generic_complete(session, protocols[protocol_id], event, receipt, now):
            raise ValueError("liquidation terms completion unavailable")
        if _instant(event["recorded_at"]) < _instant(binding["binding"]["recorded_at"]):
            raise ValueError("liquidation terms predate binding")
        version = "v1" if legacy else "v2"
        terms._require_auto_plan(
            session, protocol_id, version, event["identity"]["terms"], now, check_ledger
        )
        schema = db.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
        ).fetchall()
        table_data = {}
        for kind, name, _, _ in schema:
            if kind != "table":
                continue
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError("invalid paired table identity")
            rows = db.execute(f'SELECT * FROM "{name}"').fetchall()
            encoded = [
                json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) for row in rows
            ]
            table_data[name] = sorted(encoded)
        ledger_files = {}
        for item in sorted(session.ledger.root.glob("*.jsonl")):
            if item.is_symlink() or not item.is_file():
                raise ValueError("invalid ledger file identity")
            ledger_files[item.name] = hashlib.sha256(item.read_bytes()).hexdigest()
        if audit is not None:
            if fixed_capture is None:
                _verify_orders(session, path, db, view, binding, audit, now, reserved, check_ledger)
            else:
                from . import fixed_horizon_paired_cases as fixed_cases

                check_training()
                checked = fixed_cases.verify_fixed_paired_locked(
                    session, db, view, binding, fixed_capture, now, check_ledger
                )
                check_training()
                if _comparable(checked) != _comparable(audit):
                    raise ValueError("fixed paired order evidence changed")
            current_files = {}
            for item in sorted(session.ledger.root.glob("*.jsonl")):
                if item.is_symlink() or not item.is_file():
                    raise ValueError("invalid ledger file identity")
                current_files[item.name] = hashlib.sha256(item.read_bytes()).hexdigest()
            if current_files != ledger_files:
                raise ValueError("ledger evidence changed during terminal verification")
        check_database()
        check_ledger()
        snapshot = {
            "status": "verified",
            "protocol_id": protocol_id,
            "protocol": binding["protocol"]["protocol"],
            "binding": binding["binding"],
            "terms_event": event,
            "terms_receipt": receipt,
            "liquidation_version": version,
            "accounts": deepcopy(view["accounts"]),
            "database_sha256": directories._digest({"schema": schema, "tables": table_data}),
            "ledger_files": ledger_files,
            **lots._observation_boundary(protocols[protocol_id]),
        }
        if final_result is None:
            return snapshot
        expected, result, earlier = final_result
        if snapshot != expected or _source_hash() != _LOADED_SOURCE:
            raise ValueError("paired terminal evidence changed")
        if _instant(session.clock()) < earlier:
            raise ValueError("terminal evaluation clock moved backwards")
        return result


def _verify_orders(session, path, db, view, binding, audit, now, reserved, check_ledger):
    """在同一只读事务复验每笔已用证明及其实际净值原件。"""
    protocol = binding["protocol"]
    protocol_id = protocol["protocol_id"]
    if audit["protocol_id"] != protocol_id:
        raise ValueError("paired audit protocol changed")
    events, receipts = paired_cases.daily._read_events(session.ledger, now)
    batches = refresh._batch_rows(db, view["identity_sha256"])
    liquidation = None
    for state in view["accounts"].values():
        arm = state["policy"]["arm"]
        arm_audit = audit["arms"][arm]
        proofs = {}
        for batch in arm_audit["batches"]:
            if batch["status"] == "unresolved":
                raise ValueError("paired order evidence unresolved")
            for proof in batch["order_proofs"]:
                old = proofs.setdefault(proof["order_id"], proof)
                if old != proof:
                    raise ValueError("paired order evidence conflicting")
        for order in state["orders"]:
            original = proofs.get(order["order_id"])
            if original is None:
                raise ValueError("paired order evidence unavailable")
            if order["prediction_id"] is None:
                if liquidation is None:
                    liquidation = paired_cases._liquidation_proofs(
                        session, db, view, protocol, binding, now, check_ledger
                    )
                current = dict(liquidation[(state["account_id"], order["order_id"])])
            else:
                decision_id = directories._digest(
                    [protocol_id, order["execution_date"], order["fund_code"]]
                )
                event = events[decision_id]
                current = paired_cases._order_proof(
                    session,
                    db,
                    view,
                    protocol,
                    event,
                    receipts.get(event["event_id"]),
                    state,
                    order,
                    now,
                )
            if order["status"] != "pending":
                current["nav_proof"] = paired_cases._nav_proof(
                    session, batches, protocol, state, order, now
                )
            if current != original:
                raise ValueError("paired order or NAV evidence changed")
    last = control.verify_controlled_binding(
        session, path, protocol_id, reserved_account=reserved, db=db
    )
    if last["timing_status"] != "before_start" or any(
        last[key] != binding[key] for key in ("binding", "plan", "plan_observation")
    ):
        raise ValueError("paired binding changed during terminal verification")


def _reconcile(state, audit):
    """将已证明的批次利润与账户现金、订单及实际手续费对齐。"""
    if not isinstance(state.get("orders"), list) or not isinstance(state.get("lots"), list):
        raise ValueError("account orders or lots unavailable")
    if state.get("initial_holding"):
        raise ValueError("initial holding basis unavailable")
    orders, positions = state["orders"], state["lots"]
    dividends = state.get("cash_dividends", [])
    if not isinstance(dividends, list):
        raise ValueError("dividend records unavailable")
    batches = audit["batches"]
    if any(batch["status"] == "unresolved" for batch in batches):
        return {"status": "unknown", "reason": "order_or_fifo_proof_unavailable"}
    proofs = {}
    for batch in batches:
        for proof in batch["order_proofs"]:
            previous = proofs.setdefault(proof["order_id"], proof)
            if previous != proof:
                raise ValueError("conflicting order proofs")
    for order in orders:
        proof = proofs.get(order["order_id"])
        if proof is None:
            return {"status": "unknown", "reason": "order_proof_unavailable"}
        if order["status"] != "pending" and not proof.get("nav_proof"):
            return {"status": "unknown", "reason": "execution_nav_proof_unavailable"}
    if any(order["side"] not in ("buy", "sell") for order in orders):
        raise ValueError("invalid order side")
    buys = [order for order in orders if order["side"] == "buy"]
    sells = [order for order in orders if order["side"] == "sell"]
    if any(
        item.get("event", {}).get("fund_code") not in {buy["fund_code"] for buy in buys}
        for item in dividends
    ):
        raise ValueError("dividend lacks proven buy")
    if any(item["status"] not in ("registered", "receivable", "paid") for item in dividends):
        raise ValueError("invalid dividend status")
    initial, cash, fees = (
        _number(state["initial_cash"], positive=True),
        _number(state["cash"]),
        _number(state["fees_paid"]),
    )
    amounts = [_number(order["amount"], positive=True) for order in buys]
    proceeds = [_number(order["proceeds"]) for order in sells if order["status"] == "paid"]
    recorded_fees = [_number(order["fee"]) for order in orders if order["status"] != "pending"]
    paid_dividends = [
        _number(item["amount_exact"]) for item in dividends if item["status"] == "paid"
    ]
    with localcontext() as context:
        context.prec = _precision(
            [initial, cash, fees, *amounts, *proceeds, *recorded_fees, *paid_dividends]
        )
        cost = sum(amounts, Decimal(0))
        net_proceeds = sum(proceeds, Decimal(0))
        distribution = sum(paid_dividends, Decimal(0))
        verified_fees = sum(recorded_fees, Decimal(0))
        expected_cash = initial - cost + net_proceeds + distribution
        conservation = audit.get("cash_conservation")
        cash_replayed = (
            isinstance(conservation, dict)
            and conservation.get("status") == "consistent_under_assumed_context"
            and conservation.get("cash_context_assumption") == "decimal28_half_even"
            and _number(conservation.get("cash_exact")) == cash
            and _number(conservation.get("fees_exact")) == fees
        )
        if (
            (conservation is not None and not cash_replayed)
            or (cash != expected_cash and not cash_replayed)
            or fees != verified_fees
        ):
            return {"status": "unknown", "reason": "account_cash_fees_or_profit_mismatch"}
        if (
            any(_number(lot["units"]) > 0 for lot in positions)
            or any(
                order["status"] != ("confirmed" if order["side"] == "buy" else "paid")
                for order in orders
            )
            or any(item["status"] != "paid" for item in dividends)
            or any(batch["status"] != "completed" for batch in batches)
        ):
            return {"status": "pending", "reason": "holdings_orders_or_dividends_unsettled"}
        if len(batches) != len(buys):
            raise ValueError("buy case coverage incomplete")
        profits = [Decimal(batch["ledger_profit_exact"]) for batch in batches]
        if any(not value.is_finite() for value in profits):
            raise ValueError("invalid batch profit")
        context.prec = _precision([initial, cash, *profits])
        profit = cash - initial
        batch_profit = sum(profits, Decimal(0))
        context.prec = _precision([initial, cash, expected_cash, batch_profit])
        adjustment = cash - expected_cash
        if batch_profit != expected_cash - initial or profit != batch_profit + adjustment:
            return {"status": "unknown", "reason": "account_cash_fees_or_profit_mismatch"}
        return {
            "status": "completed",
            "initial_cash": str(initial),
            "ending_cash": str(cash),
            "buy_amount": str(cost),
            "paid_sale_proceeds": str(net_proceeds),
            "paid_registered_dividends": str(distribution),
            "fees_paid": str(fees),
            "net_profit": str(profit),
            "net_return": str(profit / initial),
            "completed_buy_batches": len(batches),
            **(
                {
                    "ledger_batch_profit": str(batch_profit),
                    "cash_rounding_adjustment": str(adjustment),
                    "cash_context_assumption": conservation["cash_context_assumption"],
                    "historical_decimal_context_authentication": "unknown",
                }
                if cash_replayed
                else {}
            ),
        }


def _comparable(audit):
    value = deepcopy(audit)
    value.pop("observed_at", None)
    for arm in value.get("arms", {}).values():
        arm.pop("as_of", None)
    return value


def evaluate_paired_terminal(session, path):
    """只读返回清算终点；两次证明与专库快照一致后计算净收益。"""
    try:
        with session.lock, session.ledger.lock:
            first_now = _instant(session.clock())
            if _source_hash() != _LOADED_SOURCE:
                raise ValueError("terminal evaluation source changed")
            first = paired_cases.audit_paired_cases(session, path)
            snapshot = _snapshot(session, path)
            if snapshot["status"] != "verified":
                return snapshot
            if first["protocol_id"] != snapshot["protocol_id"]:
                raise ValueError("paired protocol identity changed")
            later = _instant(session.clock())
            if later < first_now:
                raise ValueError("terminal evaluation clock moved backwards")
            again = paired_cases.audit_paired_cases(session, path)
            final = _snapshot(session, path)
            if (
                final != snapshot
                or _comparable(first) != _comparable(again)
                or _source_hash() != _LOADED_SOURCE
            ):
                raise ValueError("paired terminal evidence changed")
            if _instant(session.clock()) < later:
                raise ValueError("terminal evaluation clock moved backwards")

            def finish(result):
                result.update(
                    {
                        key: snapshot[key]
                        for key in lots.local_lot_terms_boundary()
                        if key in snapshot
                    }
                )
                return _snapshot(session, path, again, (snapshot, result, later))

            if later.astimezone(_ZONE).date() <= date.fromisoformat(
                snapshot["protocol"]["end_date"]
            ):
                return finish(
                    {
                        "status": "pending",
                        "reason": "comparison_window_active",
                        "protocol_id": snapshot["protocol_id"],
                    }
                )
            arms = {}
            for state in snapshot["accounts"].values():
                arm = state["policy"]["arm"]
                arms[arm] = _reconcile(state, again["arms"][arm])
            if set(arms) != {"baseline", "candidate"}:
                raise ValueError("paired account arms unavailable")
            statuses = {arm: value["status"] for arm, value in arms.items()}
            if "unknown" in statuses.values():
                return {
                    "status": "unknown",
                    "reason": "account_reconciliation_unknown",
                    "arms": arms,
                    "protocol_id": snapshot["protocol_id"],
                    **{
                        key: snapshot[key]
                        for key in lots.local_lot_terms_boundary()
                        if key in snapshot
                    },
                }
            if "pending" in statuses.values():
                return finish(
                    {
                        "status": "pending",
                        "reason": "liquidation_incomplete",
                        "arms": arms,
                        "protocol_id": snapshot["protocol_id"],
                    }
                )
            candidate, baseline = arms["candidate"], arms["baseline"]
            with localcontext() as context:
                values = [
                    Decimal(candidate["net_profit"]),
                    Decimal(baseline["net_profit"]),
                    Decimal(candidate["net_return"]),
                    Decimal(baseline["net_return"]),
                ]
                context.prec = _precision(values)
                return finish(
                    {
                        "schema": "provisional_paired_terminal_evaluation_v1",
                        "status": "observed",
                        "protocol_id": snapshot["protocol_id"],
                        "liquidation_version": snapshot["liquidation_version"],
                        "observed_at": later.isoformat(),
                        "arms": arms,
                        "candidate_minus_baseline_net_profit": str(values[0] - values[1]),
                        "candidate_minus_baseline_net_return": str(values[2] - values[3]),
                        "scope": "post_window_simulated_liquidation",
                        "included_in_account_win_rate": False,
                        "formal_model_authorization": False,
                        "independent_time_authentication": "unknown",
                        "price_source_authentication": "unknown",
                        "corporate_action_coverage": "unknown",
                        "snapshot_authentication": "local_observation_non_atomic",
                    }
                )
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        return {
            "status": "unknown",
            "reason": "terminal_evidence_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
        }
