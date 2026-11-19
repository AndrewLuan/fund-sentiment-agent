"""推进固定期限共同影子场景的买入、赎回和到账。

refresh_scenario 只消费调用方提供的已有净值批次，复用批次来源和版本校验，
在原 ShadowStore 账户内用 PaperStore 推进买入、固定期限赎回及现金到账。
其 redemption_status 接受 open、closed、unknown 或 None；调用方声明关闭或未知
时暂不新建赎回单，None 使用冻结模拟规则。每批结果保留状态值和声明来源，
已提交订单继续按净值推进，提交前再次检查声明与当前基金规则。
计划赎回日以买入成交目标日加 holding_sessions 个基金开放日计算；仅在其前一个
开放日或之后的实际开放日、配置截止前提交。错过时标记 delayed，并按下一次实际
可提交的开放日处理。无净值、待确认、不可赎回、规则变化或暂停保留待处理。
配置停用或模型失效后，已创建场景仍按冻结退出规则维护持仓及结算。

退出事件与写后观察先于卖单申请，账户更新与同一批次结果在 SQLite 单事务提交；
重复批次复用原结果。锁顺序为周期、Ledger、主账户保留锁和影子库写事务，
并复核场景库绑定；不下载行情、不调用模型、不产生最终标签或修改主账户。
本机来源声明、公司行为覆盖、独立时钟及记录最终持久化时序保持未知。
"""

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_paired_refresh as nav_batches
from . import provisional_paired_store as paired_store
from . import provisional_trade_cases as cases
from . import shadow_counterfactual_protocol as plans
from . import shadow_counterfactual_scenario as scenarios
from .paper import AdviceIntent, PaperStore, _instant, _offset, _session

_EVENTS = "shadow_counterfactual_exit_events"
_RECEIPTS = "shadow_counterfactual_exit_receipts"
_OBSERVATIONS = "shadow_counterfactual_exit_order_observations"
_CONFIRMATIONS = "shadow_counterfactual_exit_order_confirmations"
_TABLE = "counterfactual_refresh_batches"
_ZONE = ZoneInfo("Asia/Shanghai")


def _exit_records(ledger, now):
    events, receipts, observations, confirmations, event_ids = {}, {}, {}, {}, set()
    for item in ledger._read(_EVENTS):
        try:
            uuid.UUID(item["event_id"])
            identity = item["identity"]
            key = directories._digest(
                [identity["scenario_key"], identity["submission_date"], identity["batch_id"]]
            )
            if (
                item["schema"] != "shadow_counterfactual_exit_v1"
                or item["exit_id"] != key
                or key in events
                or item["event_id"] in event_ids
                or item["event_sha256"]
                != directories._digest({k: v for k, v in item.items() if k != "event_sha256"})
                or not _instant(item["recorded_at"]) <= now
                or _instant(item["recorded_at"]) > _instant(identity["deadline"])
            ):
                raise ValueError("exit event invalid")
            events[key] = item
            event_ids.add(item["event_id"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid counterfactual exit ledger") from exc
    for item in ledger._read(_RECEIPTS):
        try:
            event = events[item["exit_id"]]
            if (
                item["schema"] != "shadow_counterfactual_exit_receipt_v1"
                or item["exit_id"] in receipts
                or item["event_id"] != event["event_id"]
                or item["event_sha256"] != event["event_sha256"]
                or item["sha256"]
                != directories._digest({k: v for k, v in item.items() if k != "sha256"})
                or not _instant(event["recorded_at"]) <= _instant(item["observed_at"]) <= now
                or _instant(item["observed_at"]) > _instant(event["identity"]["deadline"])
            ):
                raise ValueError("exit receipt invalid")
            receipts[item["exit_id"]] = item
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid counterfactual exit receipt ledger") from exc
    for name, target, schema in (
        (_OBSERVATIONS, observations, "shadow_counterfactual_exit_order_observation_v1"),
        (_CONFIRMATIONS, confirmations, "shadow_counterfactual_exit_order_confirmation_v1"),
    ):
        for item in ledger._read(name):
            try:
                event = events[item["exit_id"]]
                receipt = receipts[item["exit_id"]]
                if (
                    item["schema"] != schema
                    or item["exit_id"] in target
                    or item["event_id"] != event["event_id"]
                    or item["event_sha256"] != event["event_sha256"]
                    or item["sha256"]
                    != directories._digest({k: v for k, v in item.items() if k != "sha256"})
                    or not _instant(receipt["observed_at"]) <= _instant(item["observed_at"]) <= now
                ):
                    raise ValueError("exit persistence proof invalid")
                if name == _OBSERVATIONS and (
                    item["batch_id"] != event["identity"]["batch_id"]
                    or not _instant(receipt["observed_at"])
                    < _instant(item["order_submitted_at"])
                    <= _instant(item["observed_at"])
                ):
                    raise ValueError("exit order observation invalid")
                if name == _CONFIRMATIONS and (
                    item["exit_id"] not in observations
                    or item["observation_sha256"] != observations[item["exit_id"]]["sha256"]
                    or _instant(item["observed_at"])
                    < _instant(observations[item["exit_id"]]["observed_at"])
                    or _instant(item["observed_at"]) > _instant(event["identity"]["deadline"])
                ):
                    raise ValueError("exit order confirmation invalid")
                target[item["exit_id"]] = item
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError("invalid counterfactual exit persistence ledger") from exc
    return events, receipts, observations, confirmations


def _previous_session(day, rules):
    previous = day - timedelta(days=1)
    while not _session(previous, rules):
        previous -= timedelta(days=1)
    return previous


def _table(db):
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {_TABLE} (batch_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    columns = db.execute(f"PRAGMA table_info({_TABLE})").fetchall()
    if [(row[1], row[5]) for row in columns] != [("batch_id", 1), ("payload", 0)]:
        raise ValueError("counterfactual refresh table invalid")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (_TABLE,)
    ).fetchone():
        raise ValueError("counterfactual refresh trigger rejected")


def _persisted_result(db, batch_id, scenario_key, manifest_sha):
    row = db.execute(f"SELECT payload FROM {_TABLE} WHERE batch_id=?", (batch_id,)).fetchone()
    if row is None:
        return None
    result = json.loads(row[0])
    if (
        result["schema"] != "shadow_counterfactual_refresh_v1"
        or result["batch_id"] != batch_id
        or result["scenario_key"] != scenario_key
        or result["manifest_sha256"] != manifest_sha
        or result["result_sha256"]
        != directories._digest({k: v for k, v in result.items() if k != "result_sha256"})
    ):
        raise ValueError("counterfactual refresh batch identity invalid")
    return result


def _order_persistence(db, scenario, result, events, receipts, observations, confirmations):
    """重读当前订单及提交批次，返回可证明的写后时间状态。"""
    state_row = db.execute(
        "SELECT state FROM accounts WHERE id=?", (scenario["scenario_id"],)
    ).fetchone()
    if state_row is None:
        raise ValueError("counterfactual account disappeared")
    state = json.loads(state_row[0])
    buy_orders = [
        order for order in state["orders"] if order["order_id"] == scenario["buy_order_id"]
    ]
    if len(buy_orders) != 1:
        raise ValueError("counterfactual buy order disappeared")
    rank = {"pending": 0, "executed": 1, "confirmed": 2}
    if (
        result["buy_status"] not in rank
        or buy_orders[0]["status"] not in rank
        or rank[buy_orders[0]["status"]] < rank[result["buy_status"]]
    ):
        raise ValueError("counterfactual buy status regressed")
    order_id = result.get("exit_order_id")
    if order_id is None:
        return {"status": "unknown", "observation": None, "confirmation": None}
    orders = [order for order in state["orders"] if order["order_id"] == order_id]
    request = db.execute(
        "SELECT payload,order_id FROM requests WHERE account=? AND request=?",
        (scenario["scenario_id"], f"exit:{scenario['scenario_id']}"),
    ).fetchone()
    if (
        len(orders) != 1
        or request is None
        or request[1] != order_id
        or orders[0].get("side") != "sell"
    ):
        raise ValueError("counterfactual exit order or request disappeared")
    request_payload = json.loads(request[0])
    if (
        any(
            request_payload.get(key) != orders[0].get(key)
            for key in ("fund_code", "side", "execution_date", "rules", "units", "prediction_id")
        )
        or request_payload.get("amount") is not None
    ):
        raise ValueError("counterfactual exit order request changed")
    sell_rank = {"pending": 0, "executed": 1, "awaiting_payment": 2, "paid": 3}
    if (
        result["exit_status"] not in sell_rank
        or orders[0]["status"] not in sell_rank
        or sell_rank[orders[0]["status"]] < sell_rank[result["exit_status"]]
    ):
        raise ValueError("counterfactual payment status regressed")
    exit_id = result.get("exit_id")
    if exit_id is None:
        return {"status": "unknown", "observation": None, "confirmation": None}
    event, receipt = events.get(exit_id), receipts.get(exit_id)
    if (
        event is None
        or receipt is None
        or result["exit_event_sha256"] != event["event_sha256"]
        or result["exit_receipt_sha256"] != receipt["sha256"]
        or event["identity"]["scenario_key"] != scenario["scenario_key"]
        or event["identity"]["target_date"] != orders[0]["execution_date"]
        or event["identity"]["fund_code"] != orders[0]["fund_code"]
        or event["identity"]["rules"] != orders[0]["rules"]
        or Decimal(event["identity"]["units"]) != Decimal(orders[0]["units"])
        or orders[0]["prediction_id"] != buy_orders[0]["prediction_id"]
        or _instant(receipt["observed_at"]) >= _instant(orders[0]["submitted_at"])
    ):
        raise ValueError("counterfactual exit decision proof changed")
    observation = observations.get(exit_id)
    confirmation = confirmations.get(exit_id)
    if observation is None:
        return {"status": "unknown", "observation": None, "confirmation": None}
    submission = _persisted_result(
        db,
        event["identity"]["batch_id"],
        scenario["scenario_key"],
        event["identity"]["manifest_sha256"],
    )
    if (
        observation["order_id"] != order_id
        or observation["order_submitted_at"] != orders[0]["submitted_at"]
        or submission is None
        or submission["result_sha256"] != observation["refresh_result_sha256"]
        or submission["exit_order_id"] != order_id
    ):
        raise ValueError("counterfactual exit observation changed")
    return {
        "status": "within_deadline" if confirmation else "unknown",
        "observation": observation,
        "confirmation": confirmation,
    }


def _exit_event(session, check, events, receipts, scenario, binding, policy, buy, lot, batch, now):
    local = now.astimezone(_ZONE)
    rules = policy.funds[buy["fund_code"]].rules
    planned = _offset(
        datetime.fromisoformat(buy["execution_date"]).date(), policy.holding_sessions, rules
    )
    planned_submission = _previous_session(planned, rules)
    target = _offset(local.date(), 1, rules)
    deadline = datetime.combine(local.date(), policy.exit_submission_cutoff, _ZONE)
    key = directories._digest(
        [scenario["scenario_key"], local.date().isoformat(), batch["batch_id"]]
    )
    identity = {
        "scenario_key": scenario["scenario_key"],
        "scenario_event_sha256": scenario["event_sha256"],
        "store_binding_sha256": binding["sha256"],
        "buy_order_id": buy["order_id"],
        "fund_code": buy["fund_code"],
        "planned_exit_date": planned.isoformat(),
        "planned_submission_date": planned_submission.isoformat(),
        "submission_date": local.date().isoformat(),
        "target_date": target.isoformat(),
        "deadline": _instant(deadline).isoformat(),
        "units": str(Decimal(lot["units"])),
        "rules": rules.model_dump(mode="json"),
        "batch_id": batch["batch_id"],
        "manifest_sha256": batch["manifest"]["sha256"],
        "delayed": local.date() > planned_submission or target > planned,
    }
    event = events.get(key)
    if event is not None:
        if event["identity"] != identity:
            raise ValueError("counterfactual exit attempt identity conflict")
    else:
        recorded = _instant(session.clock())
        if recorded < now or recorded > _instant(deadline):
            raise ValueError("exit deadline passed before decision")
        event = {
            "schema": "shadow_counterfactual_exit_v1",
            "exit_id": key,
            "event_id": uuid.uuid4().hex,
            "identity": identity,
            "recorded_at": recorded.isoformat(),
        }
        event["event_sha256"] = directories._digest(event)
        session.ledger._append(_EVENTS, event)
        registry._sync(session.ledger, _EVENTS, check)
    receipt = receipts.get(key)
    if receipt is None:
        observed = _instant(session.clock())
        if not _instant(event["recorded_at"]) <= observed <= _instant(deadline):
            raise ValueError("exit observation after deadline")
        receipt = {
            "schema": "shadow_counterfactual_exit_receipt_v1",
            "exit_id": key,
            "event_id": event["event_id"],
            "event_sha256": event["event_sha256"],
            "observed_at": observed.isoformat(),
        }
        receipt["sha256"] = directories._digest(receipt)
        session.ledger._append(_RECEIPTS, receipt)
        registry._sync(session.ledger, _RECEIPTS, check)
    return event, receipt


def refresh_scenario(session, *, scenario_key, nav_batch, redemption_status=None):
    """使用一个已持久化净值批次推进独立场景，并返回当前订单状态。"""
    if redemption_status is not None and (
        type(redemption_status) is not str or redemption_status not in {"open", "closed", "unknown"}
    ):
        raise ValueError("invalid counterfactual redemption status")
    declaration = {
        "status": redemption_status,
        "source": "frozen_simulation_rules" if redemption_status is None else "caller_declared",
    }
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        scenario_events, scenario_receipts, bindings, observations, confirmations = scenarios._read(
            session.ledger, now
        )
        scenario = scenario_events.get(scenario_key)
        binding = bindings.get(scenario_key)
        receipt = scenario_receipts.get(scenario_key)
        if scenario is None or binding is None or receipt is None:
            raise ValueError("counterfactual scenario binding unavailable")
        for name in (scenarios._EVENTS, scenarios._RECEIPTS, scenarios._BINDINGS):
            registry._sync(session.ledger, name, check)
        if scenario_key in observations:
            registry._sync(session.ledger, scenarios._OBSERVATIONS, check)
        if scenario_key in confirmations:
            registry._sync(session.ledger, scenarios._CONFIRMATIONS, check)
        plan = plans.read_plan(session, scenario["identity"]["plan_id"])
        if (
            plan["timing_status"] != "before_start"
            or plan["event_sha256"] != scenario["plan_event_sha256"]
            or plan["durability_receipt"]["receipt_sha256"] != scenario["plan_receipt_sha256"]
            or plan["confirmation"]["confirmation_sha256"] != scenario["plan_confirmation_sha256"]
        ):
            raise ValueError("counterfactual plan proof unavailable")
        policy = plans.parse_protocol(plan["protocol"])
        scenarios._verify_cold_signal(policy, scenario)
        path = session.root / "shadow-counterfactual" / f"{scenario['scenario_id']}.sqlite3"
        with cases._reserve_account(session):
            buy = scenarios._read_order(path, scenario, binding)
            if buy is None:
                return {
                    "status": "waiting",
                    "reason": "buy_order_unavailable",
                    "redemption_status": declaration,
                }
            if _instant(receipt["observed_at"]) >= _instant(buy["submitted_at"]) or _instant(
                binding["observed_at"]
            ) >= _instant(buy["submitted_at"]):
                raise ValueError("counterfactual entry timing unavailable")
            saved, history, coverage, provenance = nav_batches._read_batch(
                session, nav_batch, policy.funds, now
            )
            if _instant(saved["assembled_at"]) <= _instant(buy["submitted_at"]):
                raise ValueError("NAV batch predates counterfactual order")
            exit_events, exit_receipts, exit_observations, exit_confirmations = _exit_records(
                session.ledger, now
            )
            if exit_events:
                registry._sync(session.ledger, _EVENTS, check)
            if exit_receipts:
                registry._sync(session.ledger, _RECEIPTS, check)
            if exit_observations:
                registry._sync(session.ledger, _OBSERVATIONS, check)
            if exit_confirmations:
                registry._sync(session.ledger, _CONFIRMATIONS, check)
            stat = path.stat()
            with closing(
                sqlite3.connect(
                    path.resolve(strict=True).as_uri() + "?mode=rw", uri=True, isolation_level=None
                )
            ) as db:
                db.execute("BEGIN IMMEDIATE")
                if path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != (
                    binding["device"],
                    binding["inode"],
                ):
                    raise ValueError("counterfactual store identity changed")
                if (stat.st_dev, stat.st_ino) != (binding["device"], binding["inode"]):
                    raise ValueError("counterfactual store identity changed")
                accounts = [row[0] for row in db.execute("SELECT id FROM accounts")]
                if accounts != [scenario["scenario_id"]]:
                    raise ValueError("counterfactual store account scope changed")
                if scenarios._read_order(path, scenario, binding, db=db) != buy:
                    raise ValueError("counterfactual buy order changed before transaction")
                _table(db)
                previous = _persisted_result(
                    db, nav_batch["batch_id"], scenario_key, nav_batch["manifest"]["sha256"]
                )
                if previous is not None:
                    proof = _order_persistence(
                        db,
                        {**scenario, "buy_order_id": buy["order_id"]},
                        previous,
                        exit_events,
                        exit_receipts,
                        exit_observations,
                        exit_confirmations,
                    )
                    db.rollback()
                    return {
                        **previous,
                        "redemption_status": previous.get(
                            "redemption_status", {"status": None, "source": "unrecorded_legacy"}
                        ),
                        "created": False,
                        "exit_order_persistence": proof,
                    }
                store = object.__new__(PaperStore)
                store.path, store.clock = str(path), session.clock
                store._advance_tx(db, history, record_equity=False)
                state = store._load(db, scenario["scenario_id"])
                buys = [order for order in state["orders"] if order["order_id"] == buy["order_id"]]
                sells = [order for order in state["orders"] if order["side"] == "sell"]
                if len(buys) != 1 or len(sells) > 1:
                    raise ValueError("counterfactual order association invalid")
                buy = buys[0]
                result = {
                    "status": "waiting",
                    "reason": None,
                    "buy_status": buy["status"],
                    "exit_status": sells[0]["status"] if sells else None,
                    "exit_order_id": sells[0]["order_id"] if sells else None,
                    "planned_exit_date": None,
                    "delayed": None,
                    "redemption_status": declaration,
                }
                rules = policy.funds[buy["fund_code"]].rules
                planned = _offset(
                    datetime.fromisoformat(buy["execution_date"]).date(),
                    policy.holding_sessions,
                    rules,
                )
                submission_day = _previous_session(planned, rules)
                result["planned_exit_date"] = planned.isoformat()
                current = _instant(session.clock())
                local = current.astimezone(_ZONE)
                latest = coverage.get(buy["fund_code"], {})
                fund = session.funds.get(buy["fund_code"])
                lots = [lot for lot in state["lots"] if lot.get("buy_order_id") == buy["order_id"]]
                if sells:
                    sale = sells[0]
                    matching = []
                    for exit_id, candidate in exit_events.items():
                        identity = candidate["identity"]
                        exit_receipt = exit_receipts.get(exit_id)
                        if (
                            exit_receipt is not None
                            and identity["scenario_key"] == scenario_key
                            and identity["scenario_event_sha256"] == scenario["event_sha256"]
                            and identity["store_binding_sha256"] == binding["sha256"]
                            and identity["buy_order_id"] == buy["order_id"]
                            and identity["fund_code"] == buy["fund_code"] == sale["fund_code"]
                            and identity["planned_exit_date"] == planned.isoformat()
                            and identity["planned_submission_date"] == submission_day.isoformat()
                            and identity["target_date"] == sale["execution_date"]
                            and _session(
                                datetime.fromisoformat(identity["submission_date"]).date(), rules
                            )
                            and _offset(
                                datetime.fromisoformat(identity["submission_date"]).date(), 1, rules
                            ).isoformat()
                            == identity["target_date"]
                            and identity["delayed"]
                            == (
                                datetime.fromisoformat(identity["submission_date"]).date()
                                > submission_day
                                or datetime.fromisoformat(identity["target_date"]).date() > planned
                            )
                            and _instant(identity["deadline"])
                            == _instant(
                                datetime.combine(
                                    datetime.fromisoformat(identity["submission_date"]).date(),
                                    policy.exit_submission_cutoff,
                                    _ZONE,
                                )
                            )
                            and identity["rules"] == sale["rules"]
                            and Decimal(identity["units"]) == Decimal(sale["units"])
                            and sale["prediction_id"] == buy["prediction_id"]
                            and _instant(exit_receipt["observed_at"])
                            < _instant(sale["submitted_at"])
                            <= _instant(identity["deadline"])
                        ):
                            matching.append((candidate, exit_receipt))
                    if len(matching) != 1:
                        result.update(status="unknown", reason="exit_proof_unavailable")
                    else:
                        prior_exit, prior_receipt = matching[0]
                        result.update(
                            status="paid" if sale["status"] == "paid" else "waiting",
                            reason=None if sale["status"] == "paid" else "exit_settlement_pending",
                            delayed=prior_exit["identity"]["delayed"],
                            exit_id=prior_exit["exit_id"],
                            exit_event_sha256=prior_exit["event_sha256"],
                            exit_receipt_sha256=prior_receipt["sha256"],
                        )
                elif buy["status"] != "confirmed":
                    result["reason"] = "buy_confirmation_pending"
                elif len(lots) != 1 or Decimal(lots[0]["units"]) <= 0:
                    result["reason"] = "buy_lot_unavailable"
                elif local.date() < submission_day:
                    result["reason"] = "fixed_holding_period"
                elif redemption_status in {"closed", "unknown"}:
                    result["reason"] = f"redemption_{redemption_status}"
                elif (
                    fund is None
                    or not fund.rules.redemption_allowed
                    or not rules.redemption_allowed
                ):
                    result["reason"] = "redemption_closed"
                elif fund.rules.model_dump(mode="json") != rules.model_dump(mode="json"):
                    result["reason"] = "fund_rules_changed"
                elif not _session(local.date(), rules):
                    result["reason"] = "fund_session_closed"
                elif local.timetz().replace(tzinfo=None) > policy.exit_submission_cutoff:
                    result["reason"] = "exit_cutoff_passed"
                elif datetime.fromisoformat(lots[0]["available_date"]).date() > local.date():
                    result["reason"] = "redemption_not_available"
                elif latest.get("status") != "available":
                    result["reason"] = "nav_unavailable"
                elif _instant(saved["assembled_at"]).astimezone(_ZONE).date() != local.date():
                    result["reason"] = "batch_not_from_submission_day"
                else:
                    from .shadow_counterfactual_audit import precheck_entry_state

                    checked = precheck_entry_state(
                        state,
                        expected_account_id=scenario["scenario_id"],
                        buy_order_id=buy["order_id"],
                        expected_amount=scenario["scenario"]["amount"],
                        expected_rules=rules,
                        observed_at=current,
                    )
                    if checked["status"] != "verified":
                        raise ValueError(
                            f"counterfactual entry state unverified: {checked['reason']}"
                        )
                    checked_lot = {**lots[0], "units": checked["units_exact"]}
                    event, exit_receipt = _exit_event(
                        session,
                        check,
                        exit_events,
                        exit_receipts,
                        scenario,
                        binding,
                        policy,
                        buy,
                        checked_lot,
                        nav_batch,
                        current,
                    )
                    ident = event["identity"]
                    if _instant(session.clock()) <= _instant(exit_receipt["observed_at"]):
                        raise ValueError("exit receipt time has not passed")
                    intent = AdviceIntent(
                        request_id=f"exit:{scenario['scenario_id']}",
                        fund_code=buy["fund_code"],
                        prediction_id=buy["prediction_id"],
                        execution_date=ident["target_date"],
                        deadline=ident["deadline"],
                        probability=scenario["forecast"]["p_up"],
                        action="sell",
                    )
                    store._record_advice_batch_tx(db, scenario["scenario_id"], [intent])
                    order = store._submit_order_tx(
                        db,
                        scenario["scenario_id"],
                        intent.request_id,
                        buy["fund_code"],
                        "sell",
                        intent.execution_date,
                        rules,
                        units=ident["units"],
                        prediction_id=buy["prediction_id"],
                    )
                    store._resolve_advice_tx(
                        db,
                        scenario["scenario_id"],
                        intent.request_id,
                        status="submitted",
                        reason="fixed_horizon_exit",
                        order_id=order["order_id"],
                    )
                    if _instant(order["submitted_at"]) <= _instant(exit_receipt["observed_at"]):
                        raise ValueError("exit order predates its observation")
                    if _instant(session.clock()) > _instant(intent.deadline):
                        raise ValueError("exit transaction crossed deadline")
                    result.update(
                        status="submitted",
                        reason=None,
                        exit_status=order["status"],
                        exit_order_id=order["order_id"],
                        exit_id=event["exit_id"],
                        exit_event_sha256=event["event_sha256"],
                        exit_receipt_sha256=exit_receipt["sha256"],
                        delayed=ident["delayed"],
                    )
                result.update(
                    schema="shadow_counterfactual_refresh_v1",
                    scenario_key=scenario_key,
                    batch_id=nav_batch["batch_id"],
                    manifest_sha256=nav_batch["manifest"]["sha256"],
                    observed_at=_instant(session.clock()).isoformat(),
                    coverage=coverage.get(buy["fund_code"]),
                    provenance=provenance.get(buy["fund_code"]),
                    entry_timing_status="confirmed" if scenario_key in confirmations else "unknown",
                    independent_time_authentication="unknown",
                    corporate_action_coverage="unknown",
                )
                result["result_sha256"] = directories._digest(result)
                db.execute(
                    f"INSERT INTO {_TABLE} VALUES (?,?)",
                    (nav_batch["batch_id"], json.dumps(result, sort_keys=True)),
                )
                if (
                    nav_batches._read_batch(
                        session, nav_batch, policy.funds, _instant(session.clock())
                    )[0]
                    != saved
                ):
                    raise ValueError("counterfactual NAV batch changed")
                if scenarios._read_order(path, scenario, binding, db=db) != buy:
                    raise ValueError("counterfactual buy order changed during transaction")
                check()
                if path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != (
                    binding["device"],
                    binding["inode"],
                ):
                    raise ValueError("counterfactual store identity changed")
                if result["status"] == "submitted" and _instant(session.clock()) > _instant(
                    event["identity"]["deadline"]
                ):
                    raise ValueError("exit transaction crossed deadline before commit")
                if result["status"] == "submitted":
                    current_fund = session.funds.get(buy["fund_code"])
                    if (
                        redemption_status not in {None, "open"}
                        or result["redemption_status"] != declaration
                        or current_fund is None
                        or not current_fund.rules.redemption_allowed
                        or current_fund.rules.model_dump(mode="json")
                        != rules.model_dump(mode="json")
                    ):
                        raise ValueError("counterfactual redemption status changed before commit")
                db.commit()
                if result["status"] == "submitted":
                    db.execute("BEGIN IMMEDIATE")
                    committed_state = store._load(db, scenario["scenario_id"])
                    committed_orders = [
                        candidate
                        for candidate in committed_state["orders"]
                        if candidate["order_id"] == order["order_id"]
                    ]
                    if committed_orders != [order]:
                        raise ValueError("counterfactual exit order changed after commit")
                    device, inode = paired_store._sync_file_and_directory(path)
                    if (device, inode) != (binding["device"], binding["inode"]):
                        raise ValueError("counterfactual store changed after exit commit")
                    proof = _order_persistence(
                        db,
                        {**scenario, "buy_order_id": buy["order_id"]},
                        result,
                        {**exit_events, event["exit_id"]: event},
                        {**exit_receipts, event["exit_id"]: exit_receipt},
                        exit_observations,
                        exit_confirmations,
                    )
                    observed = _instant(session.clock())
                    observation = {
                        "schema": "shadow_counterfactual_exit_order_observation_v1",
                        "exit_id": event["exit_id"],
                        "event_id": event["event_id"],
                        "event_sha256": event["event_sha256"],
                        "order_id": order["order_id"],
                        "order_submitted_at": order["submitted_at"],
                        "batch_id": nav_batch["batch_id"],
                        "refresh_result_sha256": result["result_sha256"],
                        "observed_at": observed.isoformat(),
                    }
                    observation["sha256"] = directories._digest(observation)
                    session.ledger._append(_OBSERVATIONS, observation)
                    registry._sync(session.ledger, _OBSERVATIONS, check)
                    confirmed = _instant(session.clock())
                    if confirmed < observed:
                        raise ValueError("exit observation clock moved backwards")
                    confirmation = None
                    if confirmed <= _instant(event["identity"]["deadline"]):
                        confirmation = {
                            "schema": "shadow_counterfactual_exit_order_confirmation_v1",
                            "exit_id": event["exit_id"],
                            "event_id": event["event_id"],
                            "event_sha256": event["event_sha256"],
                            "observation_sha256": observation["sha256"],
                            "observed_at": confirmed.isoformat(),
                        }
                        confirmation["sha256"] = directories._digest(confirmation)
                        session.ledger._append(_CONFIRMATIONS, confirmation)
                        registry._sync(session.ledger, _CONFIRMATIONS, check)
                    proof = {
                        "status": "within_deadline" if confirmation else "unknown",
                        "observation": observation,
                        "confirmation": confirmation,
                    }
                    db.rollback()
                else:
                    proof = _order_persistence(
                        db,
                        {**scenario, "buy_order_id": buy["order_id"]},
                        result,
                        exit_events,
                        exit_receipts,
                        exit_observations,
                        exit_confirmations,
                    )
                return {**result, "created": True, "exit_order_persistence": proof}
