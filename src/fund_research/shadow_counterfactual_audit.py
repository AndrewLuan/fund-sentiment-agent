"""只读核验共同影子场景的固定期限模拟净利和资金守恒。

audit_scenario 在周期、Ledger、主账户与绑定影子库锁下复核事前协议、预测、
买单和固定期限卖单证明，重读已登记净值原始批次及其版本链，复用
ledger_net_audit 的 FIFO、费用、到账及已登记分红计算，再核对初始资金、现金、
累计手续费和完全平仓。准时且全部本机证明一致时返回暂定账本标签；延迟退出
单独排除，缺证明或不一致保留 unknown。零净利单列，二分类标签为空。
返回前重读所用计划、场景、退出与净值账本，复核预测、信号及原始行情；
记录或原件在审计期间变化时保留 unknown。

结果仅描述已登记的模拟事件；公司行为覆盖、外部来源真实性及独立时间保持
unknown。该入口只读、不生成订单、不联网、不写案例回执；返回标签需要另行
归档并取得写后观察后才能作为训练标签的可用时间。
"""

import json
import sqlite3
from datetime import datetime
from decimal import Decimal, localcontext

from . import ledger_net_audit as ledger_audit
from . import paired_portfolio_protocol as directories
from . import provisional_paired_refresh as nav_batches
from . import provisional_paired_store as paired_store
from . import provisional_trade_cases as cases
from . import shadow_counterfactual_exit as exits
from . import shadow_counterfactual_protocol as plans
from . import shadow_counterfactual_scenario as scenarios
from . import trusted_model_bytes
from . import versioned_nav_store as versions
from .models import Forecast
from .paper import ALLOCATION_CONTEXT, FundRules, _instant, _offset, _session


def _failure(reason, *, scenario_key):
    return {
        "schema": "shadow_counterfactual_audit_v1",
        "scenario_key": scenario_key,
        "status": "unknown",
        "reason": reason,
        "label": None,
        "binary_label": None,
        "label_available_at": None,
        "accounting": None,
        "corporate_action_coverage": "unknown",
        "price_source_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "included_in_account_win_rate": False,
        "formal_model_authorization": False,
    }


def _store_fingerprint(db, scenario_id):
    """固定受控影子库的场景、账户、请求、批次和数据库结构。"""
    snapshot = {
        "scenario_id": scenario_id,
        "schema": db.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' "
            "ORDER BY type,name,tbl_name"
        ).fetchall(),
        "meta": db.execute("SELECT key,value FROM shadow_meta ORDER BY key").fetchall(),
        "scenarios": db.execute("SELECT id,payload FROM scenarios ORDER BY id").fetchall(),
        "accounts": db.execute("SELECT id,state FROM accounts ORDER BY id").fetchall(),
        "requests": db.execute(
            "SELECT account,request,payload,order_id FROM requests ORDER BY account,request"
        ).fetchall(),
        "refresh_batches": db.execute(
            f"SELECT batch_id,payload FROM {exits._TABLE} ORDER BY batch_id"
        ).fetchall(),
    }
    if [row[0] for row in snapshot["accounts"]] != [scenario_id] or [
        row[0] for row in snapshot["scenarios"]
    ] != [scenario_id]:
        raise ValueError("counterfactual store scope invalid")
    return directories._digest(snapshot)


def precheck_entry_state(
    state, *, expected_account_id, buy_order_id, expected_amount, expected_rules, observed_at
):
    """在调用方持有的影子账户事务内复核买入、份额、规则、费用和现金。"""
    try:
        now = _instant(observed_at)
        rules = FundRules.model_validate(expected_rules).model_dump(mode="json")
        if not isinstance(state, dict) or state.get("account_id") != expected_account_id:
            raise ValueError("counterfactual account identity mismatch")
        orders = state["orders"]
        if len(orders) != 1 or orders[0]["side"] != "buy" or orders[0]["order_id"] != buy_order_id:
            raise ValueError("counterfactual entry order scope invalid")
        buy = orders[0]
        if buy["status"] != "confirmed" or buy["rules"] != rules:
            raise ValueError("counterfactual buy is unconfirmed or rules changed")
        initial = Decimal(str(state["initial_cash"]))
        amount = Decimal(str(buy["amount"]))
        cash = Decimal(str(state["cash"]))
        fees = Decimal(str(state["fees_paid"]))
        expected = Decimal(str(expected_amount))
        if (
            any(
                not item.is_finite() or item < 0 for item in (initial, amount, cash, fees, expected)
            )
            or amount <= 0
        ):
            raise ValueError("counterfactual entry amount invalid")
        if initial != expected or amount != expected:
            raise ValueError("counterfactual entry funding mismatch")
        audited = ledger_audit._audit_shadow_ledger(expected_account_id, state, now)
        if (
            len(audited["batches"]) != 1
            or audited["batches"][0]["buy_order_id"] != buy_order_id
            or audited["batches"][0]["status"] != "holding"
        ):
            raise ValueError("counterfactual FIFO entry audit incomplete")
        lots = [lot for lot in state["lots"] if lot.get("buy_order_id") == buy_order_id]
        if len(lots) != 1:
            raise ValueError("counterfactual entry lot unavailable")
        dividends = state.get("cash_dividends", [])
        if not isinstance(dividends, list) or any(
            item["event"]["fund_code"] != buy["fund_code"] for item in dividends
        ):
            raise ValueError("counterfactual dividend scope invalid")
        with localcontext(ALLOCATION_CONTEXT):
            paid_dividend, dividend_pending = ledger_audit._dividends(
                state, buy["fund_code"], buy_order_id, now
            )
            if cash != initial - amount + paid_dividend or fees != Decimal(str(buy["fee"])):
                raise ValueError("counterfactual entry cash or fees do not reconcile")
            units = Decimal(str(lots[0]["units"]))
            if (
                units <= 0
                or units != Decimal(str(buy["units"]))
                or Decimal(str(lots[0]["cost_remaining_exact"])) != amount
            ):
                raise ValueError("counterfactual entry units or cost mismatch")
        return {
            "status": "verified",
            "reason": None,
            "buy_order_id": buy_order_id,
            "fund_code": buy["fund_code"],
            "units_exact": str(units),
            "cash": str(cash),
            "fees_paid": str(fees),
            "paid_registered_dividends": str(paid_dividend),
            "registered_dividend_pending": dividend_pending,
        }
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        return {"status": "unknown", "reason": f"{type(exc).__name__}: {exc}"}


def _batch_evidence(session, db, policy, scenario_key, now):
    """重读场景保存的每批净值清单，并核验记录及完整版本来源。"""
    tables = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (exits._TABLE,)
    ).fetchone()
    if not tables:
        raise ValueError("counterfactual NAV batches unavailable")
    captures = []
    for batch_id, raw in db.execute(f"SELECT batch_id,payload FROM {exits._TABLE}"):
        result = json.loads(raw)
        manifest_sha = result["manifest_sha256"]
        verified = exits._persisted_result(db, batch_id, scenario_key, manifest_sha)
        if verified != result or _instant(result["observed_at"]) > now:
            raise ValueError("counterfactual batch record invalid")
        directory = session.root / "nav-captures" / batch_id
        manifest = paired_store._read_json(trusted_model_bytes.read_bytes(directory, manifest_sha))
        path = directory / (manifest_sha + ".bin")
        batch = {
            "batch_id": batch_id,
            "manifest": {"path": str(path), "sha256": manifest_sha},
            "results": manifest["results"],
        }
        saved, history, coverage, provenance = nav_batches._read_batch(
            session, batch, policy.funds, now
        )
        if _instant(saved["assembled_at"]) > _instant(result["observed_at"]):
            raise ValueError("counterfactual batch timing invalid")
        captures.append(
            {
                "result": result,
                "history": history,
                "coverage": coverage,
                "provenance": provenance,
                "manifest": batch["manifest"],
            }
        )
    return captures


def _nav_proof(order, fund, captures, latest):
    """精确匹配成交净值、观察时间及当前版本，拒绝被更正的价格。"""
    date = order["execution_date"]
    current = latest.get((fund, date))
    nav = Decimal(str(order["nav"]))
    if current is None or Decimal(current["unit_nav"]) != nav:
        raise ValueError("execution NAV missing or revised")
    matching = []
    for capture in captures:
        result = capture["result"]
        if (
            result["coverage"] != capture["coverage"].get(fund)
            or result["provenance"] != capture["provenance"].get(fund)
            or _instant(result["observed_at"]) < _instant(order["executed_recorded_at"])
        ):
            continue
        for row in capture["history"]:
            if (
                row["fund_code"] == fund
                and str(row["nav_date"]) == date
                and Decimal(str(row["nav"])) == nav
                and _instant(row["observed_at"]) == _instant(order["nav_observed_at"])
            ):
                matching.append(
                    {
                        "batch_id": result["batch_id"],
                        "manifest_sha256": result["manifest_sha256"],
                        "snapshot_sha256": result["coverage"]["source_sha256"],
                        "version_id": current["version_id"],
                        "observed_at": order["nav_observed_at"],
                    }
                )
    if not matching:
        raise ValueError("execution NAV raw proof unavailable")
    return sorted(matching, key=lambda item: item["batch_id"])[0]


def _accounting(state, audit, buy, sale):
    """按 PaperStore 的 Decimal 口径重算现金、费用与已登记分红。"""
    with localcontext(ALLOCATION_CONTEXT):
        initial = Decimal(str(state["initial_cash"]))
        cash = Decimal(str(state["cash"]))
        fees = Decimal(str(state["fees_paid"]))
        amount = Decimal(str(buy["amount"]))
        proceeds = Decimal(str(sale["proceeds"]))
        buy_fee, sale_fee = Decimal(str(buy["fee"])), Decimal(str(sale["fee"]))
        dividends = state.get("cash_dividends", [])
        if not isinstance(dividends, list) or any(
            item["event"]["fund_code"] != buy["fund_code"] or item["status"] != "paid"
            for item in dividends
        ):
            raise ValueError("dividend coverage or payment unavailable")
        dividend = sum((Decimal(str(item["amount_exact"])) for item in dividends), Decimal(0))
        if any(
            not value.is_finite() or value < 0
            for value in (initial, cash, fees, amount, proceeds, buy_fee, sale_fee, dividend)
        ):
            raise ValueError("account amount invalid")
        expected_cash = initial - amount + proceeds + dividend
        if cash != expected_cash or fees != buy_fee + sale_fee:
            raise ValueError("cash or recorded fees do not reconcile")
        profit = Decimal(audit["ledger_profit_exact"])
        if profit != proceeds + dividend - amount or cash - initial != profit:
            raise ValueError("net profit does not reconcile with cash")
        return {
            "initial_cash": str(initial),
            "buy_amount": str(amount),
            "buy_fee": str(buy_fee),
            "sale_net_proceeds": str(proceeds),
            "sale_fee": str(sale_fee),
            "paid_registered_dividends": str(dividend),
            "cash": str(cash),
            "fees_paid": str(fees),
            "net_profit": str(profit),
        }


def audit_scenario(session, *, scenario_key):
    """在一致视图中返回暂定固定期限标签或明确 unknown。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            scene_records = scenarios._read(session.ledger, now)
            scene_events, scene_receipts, bindings, scene_observations, scene_confirmations = (
                scene_records
            )
            event = scene_events.get(scenario_key)
            receipt = scene_receipts.get(scenario_key)
            binding = bindings.get(scenario_key)
            entry_obs = scene_observations.get(scenario_key)
            entry_confirm = scene_confirmations.get(scenario_key)
            if (
                event is None
                or receipt is None
                or binding is None
                or entry_obs is None
                or entry_confirm is None
            ):
                raise ValueError("scenario entry proof incomplete")
            plan_records = plans._records(session.ledger, now)
            plan = plans.read_plan(session, event["identity"]["plan_id"])
            if (
                plan["timing_status"] != "before_start"
                or plan["event_sha256"] != event["plan_event_sha256"]
                or plan["durability_receipt"]["receipt_sha256"] != event["plan_receipt_sha256"]
                or plan["confirmation"]["confirmation_sha256"] != event["plan_confirmation_sha256"]
            ):
                raise ValueError("counterfactual plan proof incomplete")
            policy = plans.parse_protocol(plan["protocol"])
            plan_events, _, _ = plan_records
            plan_identity = plan_events[plan["plan_id"]]["identity"]
            plan_context = {
                "policy": policy,
                "receipt": plan["durability_receipt"],
                "confirmation": plan["confirmation"],
                "model": plan_identity["model"],
            }
            exit_records = exits._exit_records(session.ledger, now)
            exit_events, exit_receipts, exit_observations, exit_confirmations = exit_records
            for name in (
                scenarios._EVENTS,
                scenarios._RECEIPTS,
                scenarios._BINDINGS,
                scenarios._OBSERVATIONS,
                scenarios._CONFIRMATIONS,
                exits._EVENTS,
                exits._RECEIPTS,
                exits._OBSERVATIONS,
                exits._CONFIRMATIONS,
            ):
                if session.ledger._read(name):
                    from . import provisional_comparison_registry as registry

                    registry._sync(session.ledger, name, check)
            path = session.root / "shadow-counterfactual" / f"{event['scenario_id']}.sqlite3"
            with (
                cases._reserve_account(session),
                scenarios._bound_database(path, binding, write=True) as (db, check_database),
            ):
                scenarios._verify_historical(session, plan_context, event, now, check)
                if [row[0] for row in db.execute("SELECT id FROM accounts")] != [
                    event["scenario_id"]
                ]:
                    raise ValueError("counterfactual account scope invalid")
                buy = scenarios._read_order(path, event, binding, db=db)
                if (
                    buy is None
                    or entry_obs["order_id"] != buy["order_id"]
                    or entry_obs["order_submitted_at"] != buy["submitted_at"]
                ):
                    raise ValueError("scenario buy proof unavailable")
                forecast = Forecast.model_validate(event["forecast"])
                fund = policy.funds.get(forecast.fund_code)
                if (
                    fund is None
                    or forecast.method_id != policy.nav_method_id
                    or forecast.p_up < policy.buy_threshold
                    or forecast.target_nav_date > policy.end_date
                    or _instant(forecast.information_cutoff) < _instant(policy.start_at)
                    or _instant(forecast.information_cutoff)
                    <= _instant(plan["confirmation"]["confirmed_at"])
                    or event["scenario"]["amount"] != str(fund.amount)
                    or event["scenario"]["rules"] != fund.rules.model_dump(mode="json")
                    or event["scenario"]["identity"]["method_id"] != policy.nav_method_id
                    or buy["fund_code"] != forecast.fund_code
                    or buy["execution_date"] != forecast.target_nav_date.isoformat()
                    or buy["prediction_id"] != forecast.prediction_id
                ):
                    raise ValueError("scenario prediction does not match frozen plan")
                if not (
                    _instant(receipt["observed_at"]) < _instant(buy["submitted_at"])
                    and _instant(binding["observed_at"])
                    < _instant(buy["submitted_at"])
                    <= _instant(entry_obs["observed_at"])
                    <= _instant(entry_confirm["observed_at"])
                    <= _instant(event["deadline"])
                ):
                    raise ValueError("scenario entry timing unavailable")
                state = json.loads(
                    db.execute(
                        "SELECT state FROM accounts WHERE id=?", (event["scenario_id"],)
                    ).fetchone()[0]
                )
                store_sha256 = _store_fingerprint(db, event["scenario_id"])
                orders = state["orders"]
                if len(orders) != 2 or sum(order["side"] == "buy" for order in orders) != 1:
                    raise ValueError("scenario requires one buy and one sell")
                sale = next(order for order in orders if order["side"] == "sell")
                if buy["status"] != "confirmed" or sale["status"] != "paid":
                    raise ValueError("buy confirmation or sale payment pending")
                lots = [lot for lot in state["lots"] if lot.get("buy_order_id") == buy["order_id"]]
                if (
                    len(lots) != 1
                    or Decimal(lots[0]["units"]) != 0
                    or Decimal(lots[0]["cost_remaining_exact"]) != 0
                ):
                    raise ValueError("scenario holding not fully closed")
                candidates = [
                    item
                    for item in exit_events.values()
                    if item["identity"]["scenario_key"] == scenario_key
                    and item["identity"]["target_date"] == sale["execution_date"]
                    and item["exit_id"] in exit_observations
                    and exit_observations[item["exit_id"]]["order_id"] == sale["order_id"]
                ]
                if len(candidates) != 1:
                    raise ValueError("scenario exit proof unavailable or ambiguous")
                exit_event = candidates[0]
                exit_id = exit_event["exit_id"]
                exit_receipt = exit_receipts.get(exit_id)
                if (
                    exit_receipt is None
                    or exit_id not in exit_observations
                    or exit_id not in exit_confirmations
                ):
                    raise ValueError("scenario exit persistence proof incomplete")
                planned = _offset(
                    datetime.fromisoformat(buy["execution_date"]).date(),
                    policy.holding_sessions,
                    policy.funds[buy["fund_code"]].rules,
                )
                identity = exit_event["identity"]
                submission_day = datetime.fromisoformat(identity["submission_date"]).date()
                expected_submission = exits._previous_session(planned, fund.rules)
                expected_target = _offset(submission_day, 1, fund.rules)
                expected_delayed = submission_day > expected_submission or expected_target > planned
                if (
                    identity["scenario_event_sha256"] != event["event_sha256"]
                    or identity["store_binding_sha256"] != binding["sha256"]
                    or identity["buy_order_id"] != buy["order_id"]
                    or identity["fund_code"] != buy["fund_code"]
                    or identity["planned_exit_date"] != planned.isoformat()
                    or identity["planned_submission_date"] != expected_submission.isoformat()
                    or not _session(submission_day, fund.rules)
                    or identity["target_date"] != expected_target.isoformat()
                    or identity["delayed"] is not expected_delayed
                    or _instant(identity["deadline"])
                    != _instant(
                        datetime.combine(submission_day, policy.exit_submission_cutoff, exits._ZONE)
                    )
                    or identity["rules"]
                    != policy.funds[buy["fund_code"]].rules.model_dump(mode="json")
                    or sale["rules"] != identity["rules"]
                    or Decimal(identity["units"]) != Decimal(sale["units"])
                ):
                    raise ValueError("scenario exit frozen identity mismatch")
                submission = exits._persisted_result(
                    db, identity["batch_id"], scenario_key, identity["manifest_sha256"]
                )
                if submission is None or submission["exit_order_id"] != sale["order_id"]:
                    raise ValueError("scenario exit submission result unavailable")
                persistence = exits._order_persistence(
                    db,
                    {**event, "buy_order_id": buy["order_id"]},
                    submission,
                    exit_events,
                    exit_receipts,
                    exit_observations,
                    exit_confirmations,
                )
                if persistence["status"] != "within_deadline":
                    raise ValueError("scenario exit persistence timing unknown")
                audit = ledger_audit._audit_shadow_ledger(event["scenario_id"], state, now)
                if len(audit["batches"]) != 1 or audit["batches"][0]["status"] != "completed":
                    raise ValueError("scenario FIFO or payment audit incomplete")
                accounting = _accounting(state, audit["batches"][0], buy, sale)
                nav_ledger = {
                    name: session.ledger._read(name)
                    for name in (versions._EVENTS, versions._RECEIPTS, versions._ABORTS)
                }
                captures = _batch_evidence(session, db, policy, scenario_key, now)
                _, latest, _ = versions._validate_chain(session.ledger)
                nav_proofs = {
                    "buy": _nav_proof(buy, buy["fund_code"], captures, latest),
                    "sell": _nav_proof(sale, sale["fund_code"], captures, latest),
                }
                delayed = (
                    identity["delayed"] is not False
                    or sale["execution_date"] != planned.isoformat()
                )
                profit = Decimal(accounting["net_profit"])
                label = "positive" if profit > 0 else "negative" if profit < 0 else "zero"
                final_now = _instant(session.clock())
                if (
                    plans._records(session.ledger, final_now) != plan_records
                    or scenarios._read(session.ledger, final_now) != scene_records
                    or exits._exit_records(session.ledger, final_now) != exit_records
                ):
                    raise ValueError("counterfactual proof ledger changed during audit")
                if any(
                    session.ledger._read(name) != records for name, records in nav_ledger.items()
                ):
                    raise ValueError("counterfactual NAV ledger changed during audit")
                scenarios._verify_historical(session, plan_context, event, final_now, check)
                if scenarios._read_order(path, event, binding, db=db) != buy:
                    raise ValueError("counterfactual buy changed during audit")
                final_captures = _batch_evidence(session, db, policy, scenario_key, final_now)
                _, final_latest, _ = versions._validate_chain(session.ledger)
                if final_captures != captures or final_latest != latest:
                    raise ValueError("counterfactual NAV evidence changed during audit")
                final_proofs = {
                    "buy": _nav_proof(buy, buy["fund_code"], final_captures, final_latest),
                    "sell": _nav_proof(sale, sale["fund_code"], final_captures, final_latest),
                }
                if final_proofs != nav_proofs:
                    raise ValueError("counterfactual NAV proofs changed during audit")
                if _store_fingerprint(db, event["scenario_id"]) != store_sha256:
                    raise ValueError("counterfactual store changed during audit")
                scenarios._verify_historical(
                    session, plan_context, event, _instant(session.clock()), check
                )
                if (
                    plans._records(session.ledger, _instant(session.clock())) != plan_records
                    or scenarios._read(session.ledger, _instant(session.clock())) != scene_records
                    or exits._exit_records(session.ledger, _instant(session.clock()))
                    != exit_records
                    or any(
                        session.ledger._read(name) != records
                        for name, records in nav_ledger.items()
                    )
                ):
                    raise ValueError("counterfactual evidence changed during audit")
                check_database()
                check()
                return {
                    "schema": "shadow_counterfactual_audit_v1",
                    "scenario_key": scenario_key,
                    "status": "excluded_delayed" if delayed else "observed",
                    "reason": "exit_delayed" if delayed else None,
                    "label": None if delayed else label,
                    "binary_label": None if delayed or not profit else int(profit > 0),
                    "label_quality": "provisional_shadow_registered_ledger",
                    "label_target": policy.fixed_horizon_label_target,
                    "label_available_at": None,
                    "archive_required_for_training": True,
                    "observed_at": _instant(session.clock()).isoformat(),
                    "accounting": accounting,
                    "nav_proofs": nav_proofs,
                    "state_sha256": directories._digest(state),
                    "store_sha256": store_sha256,
                    "plan_id": plan["plan_id"],
                    "plan_event_sha256": plan["event_sha256"],
                    "plan_confirmation_sha256": plan["confirmation"]["confirmation_sha256"],
                    "scenario_id": event["scenario_id"],
                    "scenario_event_sha256": event["event_sha256"],
                    "scenario_receipt_sha256": receipt["sha256"],
                    "store_binding_sha256": binding["sha256"],
                    "fund_code": forecast.fund_code,
                    "prediction_id": forecast.prediction_id,
                    "forecast_sha256": directories._digest(event["forecast"]),
                    "information_cutoff": forecast.information_cutoff.isoformat(),
                    "target_nav_date": forecast.target_nav_date.isoformat(),
                    "method_id": forecast.method_id,
                    "candidate_model_id": policy.candidate_model_id,
                    "buy_order_id": buy["order_id"],
                    "sell_order_id": sale["order_id"],
                    "sell_execution_date": sale["execution_date"],
                    "entry_observation_sha256": entry_obs["sha256"],
                    "entry_confirmation_sha256": entry_confirm["sha256"],
                    "exit_id": exit_id,
                    "exit_observation_sha256": exit_observations[exit_id]["sha256"],
                    "exit_confirmation_sha256": exit_confirmations[exit_id]["sha256"],
                    "corporate_action_coverage": "unknown",
                    "price_source_authentication": "unknown",
                    "independent_time_authentication": "unknown",
                    "included_in_account_win_rate": False,
                    "formal_model_authorization": False,
                }
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        ArithmeticError,
        AttributeError,
        StopIteration,
        sqlite3.Error,
    ) as exc:
        return _failure(f"{type(exc).__name__}: {exc}", scenario_key=scenario_key)
