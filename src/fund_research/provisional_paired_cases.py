"""只读审计受控配对账户的逐买入批次。

audit_paired_cases 固定主账户保留锁、配对数据库事务和 Ledger 锁，核验事前控制绑定，
复用 ledger_net_audit 的 FIFO、费用、确认、到账和分红核心。_order_proof 将每笔
买卖订单与冻结的每日决定、写后观察、预测、账户建议及 SQLite 请求关联；同一基金
任一订单关联未知时，该基金各批次保持 unresolved。无预测的到期清算订单关联
事前条款、账户绑定、清算证明与完整请求，支持全仓和 FIFO 逐批两种清算方式。
复核使用真实本机观察时间。
_nav_proof 将已成交订单关联到账户快照对应的历史净值批次、原件和版本回执；
返回前再次核验已使用证明、账本内容和控制绑定，变化时拒绝返回结果。
依赖 provisional_paired_daily 的事件读取与已提交结果校验；不创建决定、案例回执、
预测、订单或状态转换。输出属于本机暂定模拟研究，来源与公司行为覆盖保持未知，
配对账户不会纳入主账户胜率。调用者不得把结果当作跨策略共同标签或晋升依据。
固定期限载体由 fixed_horizon_paired_cases 负责策略、动作、信号和清算证明；
本入口按事前 claim 分派，保留旧配对协议的原有审计路径。
"""

from collections import Counter
from decimal import Decimal
from pathlib import Path

from . import ledger_net_audit, trusted_model_bytes
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_policy as comparison
from . import provisional_liquidation_terms as terms
from . import provisional_paired_control as control
from . import provisional_paired_daily as daily
from . import provisional_paired_liquidation as liquidation
from . import provisional_paired_live_evaluation as live_evaluation
from . import provisional_paired_lot_liquidation as lot_liquidation
from . import provisional_paired_refresh as refresh
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from . import sentiment_forecast_intent as forecasts
from . import versioned_nav_store as versions
from .paper import _instant


def _liquidation_proofs(session, db, view, protocol, binding, now, check):
    """读取事前条款与订单证明，保持数据库只读并核验完整请求。"""
    protocol_id = protocol["protocol_id"]
    _, protocols, protocol_receipts = terms._protocol(session, protocol_id, now)
    old_events, old_receipts = terms._records(session.ledger, protocols, protocol_receipts, now)
    lot_events, lot_receipts = lot_liquidation._records(session, protocols, protocol_receipts, now)
    old, lot = old_events.get(protocol_id), lot_events.get(protocol_id)
    if bool(old) == bool(lot):
        raise ValueError("liquidation terms unavailable or conflicting")
    event = old or lot
    receipt = (old_receipts if old else lot_receipts).get(protocol_id)
    if (
        receipt is None
        or event["identity"]["binding_sha256"] != binding["binding"]["sha256"]
        or _instant(event["recorded_at"]) < _instant(binding["binding"]["recorded_at"])
    ):
        raise ValueError("liquidation terms receipt or binding unavailable")
    if lot and not lot_liquidation._generic_complete(
        session, protocols[protocol_id], event, receipt, now
    ):
        raise ValueError("liquidation terms completion unavailable")
    version = "v1" if old else "v2"
    module = liquidation if old else lot_liquidation
    terms._require_auto_plan(session, protocol_id, version, event["identity"]["terms"], now, check)
    columns = db.execute(f"PRAGMA table_info({module._TABLE})").fetchall()
    if [(row[1], row[2], row[5]) for row in columns] != [
        ("request_id", "TEXT", 1),
        ("payload", "TEXT", 0),
    ]:
        raise ValueError("liquidation proof table unavailable or invalid")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (module._TABLE,)
    ).fetchone():
        raise ValueError("liquidation proof trigger invalid")
    grouped = module._proofs(db, view, protocol_id, event, receipt, now)
    items = (
        list(grouped.values()) if old else [item for group in grouped.values() for item in group]
    )
    result = {}
    for item in items:
        proof, order = item["proof"], item["order"]
        identity = proof["identity"]
        rows = db.execute(
            "SELECT payload,order_id FROM requests WHERE account=? AND request=?",
            (identity["account_id"], identity["request_id"]),
        ).fetchall()
        if len(rows) != 1 or rows[0][1] != order["order_id"]:
            raise ValueError("liquidation request unavailable")
        request = paired._read_json(rows[0][0])
        if any(
            request.get(key) != order.get(key)
            for key in (
                "fund_code",
                "side",
                "execution_date",
                "prediction_id",
                "rules",
                "amount",
                "units",
            )
        ):
            raise ValueError("liquidation request mismatch")
        key = (identity["account_id"], order["order_id"])
        if key in result:
            raise ValueError("liquidation order proof ambiguous")
        result[key] = {
            "kind": "liquidation_" + version,
            "terms_id": event["terms_id"],
            "terms_event_sha256": event["sha256"],
            "terms_receipt_sha256": receipt["sha256"],
            "liquidation_order_sha256": proof["payload_sha256"],
            "order_id": order["order_id"],
            "request_id": identity["request_id"],
        }
    return result


def _order_proof(session, db, view, protocol, event, receipt, state, order, now):
    """校验一笔订单与已冻结双臂动作的身份、时间和建议关联。"""
    identity = event["identity"]
    if (
        event["kind"] != "action"
        or receipt is None
        or identity["protocol_id"] != protocol["protocol_id"]
        or identity["store_sha256"] != view["identity_sha256"]
        or identity["fund_code"] != order["fund_code"]
        or identity["target_date"] != order["execution_date"]
        or identity["prediction_id"] != order["prediction_id"]
        or order["rules"] != protocol["protocol"]["funds"][order["fund_code"]]["rules"]
        or event["decision"]["protocol_event_sha256"] != protocol["event_sha256"]
        or event["decision"]["protocol_receipt_sha256"]
        != protocol["durability_receipt"]["receipt_sha256"]
    ):
        raise ValueError("daily order identity mismatch")
    result = daily._prior_result(db, event, view)
    arm = state["policy"]["arm"]
    if result is None or result["status"] != "applied":
        raise ValueError("daily order result unavailable")
    item = result["arms"][arm]
    advice, intent = item["advice"], item["intent"]
    resolution = advice.get("result") or {}
    if (
        item["account_id"] != state["account_id"]
        or advice.get("status") != "submitted"
        or resolution.get("status") != "submitted"
        or resolution.get("order_id") != order["order_id"]
        or intent["action"] != order["side"]
        or not _instant(event["recorded_at"])
        <= _instant(receipt["observed_at"])
        < _instant(advice["recorded_at"])
        <= _instant(order["submitted_at"])
        <= _instant(event["deadline"])
        or not _instant(order["submitted_at"]) <= _instant(resolution["recorded_at"]) <= now
    ):
        raise ValueError("daily order advice or timing mismatch")
    rows = db.execute(
        "SELECT request,payload,order_id FROM requests WHERE account=? AND request=?",
        (state["account_id"], intent["request_id"]),
    ).fetchall()
    if len(rows) != 1 or rows[0][2] != order["order_id"]:
        raise ValueError("daily order request unavailable")
    request = paired._read_json(rows[0][1])
    if any(
        request.get(key) != order.get(key)
        for key in ("fund_code", "side", "execution_date", "prediction_id", "rules", "amount")
    ) or request.get("units") != (order.get("units") if order["side"] == "sell" else None):
        raise ValueError("daily order request mismatch")
    linked = forecasts.verify_forecast_prediction(
        session.ledger,
        session.paper,
        intent_id=identity["intent_id"],
        prediction_id=identity["prediction_id"],
    )
    proof = linked["persistence_observation"]
    frozen = event["decision"]["comparison"]
    if (
        proof is None
        or linked["prediction_persistence_status"] != "within_deadline"
        or proof != event["decision"]["forecast_observation"]
        or _instant(proof["observed_at"]) >= _instant(frozen["observed_at"])
        or _instant(frozen["observed_at"]) > _instant(event["recorded_at"])
    ):
        raise ValueError("daily forecast proof unavailable")
    uses_signal = (
        frozen["baseline_action"] == "buy" and frozen["signal_status"] == "signal_available"
    )
    signal = daily._signal(session.ledger, identity["signal_id"], now) if uses_signal else None
    computed = comparison.compare_actions(
        protocol["protocol"],
        linked["prediction"],
        signal=signal,
        model_status={
            "model_id": protocol["protocol"]["candidate_model_id"],
            "status": "available",
        },
        observed_at=frozen["observed_at"],
    )
    if uses_signal:
        if (
            signal is None
            or signal["event_sha256"] != event["decision"]["signal_event_sha256"]
            or signal["durability_receipt"]["receipt_sha256"]
            != event["decision"]["signal_receipt_sha256"]
        ):
            raise ValueError("daily signal proof unavailable")
    else:
        if frozen["candidate_action"] != frozen["baseline_action"] or (
            frozen["baseline_action"] == "buy" and frozen["net_profit_probability"] is not None
        ):
            raise ValueError("invalid NAV fallback")
        for key in ("signal_status", "signal_id", "net_profit_probability", "candidate_reason"):
            computed[key] = frozen[key]
    if computed != frozen:
        raise ValueError("daily action proof mismatch")
    return {
        "decision_id": event["decision_id"],
        "decision_event_sha256": event["event_sha256"],
        "decision_receipt_sha256": receipt["receipt_sha256"],
        "prediction_id": identity["prediction_id"],
        "order_id": order["order_id"],
        "request_id": intent["request_id"],
    }


def _nav_proof(session, batches, protocol, state, order, now):
    """定位实际成交所在的已保存批次，并核验基金成交价及版本回执。"""
    fields = (
        "order_id",
        "fund_code",
        "side",
        "execution_date",
        "nav",
        "nav_observed_at",
        "executed_recorded_at",
    )
    arm = state["policy"]["arm"]
    for item in batches.values():
        try:
            if (
                item["protocol_id"] != protocol["protocol_id"]
                or _instant(item["observed_at"]) < _instant(order["executed_recorded_at"])
                or _instant(item["observed_at"]) < _instant(protocol["protocol"]["start_at"])
            ):
                continue
            prior_state = item["accounts"][arm]
            if prior_state["account_id"] != state["account_id"]:
                continue
            matching = [
                candidate
                for candidate in prior_state["orders"]
                if candidate.get("order_id") == order["order_id"]
            ]
            if len(matching) != 1 or any(
                matching[0].get(field) != order.get(field) for field in fields
            ):
                continue
            live_evaluation._verified_observation(session, item, protocol["protocol"]["funds"], now)
            manifest = paired._read_json(
                trusted_model_bytes.read_bytes(
                    session.root / "nav-captures" / item["batch_id"], item["manifest"]["sha256"]
                )
            )
            batch = {
                "batch_id": item["batch_id"],
                "manifest": item["manifest"],
                "results": manifest["results"],
            }
            _, history, _, provenance = refresh._read_batch(
                session, batch, protocol["protocol"]["funds"], _instant(item["observed_at"])
            )
            matches = [
                row
                for row in history
                if row["fund_code"] == order["fund_code"]
                and row["nav_date"] == order["execution_date"]
                and _instant(row["observed_at"]) == _instant(order["nav_observed_at"])
                and Decimal(str(row["nav"])) == Decimal(order["nav"])
            ]
            if len(matches) != 1:
                continue
            source = provenance[order["fund_code"]]
            committed, _, _ = versions._validate_chain(session.ledger)
            nav_event = next(
                event for event in committed if event["event_id"] == source["event_id"]
            )
            nav_version = next(
                row
                for row in nav_event["rows"]
                if row["fund_code"] == order["fund_code"]
                and row["nav_date"] == order["execution_date"]
            )
            return {
                "batch_id": item["batch_id"],
                "event_id": source["event_id"],
                "event_sha256": source["event_sha256"],
                "receipt_id": source["receipt_id"],
                "receipt_sha256": source["receipt_sha256"],
                "version_id": nav_version["version_id"],
                "snapshot_path": source["snapshot_path"],
            }
        except (
            KeyError,
            TypeError,
            ValueError,
            OSError,
            ArithmeticError,
            StopIteration,
            AttributeError,
        ):
            continue
    raise ValueError("verified execution NAV batch unavailable")


def audit_paired_cases(session, path):
    """审计一个已控制绑定的双臂专库，返回逐臂批次及未知原因。"""
    from . import fixed_horizon_paired_guard as fixed_guard

    with session.lock, session.ledger.lock:
        claims = fixed_guard._claims(session.ledger, _instant(session.clock()))
        if Path(path).stem in claims:
            from . import fixed_horizon_paired_cases as fixed_cases

            return fixed_cases.audit_fixed_paired_cases(session, path)
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check_ledger,
    ):
        now = _instant(session.clock())
        with (
            cases._reserve_account(session) as reserved,
            refresh._database(path, session.clock) as (db, view, check_database),
        ):
            db.execute("PRAGMA query_only = ON")
            protocol_id = refresh._protocol(session, view, now)
            fixed_guard.require_legacy_carrier(session, db, protocol_id)
            binding = control.verify_controlled_binding(
                session, path, protocol_id, reserved_account=reserved, db=db
            )
            if binding["timing_status"] != "before_start":
                raise ValueError("paired binding was not established before start")
            protocol = binding["protocol"]
            events, receipts = daily._read_events(session.ledger, now)
            if events:
                daily._sync(session.ledger, daily._EVENTS, check_ledger)
            if receipts:
                daily._sync(session.ledger, daily._RECEIPTS, check_ledger)
            nav_ledger = {
                name: session.ledger._read(name)
                for name in (versions._EVENTS, versions._RECEIPTS, versions._ABORTS)
            }
            try:
                batches = refresh._batch_rows(db, view["identity_sha256"])
            except (KeyError, TypeError, ValueError, OSError, ArithmeticError):
                batches = {}
            columns = db.execute(f"PRAGMA table_info({daily._TABLE})").fetchall()
            expected_columns = [
                ("protocol_id", 1),
                ("target_date", 2),
                ("fund_code", 3),
                ("payload", 0),
            ]
            if (columns and [(row[1], row[5]) for row in columns] != expected_columns) or (
                not columns and any(state["orders"] for state in view["accounts"].values())
            ):
                raise ValueError("paired daily results unavailable or invalid")
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (daily._TABLE,)
            ).fetchone():
                raise ValueError("paired daily results trigger invalid")
            arms, verified_orders = {}, []
            for state in view["accounts"].values():
                account = state["account_id"]
                arm = state["policy"]["arm"]
                audit = ledger_net_audit._audit_paired_ledger(account, state, now)
                failures, proofs = {}, {}
                for order in state["orders"]:
                    try:
                        event = None
                        if order["prediction_id"] is None:
                            proven = _liquidation_proofs(
                                session, db, view, protocol, binding, now, check_ledger
                            )
                            order_proof = proven[(account, order["order_id"])]
                        else:
                            decision_id = directories._digest(
                                [protocol_id, order["execution_date"], order["fund_code"]]
                            )
                            event = events[decision_id]
                            order_proof = _order_proof(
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
                            order_proof["nav_proof"] = _nav_proof(
                                session, batches, protocol, state, order, now
                            )
                        proofs[order["order_id"]] = order_proof
                        verified_orders.append(
                            (
                                event,
                                receipts.get(event["event_id"]) if event else None,
                                state,
                                order,
                                order_proof,
                            )
                        )
                    except (KeyError, TypeError, ValueError, OSError, ArithmeticError) as exc:
                        failures.setdefault(order["fund_code"], []).append(
                            f"{order['order_id']}: {type(exc).__name__}: {exc}"
                        )
                for batch in audit["batches"]:
                    if batch["fund_code"] in failures:
                        batch.update(
                            status="unresolved",
                            ledger_profit_exact=None,
                            reasons=batch["reasons"] + failures[batch["fund_code"]],
                        )
                    batch["buy_proof"] = proofs.get(batch["buy_order_id"])
                    batch["order_proofs"] = [
                        proofs[order["order_id"]]
                        for order in state["orders"]
                        if order["fund_code"] == batch["fund_code"] and order["order_id"] in proofs
                    ]
                counts = Counter(batch["status"] for batch in audit["batches"])
                audit["summary"] = {
                    "completed": counts["completed"],
                    "profitable": sum(
                        Decimal(batch["ledger_profit_exact"]) > 0
                        for batch in audit["batches"]
                        if batch["status"] == "completed"
                    ),
                    "holding": counts["holding"],
                    "pending_payment": counts["pending_payment"],
                    "unresolved": counts["unresolved"],
                }
                arms[arm] = audit
            final_binding = control.verify_controlled_binding(
                session, path, protocol_id, reserved_account=reserved, db=db
            )
            if final_binding["timing_status"] != "before_start" or any(
                final_binding[key] != binding[key]
                for key in ("binding", "plan", "plan_observation")
            ):
                raise ValueError("paired control proof changed during audit")
            final_events, final_receipts = daily._read_events(
                session.ledger, _instant(session.clock())
            )
            if final_events != events or final_receipts != receipts:
                raise ValueError("paired daily records changed during audit")
            if any(session.ledger._read(name) != records for name, records in nav_ledger.items()):
                raise ValueError("NAV version ledger changed during audit")
            for event, receipt, state, order, original in verified_orders:
                if event is None:
                    proof = _liquidation_proofs(
                        session,
                        db,
                        view,
                        protocol,
                        binding,
                        _instant(session.clock()),
                        check_ledger,
                    )[(state["account_id"], order["order_id"])]
                else:
                    proof = _order_proof(
                        session, db, view, protocol, event, receipt, state, order, now
                    )
                if order["status"] != "pending":
                    proof["nav_proof"] = _nav_proof(session, batches, protocol, state, order, now)
                if proof != original:
                    raise ValueError("paired order proof changed during audit")
            if daily._read_events(session.ledger, _instant(session.clock())) != (events, receipts):
                raise ValueError("paired daily records changed during audit")
            if any(session.ledger._read(name) != records for name, records in nav_ledger.items()):
                raise ValueError("NAV version ledger changed during audit")
            last_binding = control.verify_controlled_binding(
                session, path, protocol_id, reserved_account=reserved, db=db
            )
            if last_binding["timing_status"] != "before_start" or any(
                last_binding[key] != binding[key] for key in ("binding", "plan", "plan_observation")
            ):
                raise ValueError("paired control proof changed during audit")
            check_ledger()
            check_database()
            return {
                "schema": "provisional_paired_cases_v1",
                "protocol_id": protocol_id,
                "observed_at": now.isoformat(),
                "scope": "provisional_paired_simulation",
                "identity_authentication": "local_controlled_records",
                "independent_time_authentication": "unknown",
                "corporate_action_coverage": "unknown",
                "price_source_authentication": "unknown",
                "included_in_account_win_rate": False,
                "formal_model_authorization": False,
                **lot_liquidation._observation_boundary(protocol),
                "arms": arms,
            }
