# 功能概述：将模拟账本中已完成的买入批次关联到前向预测及冻结周期。
# 主要职责：audit_workflow 在周期锁、账本锁与 SQLite 一致视图下，复用 ledger_net_audit、
# AdviceIntent、Forecast、预测依赖及行情校验；逐批核对建议、请求、订单及预测身份与时序。
# cycle_verifier 是调用方注入的只读校验器，接收 account、prediction、intent、order；
# 它返回 {"cycle": 已校验周期记录, "application_verified": bool} 或 None。周期记录须有
# context、event.recorded_at、receipt.observed_at 和 proof.completed_at；v2 周期还使用
# proof_observation.observed_at 判断已持久化证明的本机时序，v1 认证时序保持 unknown；舆情账户
# 还须核验当轮申请清单。买入及所有参与平仓的卖出均须分别绑定各自的证据；
# 保留调用方声明的原始关联，cycle_order_authentication 单独列出严格先后状态。
# 代码库关系：复用 trade_cases 所采用的账户视图、依赖和行情验证入口；未连接真实提醒，
# 周期回执认证由调用方的 verifier 负责。缺 verifier、历史原始证据或任何冲突时保留未知。
# 输入输出与副作用：只读既有账户及账本，不采集、不交易、不通知；结果中的关联状态是
# verifier 的声明，净收益为已登记模拟账本暂定值，来源和公司行为完整性保持未知。

from collections import Counter
from decimal import Decimal
from hashlib import sha256

from . import forward_cycle_registry as cycles
from .context_adjustment import validate_adjustment
from .daily_supervision import read_account_snapshots
from .ledger_net_audit import audit_ledger
from .live import ACCOUNT_NAMES
from .models import Forecast, Method
from .nav_snapshot_csv import parse_nav_snapshot_csv
from .paired_action_rules import nav_intent
from .paper import AdviceIntent, _instant
from .trade_research import _digest


def _check_cycle(proof, account, prediction, intent, order, baseline, policy):
    if not isinstance(proof, dict) or not isinstance(proof.get("cycle"), dict):
        raise ValueError("cycle proof unavailable")
    cycle = proof["cycle"]
    context = cycle["context"]
    receipt = _instant(cycle["receipt"]["observed_at"])
    recorded = _instant(cycle["event"]["recorded_at"])
    completed = _instant(cycle["proof"]["completed_at"])
    cutoff = _instant(context["information_cutoff"])
    if not recorded <= receipt <= completed < prediction.issued_at <= prediction.deadline:
        raise ValueError("cycle proof timing mismatch")
    cycle_order = cycles.cycle_order_authentication(cycle, prediction.issued_at)
    if (
        context["base_nav_date"] != prediction.base_nav_date.isoformat()
        or context["target_nav_date"] != prediction.target_nav_date.isoformat()
        or _instant(context["deadline"]) != prediction.deadline
        or context["snapshot_sha256"] != prediction.data_snapshot_sha256
        or cutoff > prediction.information_cutoff
        or context["funds"] != policy["rules"]
        or set(context["funds"]) != set(policy["funds"])
        or context["funds"].get(prediction.fund_code) != order["rules"]
        or context["thresholds"]
        != {key: policy[key] for key in ("buy_threshold", "sell_threshold")}
        or nav_intent(prediction.p_up, **context["thresholds"]) != intent.action
    ):
        raise ValueError("cycle context mismatch")
    if account == "frequency" and context["method_id"] != prediction.method_id:
        raise ValueError("cycle frequency method mismatch")
    if baseline is not None and context["method_id"] != baseline.method_id:
        raise ValueError("cycle baseline method mismatch")
    if (
        account == "sentiment"
        and proof.get("application_verified") is not True
        and proof.get("missing_fallback_verified") is not True
    ):
        raise ValueError("sentiment application proof unavailable")
    return {
        "cycle_id": cycle["cycle_id"],
        "proof_completed_at": completed.isoformat(),
        "cycle_order_authentication": cycle_order,
    }


def _bind_order(
    ledger, account_id, state, requests, predictions, methods, counts, order, now, verifier
):
    expected_request = f"{account_id}:{order['fund_code']}:{order['execution_date']}"
    matches = [
        a
        for a in state.get("advices", [])
        if (isinstance(a.get("intent"), dict) and a["intent"].get("request_id") == expected_request)
        or (isinstance(a.get("result"), dict) and a["result"].get("order_id") == order["order_id"])
    ]
    if len(matches) != 1 or matches[0].get("status") != "submitted":
        raise ValueError("submitted advice association unavailable")
    advice = matches[0]
    if not isinstance(advice.get("result"), dict) or advice["result"].get("status") != "submitted":
        raise ValueError("advice result status mismatch")
    if advice["result"].get("order_id") != order["order_id"]:
        raise ValueError("advice result order identity mismatch")
    intent = AdviceIntent.model_validate(advice["intent"])
    req = [
        r
        for r in requests
        if r["order_id"] == order["order_id"] or r["request"] == intent.request_id
    ]
    if (
        len(req) != 1
        or req[0]["order_id"] != order["order_id"]
        or req[0]["request"] != intent.request_id
    ):
        raise ValueError("request identity unavailable or ambiguous")
    payload = req[0]["payload"]
    if (
        any(
            payload.get(k) != order.get(k)
            for k in ("fund_code", "side", "prediction_id", "execution_date", "rules")
        )
        or (
            order["side"] == "buy"
            and (payload.get("amount") != order.get("amount") or payload.get("units") is not None)
        )
        or (
            order["side"] == "sell"
            and (payload.get("units") != order.get("units") or payload.get("amount") is not None)
        )
    ):
        raise ValueError("order request payload mismatch")
    if intent.request_id != f"{account_id}:{intent.fund_code}:{intent.execution_date}":
        raise ValueError("request is not a workflow identity")
    identity = order["prediction_id"]
    if counts[identity] != 1:
        raise ValueError("prediction identity unavailable or ambiguous")
    prediction = predictions[identity]
    submitted = _instant(order["submitted_at"])
    advice_time = _instant(advice["recorded_at"])
    result_time = _instant(advice["result"]["recorded_at"])
    if (
        intent.action != order["side"]
        or intent.prediction_id != identity
        or intent.fund_code != order["fund_code"]
        or intent.execution_date.isoformat() != order["execution_date"]
        or prediction.fund_code != order["fund_code"]
        or prediction.target_nav_date.isoformat() != order["execution_date"]
        or prediction.deadline != intent.deadline
        or prediction.p_up != intent.probability
        or prediction.mode != "forward"
        or prediction.late
        or not prediction.information_cutoff
        <= prediction.issued_at
        <= advice_time
        <= submitted
        <= prediction.deadline
        or not submitted <= result_time <= now
    ):
        raise ValueError("prediction, advice or time mismatch")
    if len(set(prediction.evidence_ids)) != len(prediction.evidence_ids) or len(
        set(prediction.sentiment_snapshot_ids)
    ) != len(prediction.sentiment_snapshot_ids):
        raise ValueError("duplicate prediction dependency")
    archive = ledger.root / "snapshots" / f"{prediction.data_snapshot_sha256}.csv"
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != prediction.data_snapshot_sha256:
        raise ValueError("forecast snapshot hash mismatch")
    parsed = parse_nav_snapshot_csv(raw, now=prediction.information_cutoff)
    if parsed["snapshot_sha256"] != prediction.data_snapshot_sha256:
        raise ValueError("forecast snapshot hash mismatch")
    history = parsed["history"]
    if (
        history.empty
        or prediction.fund_code not in set(history.fund_code)
        or (history.nav_date >= prediction.target_nav_date).any()
        or history.loc[history.fund_code == prediction.fund_code, "nav_date"].max()
        != prediction.base_nav_date
    ):
        raise ValueError("forecast snapshot cutoff mismatch")
    if counts[prediction.method_id] != 1:
        raise ValueError("prediction method unavailable or ambiguous")
    if (
        account_id == "frequency"
        and methods[prediction.method_id].name != "pooled_recent_up_frequency"
    ):
        raise ValueError("frequency method identity mismatch")
    baseline = None
    if prediction.context_adjustment is not None:
        baseline_id = prediction.context_adjustment.baseline_prediction_id
        if counts[baseline_id] != 1:
            raise ValueError("baseline identity unavailable or ambiguous")
        baseline = predictions[baseline_id]
        if counts[baseline.method_id] != 1:
            raise ValueError("baseline method unavailable or ambiguous")
    validate_adjustment(prediction, methods=methods, baselines=list(predictions.values()))
    ledger.validate_forecast_dependencies([prediction] + ([baseline] if baseline else []))
    if verifier is None:
        raise ValueError("cycle verifier unavailable")
    proof = verifier(account_id, prediction, intent, order)
    cycle = _check_cycle(proof, account_id, prediction, intent, order, baseline, state["policy"])
    return {"prediction_id": identity, "method_id": prediction.method_id, **cycle}


def audit_workflow(session, account_id, *, cycle_verifier=None):
    """对单个策略账户进行只读暂定核验；verifier 必须独立检查周期及申请原件。"""
    if account_id not in ("frequency", "sentiment"):
        raise ValueError("explicit strategy account required")
    if cycle_verifier is not None and not callable(cycle_verifier):
        raise ValueError("cycle verifier must be callable")
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        view = read_account_snapshots(session.paper.path, account_id, include_requests=True)
        state = view["state"]
        if (
            state.get("account_id") != account_id
            or state.get("name") != ACCOUNT_NAMES[account_id]
            or state.get("policy") != session._initial_policy()
            or Decimal(str(state.get("initial_cash")))
            != Decimal(str(session.settings.initial_cash))
            or state.get("policy", {}).get("kind") in ("shadow", "paired")
        ):
            raise ValueError("strategy account identity or policy mismatch")
        records = session.ledger.records("predictions")
        method_rows = session.ledger.records("methods")
        counts = Counter(x["prediction_id"] for x in records)
        counts.update(x["method_id"] for x in method_rows)
        predictions = {r["prediction_id"]: Forecast.model_validate(r) for r in records}
        methods = {r["method_id"]: Method.model_validate(r) for r in method_rows}
        # 预测依赖校验本身使用映射；先拒绝重复的证据、快照和方法身份。
        for kind, key in (
            ("evidence", "evidence_id"),
            ("sentiment_snapshots", "snapshot_id"),
            ("annotations", "annotation_id"),
        ):
            values = [row[key] for row in session.ledger.records(kind)]
            if len(values) != len(set(values)):
                raise ValueError(f"duplicate {kind} identity")
        audit = audit_ledger(account_id, state, now)
        cases = []
        for batch in audit["batches"]:
            item = dict(batch, workflow_status="not_completed", workflow_reason=None, identity=None)
            if batch["status"] == "completed":
                try:
                    orders = {order["order_id"]: order for order in state["orders"]}
                    buy = orders[batch["buy_order_id"]]
                    buy_identity = _bind_order(
                        session.ledger,
                        account_id,
                        state,
                        view["requests"],
                        predictions,
                        methods,
                        counts,
                        buy,
                        now,
                        cycle_verifier,
                    )
                    sales = [
                        order
                        for order in state["orders"]
                        if order["side"] == "sell"
                        and any(
                            allocation.get("buy_order_id") == buy["order_id"]
                            for allocation in order.get("allocations", [])
                        )
                    ]
                    if not sales:
                        raise ValueError("sale allocation unavailable")
                    sale_identities = []
                    for sale in sales:
                        try:
                            identity = _bind_order(
                                session.ledger,
                                account_id,
                                state,
                                view["requests"],
                                predictions,
                                methods,
                                counts,
                                sale,
                                now,
                                cycle_verifier,
                            )
                        except (
                            ValueError,
                            OSError,
                            KeyError,
                            TypeError,
                            ArithmeticError,
                            AttributeError,
                            StopIteration,
                        ) as exc:
                            raise ValueError(f"sale {sale['order_id']}: {exc}") from exc
                        sale_identities.append({"order_id": sale["order_id"], **identity})
                    item["identity"] = {"buy": buy_identity, "sales": sale_identities}
                    item["workflow_status"] = "associated"
                except (
                    ValueError,
                    OSError,
                    KeyError,
                    TypeError,
                    ArithmeticError,
                    AttributeError,
                    StopIteration,
                ) as exc:
                    item["workflow_status"] = "unknown"
                    item["workflow_reason"] = str(exc) or type(exc).__name__
            cases.append(item)
        after = read_account_snapshots(session.paper.path, account_id, include_requests=True)
        finished = _instant(session.clock())
        if finished < now or _digest(view) != _digest(after):
            raise ValueError("account view or clock changed")
        associated = [case for case in cases if case["workflow_status"] == "associated"]
        return dict(
            account_id=account_id,
            observed_at=finished.isoformat(),
            cycle_authentication="caller_declared",
            association_authentication="caller_declared",
            alert_authorized=False,
            ledger_scope=audit["scope"],
            corporate_action_coverage=audit["corporate_action_coverage"],
            price_source_authentication=audit["price_source_authentication"],
            payment_evidence=audit["payment_evidence"],
            account_totals_consistency=audit["account_totals_consistency"],
            batches=cases,
            summary=dict(
                associated_completed=len(associated),
                profitable=sum(Decimal(case["ledger_profit_exact"]) > 0 for case in associated),
                identity_unknown=sum(case["workflow_status"] == "unknown" for case in cases),
            ),
        )
