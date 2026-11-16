"""从已核验模拟交易生成只读研究案例。

build_trade_cases 在 Ledger 文件锁内读取预测依赖，并通过 daily_supervision 的
SQLite 一致视图取得指定策略账户，复用 trade_success.audit_batches 判定交易完成性。
完成批次还需匹配冻结建议、预测身份和时间；返回正、负、零或未知及其依据。
本模块不写账本、不训练模型、不修改历史记录；账户与 Ledger 锁分属不同存储，
调用者应在前向运行锁内调用以固定两者的协作边界；build_live_trade_cases
持有该锁并校验既有策略账户政策和配置，再调用构建器，不创建账户。
"""

from collections import Counter
from decimal import Decimal
from hashlib import sha256
from io import BytesIO

import pandas as pd

from .context_adjustment import validate_adjustment
from .daily_supervision import read_account_snapshots
from .ledger import validate_history
from .models import Forecast, Method
from .paper import AdviceIntent, _instant
from .trade_success import audit_batches


def build_trade_cases(ledger, paper_path, account_ids, *, _expected_accounts=None):
    """按显式账户构建案例；缺失或不一致的预测链保留未知原因。"""
    if (
        not isinstance(account_ids, (list, tuple))
        or not account_ids
        or len(set(account_ids)) != len(account_ids)
    ):
        raise ValueError("explicit unique strategy accounts required")
    cases = []
    with ledger.lock:
        now = _instant(ledger.clock())
        predictions = ledger.records("predictions")
        counts = Counter(p["prediction_id"] for p in predictions)
        method_rows = ledger.records("methods")
        evidence_rows = ledger.records("evidence")
        annotation_rows = ledger.records("annotations")
        snapshot_rows = ledger.records("sentiment_snapshots")
        method_counts = Counter(m["method_id"] for m in method_rows)
        evidence_counts = Counter(e["evidence_id"] for e in evidence_rows)
        annotation_counts = Counter(a["annotation_id"] for a in annotation_rows)
        snapshot_counts = Counter(s["snapshot_id"] for s in snapshot_rows)
        methods = {m["method_id"]: m for m in method_rows}
        evidence = {e["evidence_id"]: e for e in evidence_rows}
        for account_id in account_ids:
            view = read_account_snapshots(paper_path, account_id, include_requests=True)
            state = view["state"]
            if _expected_accounts is not None:
                expected = _expected_accounts[account_id]
                if (
                    state.get("account_id") != account_id
                    or state.get("name") != expected["name"]
                    or state.get("policy") != expected["policy"]
                    or Decimal(str(state.get("initial_cash"))) != expected["initial_cash"]
                ):
                    raise ValueError("strategy account configuration mismatch")
            audit = audit_batches(account_id, view["snapshots"], state)
            orders = {o["order_id"]: o for o in state["orders"]}
            for batch in audit["batches"]:
                case = dict(
                    account_id=account_id,
                    buy_order_id=batch["buy_order_id"],
                    status=batch["status"],
                    label="unknown",
                    reasons=list(batch["reasons"]),
                    final_profit_exact=None,
                    verified_snapshot=None,
                    prediction=None,
                    method=None,
                    evidence=[],
                    label_available_at=None,
                )
                cases.append(case)
                if batch["status"] != "completed":
                    continue
                try:
                    order = orders[batch["buy_order_id"]]
                    matches = [
                        a
                        for a in state.get("advices", [])
                        if a.get("result") and a["result"].get("order_id") == order["order_id"]
                    ]
                    if len(matches) != 1 or matches[0].get("status") != "submitted":
                        raise ValueError("submitted advice association unavailable")
                    advice = matches[0]
                    if advice["result"].get("status") != "submitted":
                        raise ValueError("advice result status mismatch")
                    intent = AdviceIntent.model_validate(advice["intent"])
                    requests = [
                        r
                        for r in view["requests"]
                        if r["order_id"] == order["order_id"] or r["request"] == intent.request_id
                    ]
                    if (
                        len(requests) != 1
                        or requests[0]["order_id"] != order["order_id"]
                        or requests[0]["request"] != intent.request_id
                    ):
                        raise ValueError("order request identity unavailable or ambiguous")
                    frozen_request = requests[0]["payload"]
                    for key in (
                        "fund_code",
                        "side",
                        "prediction_id",
                        "execution_date",
                        "rules",
                        "amount",
                    ):
                        if frozen_request.get(key) != order.get(key):
                            raise ValueError("order request payload mismatch")
                    if frozen_request.get("units") is not None:
                        raise ValueError("buy request unexpectedly specifies units")
                    identity = order["prediction_id"]
                    if counts[identity] != 1:
                        raise ValueError("prediction identity unavailable or ambiguous")
                    prediction = Forecast.model_validate(
                        next(p for p in predictions if p["prediction_id"] == identity)
                    )
                    submitted = _instant(order["submitted_at"])
                    captured = _instant(batch["verified_snapshot"]["captured_at"])
                    advice_time = _instant(advice["recorded_at"])
                    result_time = _instant(advice["result"]["recorded_at"])
                    if (
                        intent.action != "buy"
                        or intent.prediction_id != identity
                        or intent.fund_code != order["fund_code"]
                        or intent.execution_date.isoformat() != order["execution_date"]
                        or prediction.fund_code != order["fund_code"]
                        or prediction.target_nav_date.isoformat() != order["execution_date"]
                        or prediction.deadline != intent.deadline
                        or prediction.p_up != intent.probability
                        or prediction.mode != "forward"
                        or prediction.late
                        or prediction.issued_at > submitted
                        or submitted > prediction.deadline
                        or prediction.information_cutoff > prediction.issued_at
                        or captured > now
                        or submitted > now
                        or prediction.issued_at > advice_time
                        or advice_time > submitted
                        or result_time < submitted
                        or result_time > now
                    ):
                        raise ValueError("prediction, advice or time mismatch")
                    if len(set(prediction.evidence_ids)) != len(prediction.evidence_ids) or any(
                        evidence_counts[key] != 1 for key in prediction.evidence_ids
                    ):
                        raise ValueError("missing or duplicate evidence identity")
                    if any(snapshot_counts[key] != 1 for key in prediction.sentiment_snapshot_ids):
                        raise ValueError("missing or duplicate sentiment snapshot identity")
                    archive = ledger.root / "snapshots" / f"{prediction.data_snapshot_sha256}.csv"
                    raw_snapshot = archive.read_bytes()
                    if sha256(raw_snapshot).hexdigest() != prediction.data_snapshot_sha256:
                        raise ValueError("forecast snapshot hash mismatch")
                    history = validate_history(
                        pd.read_csv(BytesIO(raw_snapshot), dtype={"fund_code": str}),
                        prediction.information_cutoff,
                    )
                    if (
                        history.empty
                        or prediction.fund_code not in set(history.fund_code)
                        or (history.nav_date >= prediction.target_nav_date).any()
                        or (history.observed_at > prediction.information_cutoff).any()
                    ):
                        raise ValueError("forecast snapshot cutoff mismatch")
                    all_forecasts = [Forecast.model_validate(p) for p in predictions]
                    model_methods = {
                        key: Method.model_validate(value) for key, value in methods.items()
                    }
                    validate_adjustment(prediction, methods=model_methods, baselines=all_forecasts)
                    dependencies = [prediction]
                    if prediction.context_adjustment is not None:
                        base_id = prediction.context_adjustment.baseline_prediction_id
                        if counts[base_id] != 1:
                            raise ValueError("baseline prediction unavailable or ambiguous")
                        dependencies.append(
                            next(p for p in all_forecasts if p.prediction_id == base_id)
                        )
                    ledger.validate_forecast_dependencies(dependencies)
                    method = methods[prediction.method_id]
                    if any(len(set(p.evidence_ids)) != len(p.evidence_ids) for p in dependencies):
                        raise ValueError("duplicate dependency evidence identity")
                    evidence_ids = {key for p in dependencies for key in p.evidence_ids}
                    snapshot_ids = {key for p in dependencies for key in p.sentiment_snapshot_ids}
                    if any(evidence_counts[key] != 1 for key in evidence_ids) or any(
                        snapshot_counts[key] != 1 for key in snapshot_ids
                    ):
                        raise ValueError("baseline dependency unavailable or ambiguous")
                    sources = [evidence[key] for key in sorted(evidence_ids)]
                    snapshots = [ledger.sentiment_snapshot(key) for key in sorted(snapshot_ids)]
                    annotation_ids = {
                        key
                        for snap in snapshots
                        for key in snap["result"]["manifest"]["annotation_ids"]
                    }
                    annotations = [
                        a
                        for a in ledger.records("annotations")
                        if a["annotation_id"] in annotation_ids
                    ]
                    if {a["annotation_id"] for a in annotations} != annotation_ids or any(
                        annotation_counts[key] != 1 for key in annotation_ids
                    ):
                        raise ValueError("sentiment annotation unavailable")
                    method_ids = {prediction.method_id} | {
                        snap["result"]["manifest"][key]
                        for snap in snapshots
                        for key in ("annotation_method_id", "feature_method_id")
                    }
                    method_ids.update(p.method_id for p in dependencies)
                    if any(method_counts[key] != 1 for key in method_ids):
                        raise ValueError("missing or duplicate method identity")
                    method_dependencies = {key: methods[key] for key in method_ids}
                    relevant_sales = [
                        o
                        for o in state["orders"]
                        if o.get("side") == "sell"
                        and any(
                            a.get("buy_order_id") == order["order_id"]
                            for a in o.get("allocations", [])
                        )
                    ]
                    if not relevant_sales:
                        raise ValueError("sale allocation unavailable")
                    holding_start = order["confirm_date"]
                    holding_end = max(o["confirm_date"] for o in relevant_sales)
                    if any(
                        _instant(e["observed_at"]) > now or _instant(e["recorded_at"]) > now
                        for e in sources
                    ):
                        raise ValueError("future evidence")
                    value = Decimal(str(batch["final_profit_exact"]))
                    case.update(
                        label="positive" if value > 0 else "negative" if value < 0 else "zero",
                        reasons=[],
                        final_profit_exact=str(value),
                        verified_snapshot=batch["verified_snapshot"],
                        prediction=prediction.model_dump(mode="json"),
                        method=method,
                        evidence=sources,
                        sentiment_snapshots=snapshots,
                        annotations=annotations,
                        method_dependencies=method_dependencies,
                        advice=advice,
                        order_request=requests[0],
                        label_available_at=max(captured, result_time).isoformat(),
                        grouping={
                            "fund_code": prediction.fund_code,
                            "target_nav_date": prediction.target_nav_date.isoformat(),
                            "holding_start": holding_start,
                            "holding_end": holding_end,
                        },
                        baseline_predictions=[p.model_dump(mode="json") for p in dependencies[1:]],
                        forecast_snapshot={
                            "path": str(archive),
                            "sha256": prediction.data_snapshot_sha256,
                        },
                    )
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                    ArithmeticError,
                    AttributeError,
                    OSError,
                ) as exc:
                    case.update(status="unresolved", reasons=[f"prediction_chain_unknown: {exc}"])
    return {"generated_at": now.isoformat(), "cases": cases}


def build_live_trade_cases(live_session, account_ids):
    """在前向周期锁内核对既有账户与配置，再只读构建策略案例。"""
    from .live import ACCOUNT_NAMES

    if (
        not isinstance(account_ids, (list, tuple))
        or not account_ids
        or len(set(account_ids)) != len(account_ids)
    ):
        raise ValueError("explicit unique strategy accounts required")
    if any(account_id not in ("frequency", "sentiment") for account_id in account_ids):
        raise ValueError("only frequency and sentiment accounts are supported")
    with live_session.lock:
        expected_policy = live_session._initial_policy()
        expected = {
            account_id: dict(
                name=ACCOUNT_NAMES[account_id],
                policy=expected_policy,
                initial_cash=Decimal(str(live_session.settings.initial_cash)),
            )
            for account_id in account_ids
        }
        return build_trade_cases(
            live_session.ledger, live_session.paper.path, account_ids, _expected_accounts=expected
        )
