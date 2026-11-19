# 功能概述：离线验证模拟交易与前向建议、预测及周期的只读身份绑定。
# 主要职责：构造真实 PaperStore 交易和可控周期核验声明，覆盖缺失、篡改及时序冲突。
# 代码库关系：复用 test_live 的临时 Ledger、账户和行情；不会请求网络或写正式账户。
# 输入输出与副作用：所有变更限定 pytest 临时目录；周期验证器是标注为合成的测试替身。

import json
from datetime import date, timedelta
from hashlib import sha256
from unittest.mock import patch

import pandas as pd
import pytest
from test_live import rig as rig

from fund_research.models import ForecastInput
from fund_research.workflow_trade_audit import audit_workflow


@pytest.fixture
def completed(rig):
    from fund_research import forward_cycle_registry

    live, clock, market = rig
    original_freeze = forward_cycle_registry.freeze_cycle

    def freeze_then_advance(*args, **kwargs):
        result = original_freeze(*args, **kwargs)
        clock[0] += timedelta(microseconds=1)
        return result

    with patch.object(forward_cycle_registry, "freeze_cycle", freeze_then_advance):
        live.cycle()
    cycle = json.loads((live.root / "cycle-latest.json").read_bytes())
    frozen_cycle = forward_cycle_registry.read_cycle(live.ledger, cycle["registry"]["cycle_id"])
    clock[0] += timedelta(days=1)
    rows = [
        dict(fund_code=code, nav_date="2025-03-04", nav="1", observed_at=clock[0].isoformat())
        for code in live.funds
    ]
    live.paper.advance(rows)
    clock[0] += timedelta(days=1)
    live.paper.advance(rows)
    buy = next(
        o for o in live.paper.report("frequency", rows)["orders"] if o["fund_code"] == "000001"
    )
    sell_now = clock[0]
    sell_deadline = sell_now + timedelta(minutes=15)
    method_id = cycle["frequency_method_id"]
    market["last"] = date(2025, 3, 5)
    snapshot = live.root / "synthetic-sell-snapshot.csv"
    pd.concat([live.fetcher(code) for code in live.funds]).to_csv(snapshot, index=False)
    snapshot_sha = sha256(snapshot.read_bytes()).hexdigest()
    sale_cycle = {
        "cycle": {
            "cycle_id": "synthetic-sale",
            "context": {
                "base_nav_date": "2025-03-05",
                "target_nav_date": "2025-03-06",
                "deadline": sell_deadline.isoformat(),
                "information_cutoff": sell_now.isoformat(),
                "snapshot_sha256": snapshot_sha,
                "method_id": method_id,
                "funds": cycle["fund_rules"],
                "thresholds": cycle["strategy_thresholds"],
            },
            "event": {"recorded_at": sell_now.isoformat()},
            "receipt": {"observed_at": sell_now.isoformat()},
            "proof": {"completed_at": sell_now.isoformat()},
        },
        "application_verified": True,
    }
    # 先构造周期测试证明，再推进时钟登记卖出预测。
    clock[0] += timedelta(microseconds=1)
    prediction = live.ledger.add_forecast(
        ForecastInput(
            fund_code="000001",
            base_nav_date=date(2025, 3, 5),
            target_nav_date=date(2025, 3, 6),
            information_cutoff=sell_now,
            deadline=sell_deadline,
            p_up=0.2,
            method_id=method_id,
            data_snapshot_sha256=snapshot_sha,
            rationale="synthetic",
        ),
        snapshot=snapshot,
    )
    sell_request = "frequency:000001:2025-03-06"
    live.paper.record_advice_batch(
        "frequency",
        [
            dict(
                request_id=sell_request,
                fund_code="000001",
                prediction_id=prediction.prediction_id,
                execution_date="2025-03-06",
                deadline=sell_deadline.isoformat(),
                probability=0.2,
                action="sell",
            )
        ],
    )
    sell = live.paper.submit_order(
        "frequency",
        sell_request,
        "000001",
        "sell",
        "2025-03-06",
        live.funds["000001"].rules,
        units=buy["units"],
        prediction_id=prediction.prediction_id,
    )
    live.paper.resolve_advice(
        "frequency",
        sell_request,
        status="submitted",
        reason="order_submitted",
        order_id=sell["order_id"],
    )
    clock[0] += timedelta(days=1)
    rows.append(
        dict(fund_code="000001", nav_date="2025-03-06", nav="1.2", observed_at=clock[0].isoformat())
    )
    live.paper.advance(rows)
    clock[0] += timedelta(days=4)
    live.paper.advance(rows)
    proof = {
        "cycle": frozen_cycle,
        "application_verified": True,
    }
    proof["sale_cycle"] = sale_cycle
    return live, buy, proof


def verifier(proof):
    return lambda account, prediction, intent, order: (
        proof if order["side"] == "buy" else proof["sale_cycle"]
    )


def test_completed_association_and_no_notifications(completed):
    live, buy, proof = completed
    before = sha256(open(live.paper.path, "rb").read()).hexdigest()
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["workflow_status"] == "associated"
    assert result["summary"]["associated_completed"] == 1
    assert result["summary"]["profitable"] == 1
    assert result["alert_authorized"] is False
    assert result["cycle_authentication"] == "caller_declared"
    assert result["association_authentication"] == "caller_declared"
    assert result["account_totals_consistency"] == "not_verified"
    assert result["corporate_action_coverage"] == "unknown"
    assert result["price_source_authentication"] == "unknown"
    assert result["payment_evidence"] == "simulated_order_and_dividend_state"
    assert sha256(open(live.paper.path, "rb").read()).hexdigest() == before


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_cycle_proof_equal_to_prediction_is_unknown(completed, side):
    live, buy, proof = completed
    orders = live.paper.report("frequency", [])["orders"]
    order = next(o for o in orders if o["fund_code"] == "000001" and o["side"] == side)
    prediction = next(
        p
        for p in live.ledger.records("predictions")
        if p["prediction_id"] == order["prediction_id"]
    )
    cycle = proof["cycle"] if side == "buy" else proof["sale_cycle"]["cycle"]
    cycle["proof"]["completed_at"] = prediction["issued_at"]

    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["status"] == "completed" and item["workflow_status"] == "unknown"
    assert "cycle proof timing mismatch" in item["workflow_reason"]
    assert result["summary"]["associated_completed"] == 0
    assert result["summary"]["profitable"] == 0
    assert result["cycle_authentication"] == "caller_declared"
    assert result["alert_authorized"] is False


def test_missing_cycle_proof_is_unknown(completed):
    live, buy, _ = completed
    result = audit_workflow(live, "frequency")
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["workflow_status"] == "unknown"
    assert "cycle verifier unavailable" in item["workflow_reason"]
    assert result["summary"]["associated_completed"] == 0


@pytest.mark.parametrize(
    "mutation", ["future_receipt", "wrong_cycle_fund", "wrong_threshold", "wrong_method"]
)
def test_cycle_conflicts_do_not_count(completed, mutation):
    live, _, proof = completed
    context = proof["cycle"]["context"]
    if mutation == "future_receipt":
        proof["cycle"]["receipt"]["observed_at"] = "2099-01-01T00:00:00Z"
    elif mutation == "wrong_cycle_fund":
        context["funds"] = {}
    elif mutation == "wrong_threshold":
        context["thresholds"] = {"buy_threshold": 1, "sell_threshold": 0}
    else:
        context["method_id"] = "invalid"
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    assert result["summary"]["associated_completed"] == 0
    assert result["summary"]["identity_unknown"] == 1


def test_missing_request_and_manual_order_do_not_count(completed):
    live, buy, proof = completed
    with live.paper._connect() as db:
        db.execute(
            "DELETE FROM requests WHERE account=? AND order_id=?", ("frequency", buy["order_id"])
        )
        db.commit()
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["workflow_status"] == "unknown" and "request identity" in item["workflow_reason"]
    with pytest.raises(ValueError, match="strategy account"):
        audit_workflow(live, "buy_hold", cycle_verifier=verifier(proof))


def test_snapshot_tamper_does_not_count(completed):
    live, buy, proof = completed
    prediction = next(
        p for p in live.ledger.records("predictions") if p["prediction_id"] == buy["prediction_id"]
    )
    archive = live.ledger.root / "snapshots" / f"{prediction['data_snapshot_sha256']}.csv"
    archive.write_bytes(b"changed")
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    assert result["summary"]["associated_completed"] == 0
    assert (
        "snapshot hash mismatch"
        in next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])[
            "workflow_reason"
        ]
    )


def test_manual_sell_excluded_but_preserves_ledger_pnl(completed):
    live, buy, proof = completed
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = live.paper._load(db, "frequency")
        state["advices"] = [a for a in state["advices"] if a["intent"]["action"] != "sell"]
        live.paper._save(db, state)
        db.commit()
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["status"] == "completed" and item["ledger_profit_exact"] is not None
    assert item["workflow_status"] == "unknown" and "sale" in item["workflow_reason"]
    assert result["summary"]["associated_completed"] == 0


def test_sale_proof_required_independently(completed):
    live, buy, proof = completed
    del proof["sale_cycle"]["cycle"]["proof"]
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["workflow_status"] == "unknown" and "sale" in item["workflow_reason"]
    assert result["summary"]["associated_completed"] == 0


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("duplicate", ["request", "order"])
def test_ambiguous_advice_never_counts(completed, side, duplicate):
    import copy

    live, buy, proof = completed
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = live.paper._load(db, "frequency")
        original = next(
            advice
            for advice in state["advices"]
            if advice["intent"]["action"] == side and advice["intent"]["fund_code"] == "000001"
        )
        duplicate_advice = copy.deepcopy(original)
        if duplicate == "request":
            duplicate_advice["result"]["order_id"] = "different-order"
        else:
            duplicate_advice["intent"]["request_id"] = "different-request"
        state["advices"].append(duplicate_advice)
        live.paper._save(db, state)
        db.commit()
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["status"] == "completed" and item["workflow_status"] == "unknown"
    assert result["summary"]["associated_completed"] == 0


def _replace_buy_snapshot(live, buy, proof, transform):
    path = live.ledger.root / "predictions.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    prediction = next(p for p in records if p["prediction_id"] == buy["prediction_id"])
    archive = live.ledger.root / "snapshots" / f"{prediction['data_snapshot_sha256']}.csv"
    payload = transform(archive.read_bytes())
    digest = sha256(payload).hexdigest()
    (archive.parent / f"{digest}.csv").write_bytes(payload)
    prediction["data_snapshot_sha256"] = digest
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    proof["cycle"]["context"]["snapshot_sha256"] = digest
    return payload


def test_workflow_snapshot_uses_same_bytes_and_round_trip_parser(completed, monkeypatch):
    from fund_research import workflow_trade_audit as module

    live, buy, proof = completed

    def transform(raw):
        lines = raw.decode().replace("fixture", "NA").splitlines()
        header = lines[0].split(",")
        nav_index = header.index("unit_nav")
        for index, value in ((1, "0.12345678901234560"), (2, "0.12345678901234568")):
            fields = lines[index].split(",")
            fields[nav_index] = value
            lines[index] = ",".join(fields)
        return ("\n".join(lines) + "\n").encode()

    payload = _replace_buy_snapshot(live, buy, proof, transform)
    parse = module.parse_nav_snapshot_csv
    observed = []

    def checked(raw, *, now):
        result = parse(raw, now=now)
        if raw == payload:
            observed.append(result)
        return result

    monkeypatch.setattr(module, "parse_nav_snapshot_csv", checked)
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    assert result["summary"]["associated_completed"] == 1
    assert len(observed) == 1
    history = observed[0]["history"]
    assert set(history.source) == {"NA"}
    assert history.unit_nav.iloc[1] > history.unit_nav.iloc[0]
    assert observed[0]["snapshot_sha256"] == sha256(payload).hexdigest()


def test_historical_noncanonical_date_is_unknown(completed):
    live, buy, proof = completed

    def transform(raw):
        lines = raw.decode().splitlines()
        header = lines[0].split(",")
        fields = lines[1].split(",")
        date_index = header.index("nav_date")
        fields[date_index] = fields[date_index].replace("-", "/")
        lines[1] = ",".join(fields)
        return ("\n".join(lines) + "\n").encode()

    _replace_buy_snapshot(live, buy, proof, transform)
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["workflow_status"] == "unknown"
    assert "YYYY-MM-DD" in item["workflow_reason"]
    assert result["summary"]["associated_completed"] == 0


def test_two_partial_sales_require_each_cycle_proof(rig, monkeypatch):
    import copy
    from decimal import Decimal

    live, clock, market = rig
    original_submit = live.paper.submit_order

    def half_first_sale(*args, **kwargs):
        side = args[3] if len(args) > 3 else kwargs.get("side")
        if side == "sell":
            kwargs["units"] = str(Decimal(str(kwargs["units"])) / 2)
        return original_submit(*args, **kwargs)

    monkeypatch.setattr(live.paper, "submit_order", half_first_sale)
    live, buy, proof = completed.__wrapped__((live, clock, market))
    monkeypatch.setattr(live.paper, "submit_order", original_submit)
    now = clock[0]
    target = now.date() + timedelta(days=1)
    deadline = now + timedelta(minutes=15)
    market["last"] = now.date()
    path = live.root / "synthetic-second-sell-snapshot.csv"
    pd.concat([live.fetcher(code) for code in live.funds]).to_csv(path, index=False)
    snapshot_sha = sha256(path.read_bytes()).hexdigest()
    method_id = proof["sale_cycle"]["cycle"]["context"]["method_id"]
    second = copy.deepcopy(proof["sale_cycle"])
    cycle = second["cycle"]
    cycle["cycle_id"] = "synthetic-second-sale"
    cycle["context"].update(
        base_nav_date=str(now.date()),
        target_nav_date=str(target),
        information_cutoff=now.isoformat(),
        deadline=deadline.isoformat(),
        snapshot_sha256=snapshot_sha,
    )
    cycle["event"]["recorded_at"] = now.isoformat()
    cycle["receipt"]["observed_at"] = now.isoformat()
    cycle["proof"]["completed_at"] = now.isoformat()
    clock[0] += timedelta(microseconds=1)
    prediction = live.ledger.add_forecast(
        ForecastInput(
            fund_code="000001",
            base_nav_date=now.date(),
            target_nav_date=target,
            information_cutoff=now,
            deadline=deadline,
            p_up=0.2,
            method_id=method_id,
            data_snapshot_sha256=snapshot_sha,
            rationale="synthetic second sale",
        ),
        snapshot=path,
    )
    request = f"frequency:000001:{target}"
    live.paper.record_advice_batch(
        "frequency",
        [
            dict(
                request_id=request,
                fund_code="000001",
                prediction_id=prediction.prediction_id,
                execution_date=str(target),
                deadline=deadline.isoformat(),
                probability=0.2,
                action="sell",
            )
        ],
    )
    sale = live.paper.submit_order(
        "frequency",
        request,
        "000001",
        "sell",
        target,
        live.funds["000001"].rules,
        units=str(Decimal(str(buy["units"])) / 2),
        prediction_id=prediction.prediction_id,
    )
    live.paper.resolve_advice(
        "frequency",
        request,
        status="submitted",
        reason="order_submitted",
        order_id=sale["order_id"],
    )
    clock[0] += timedelta(days=1)
    rows = [
        dict(fund_code="000001", nav_date=str(target), nav="1.2", observed_at=clock[0].isoformat())
    ]
    live.paper.advance(rows)
    clock[0] += timedelta(days=4)
    live.paper.advance(rows)
    first = verifier(proof)

    def both(account, prediction, intent, order):
        return (
            second
            if order["order_id"] == sale["order_id"]
            else first(account, prediction, intent, order)
        )

    result = audit_workflow(live, "frequency", cycle_verifier=both)
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["workflow_status"] == "associated"
    assert len(item["identity"]["sales"]) == 2
    assert result["summary"]["associated_completed"] == 1

    second["cycle"]["proof"]["completed_at"] = prediction.issued_at.isoformat()
    result = audit_workflow(live, "frequency", cycle_verifier=both)
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["status"] == "completed" and item["workflow_status"] == "unknown"
    assert (
        "sale" in item["workflow_reason"]
        and "cycle proof timing mismatch" in item["workflow_reason"]
    )
    assert result["summary"]["associated_completed"] == 0
    assert result["alert_authorized"] is False

    def missing_second(account, prediction, intent, order):
        return (
            None
            if order["order_id"] == sale["order_id"]
            else first(account, prediction, intent, order)
        )

    result = audit_workflow(live, "frequency", cycle_verifier=missing_second)
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["status"] == "completed" and item["workflow_status"] == "unknown"
    assert (
        "sale" in item["workflow_reason"] and "cycle proof unavailable" in item["workflow_reason"]
    )
    assert result["summary"]["associated_completed"] == 0


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_advice_result_must_reference_actual_order(completed, side):
    live, buy, proof = completed
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = live.paper._load(db, "frequency")
        advice = next(
            a
            for a in state["advices"]
            if a["intent"]["action"] == side and a["intent"]["fund_code"] == "000001"
        )
        advice["result"]["order_id"] = "different-order"
        live.paper._save(db, state)
        db.commit()
    result = audit_workflow(live, "frequency", cycle_verifier=verifier(proof))
    item = next(x for x in result["batches"] if x["buy_order_id"] == buy["order_id"])
    assert item["status"] == "completed" and item["workflow_status"] == "unknown"
    assert "advice result order identity mismatch" in item["workflow_reason"]
    assert result["summary"]["associated_completed"] == 0
    assert result["summary"]["profitable"] == 0
