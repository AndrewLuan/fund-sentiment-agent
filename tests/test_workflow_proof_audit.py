"""离线构造实际冻结链和模拟买卖，验证只读 workflow 证据关联。"""

import json
import sqlite3
from datetime import date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import test_live
from test_workflow_cycle_integration import sentiment_cycles as sentiment_cycles

from fund_research import forward_cycle_registry as cycles
from fund_research import sentiment_advice_freeze as freezes
from fund_research import sentiment_forecast_intent as intents
from fund_research import sentiment_input_registry as inputs
from fund_research.context_adjustment import adjusted_probability, read_policy
from fund_research.forward import issue_frequency, register_forward_method
from fund_research.live import atomic_json
from fund_research.models import EvidenceInput, ForecastInput
from fund_research.workflow_proof_audit import audit_proven_workflow


@pytest.fixture
def frozen_trades(tmp_path, monkeypatch, request):
    live, clock, market = test_live.rig.__wrapped__(tmp_path)
    parameter = getattr(request, "param", False)
    two_sales = parameter is True
    legacy = parameter == "legacy"
    same_cycle_time = parameter == "same_cycle_time"
    live.initialize()

    baseline_method = register_forward_method(
        live.ledger, fund_codes=list(live.funds), lookback_dates=3
    )
    sentiment_method = live.ledger.add_method(
        name="synthetic bounded sentiment",
        hypothesis="synthetic",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )

    # 测试时钟每阶段实际推进，保证不同持久化阶段有严格顺序。
    def issue(target, downward):
        base, start = clock[0].date(), clock[0]
        deadline = start + timedelta(minutes=14)
        frames = []
        for code in live.funds:
            frame = live.fetcher(code)
            if downward:
                frame["unit_nav"] = [1.5 - i * 0.01 for i in range(len(frame))]
            frames.append(frame)
        path = live.root / f"proof-{base}.csv"
        pd.concat(frames).to_csv(path, index=False)
        digest = sha256(path.read_bytes()).hexdigest()
        rules = {c: f.rules.model_dump(mode="json") for c, f in live.funds.items()}
        thresholds = {
            "buy_threshold": live.settings.buy_threshold,
            "sell_threshold": live.settings.sell_threshold,
        }
        context = dict(
            base_nav_date=str(base),
            target_nav_date=str(target),
            deadline=deadline.isoformat(),
            information_cutoff=start.isoformat(),
            snapshot_path=str(path),
            snapshot_sha256=digest,
            method_id=baseline_method.method_id,
            funds=rules,
            thresholds=thresholds,
        )
        if legacy:
            cycle = cycles.freeze_cycle(live.ledger, live.paper, context)
        else:
            prepared = cycles.prepare_cycle_v2(live.ledger, live.paper, context)
            cycle = cycles.freeze_cycle(live.ledger, live.paper, prepared["context"])
        atomic_json(
            live.root / "cycle-latest.json",
            dict(
                generated_at=start.isoformat(),
                base_nav_date=str(base),
                target_nav_date=str(target),
                snapshot=str(path),
                snapshot_sha256=digest,
                frequency_method_id=baseline_method.method_id,
                fund_rules=rules,
                strategy_thresholds=thresholds,
                deadline=deadline.isoformat(),
                bootstrap=False,
                information_cutoff=start.isoformat(),
                baseline_status="ready",
                registry=(
                    {"schema": "forward_cycle_registry_v1", "cycle_id": cycle["cycle_id"]}
                    if legacy
                    else {
                        "schema": "forward_cycle_registry_v2",
                        "cycle_id": cycle["cycle_id"],
                        "context": cycle["context"],
                    }
                ),
                shadow_config={"enabled": False},
            ),
        )
        if not same_cycle_time:
            clock[0] += timedelta(seconds=1)
        baseline = next(
            p
            for p in issue_frequency(
                live.ledger,
                path,
                fund_codes=list(live.funds),
                target_nav_date=target,
                information_cutoff=start,
                deadline=deadline,
                method_id=baseline_method.method_id,
                expected_base_date=base,
                lookback_dates=3,
                reject_late=True,
            )
            if p.fund_code == "000001"
        )
        evidence = live.ledger.add_evidence(
            EvidenceInput(
                url="https://example.org/synthetic",
                content="synthetic",
                query="fixture",
                observed_at=clock[0],
                related_funds=["000001"],
            )
        )
        cutoff = clock[0] + timedelta(seconds=1)
        bundle = inputs.freeze_sentiment_inputs(
            live.ledger,
            live.paper,
            cycle_id=cycle["cycle_id"],
            fund_code="000001",
            method_id=sentiment_method.method_id,
            evidence_ids=[evidence.evidence_id],
            information_cutoff=cutoff,
        )
        clock[0] += timedelta(seconds=2)
        delta = 0.1 if downward else -0.1
        request = baseline.model_dump(include=set(ForecastInput.model_fields))
        request.update(
            method_id=sentiment_method.method_id,
            evidence_ids=[evidence.evidence_id],
            p_up=adjusted_probability(baseline.p_up, delta, read_policy(sentiment_method)),
            information_cutoff=cutoff,
            rationale="synthetic",
            context_adjustment={
                "baseline_prediction_id": baseline.prediction_id,
                "delta": delta,
                "support": "directional",
            },
        )
        frozen_intent = intents.freeze_forecast_intent(
            live.ledger,
            live.paper,
            bundle_id=bundle["event"]["bundle_id"],
            request=ForecastInput.model_validate(request),
        )
        clock[0] += timedelta(seconds=1)
        original_append = live.ledger._append

        def advance_append(name, row):
            result = original_append(name, row)
            if name in ("predictions", freezes._EVENTS):
                clock[0] += timedelta(seconds=1)
            return result

        monkeypatch.setattr(live.ledger, "_append", advance_append)
        prediction = intents.add_sentiment_forecast(
            live.ledger, live.paper, intent_id=frozen_intent["event"]["intent_id"]
        )["prediction"]
        clock[0] += timedelta(seconds=1)
        advice = live._partial_intent(
            prediction,
            {"target_nav_date": str(target), "deadline": deadline.isoformat()},
            thresholds,
        )
        frozen_advice = freezes.freeze_advice(
            live.ledger,
            live.paper,
            forecast_intent_id=frozen_intent["event"]["intent_id"],
            prediction_id=prediction.prediction_id,
            advice=advice,
        )
        assert frozen_advice["status"] == "complete"
        monkeypatch.setattr(live.ledger, "_append", original_append)
        clock[0] += timedelta(seconds=1)
        if legacy or same_cycle_time:
            # 在隔离的合成账本直接构造旧行为，供审计识别历史时序未知。
            original_record = live.paper.record_advice_batch

            def record_then_advance(*args, **kwargs):
                result = original_record(*args, **kwargs)
                clock[0] += timedelta(seconds=1)
                return result

            monkeypatch.setattr(live.paper, "record_advice_batch", record_then_advance)
            _, history = live._cycle_history(
                json.loads((live.root / "cycle-latest.json").read_bytes())
            )
            live._orders(
                "sentiment",
                [prediction],
                history,
                target,
                deadline,
                only_selected=True,
                thresholds=thresholds,
            )
            monkeypatch.setattr(live.paper, "record_advice_batch", original_record)
            atomic_json(
                live.root / "applications" / f"{target}.json",
                dict(
                    schema_version=2,
                    target_nav_date=str(target),
                    base_nav_date=str(base),
                    deadline=deadline.isoformat(),
                    snapshot_sha256=digest,
                    method_id=sentiment_method.method_id,
                    thresholds=thresholds,
                    funds={
                        "000001": {
                            "prediction_id": prediction.prediction_id,
                            "status": "applied",
                            "intent": advice,
                        }
                    },
                ),
            )
        else:
            original_record = live.paper._record_advice_batch_tx

            def record_then_advance(*args, **kwargs):
                result = original_record(*args, **kwargs)
                clock[0] += timedelta(seconds=1)
                return result

            monkeypatch.setattr(live.paper, "_record_advice_batch_tx", record_then_advance)
            live.apply_sentiment(sentiment_method.method_id, fund_code="000001")
            monkeypatch.setattr(live.paper, "_record_advice_batch_tx", original_record)
        return frozen_advice, prediction

    buy = issue(date(2025, 3, 4), False)
    clock[0] = datetime(2025, 3, 4, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    rows = [
        dict(fund_code="000001", nav_date="2025-03-04", nav="1", observed_at=clock[0].isoformat())
    ]
    live.paper.advance(rows)
    clock[0] = datetime(2025, 3, 5, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.paper.advance(rows)
    market["last"] = date(2025, 3, 5)
    original_submit = live.paper._submit_order_tx
    if two_sales:

        def half_sale(*args, **kwargs):
            if kwargs.get("side") == "sell":
                kwargs["units"] = str(Decimal(str(kwargs["units"])) / 2)
            return original_submit(*args, **kwargs)

        monkeypatch.setattr(live.paper, "_submit_order_tx", half_sale)
    sell = issue(date(2025, 3, 6), True)
    monkeypatch.setattr(live.paper, "_submit_order_tx", original_submit)
    clock[0] = datetime(2025, 3, 6, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    rows.append(
        dict(fund_code="000001", nav_date="2025-03-06", nav="1.2", observed_at=clock[0].isoformat())
    )
    live.paper.advance(rows)
    clock[0] = datetime(2025, 3, 10, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.paper.advance(rows)
    pairs = {"buy": buy, "sell": sell}
    if two_sales:
        market["last"] = date(2025, 3, 10)
        pairs["second_sell"] = issue(date(2025, 3, 11), True)
        clock[0] = datetime(2025, 3, 11, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
        rows.append(
            dict(
                fund_code="000001",
                nav_date="2025-03-11",
                nav="1.3",
                observed_at=clock[0].isoformat(),
            )
        )
        live.paper.advance(rows)
        clock[0] = datetime(2025, 3, 17, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
        live.paper.advance(rows)
    return live, pairs


@pytest.mark.parametrize("frozen_trades", ["legacy"], indirect=True)
def test_v1_buy_sale_remain_available_but_proven_workflow_unknown(frozen_trades):
    live, pairs = frozen_trades
    assert pairs["buy"][1].prediction_id != pairs["sell"][1].prediction_id
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["summary"]["identity_unknown"] == 1
    assert not result["alert_authorized"]


@pytest.mark.parametrize("frozen_trades", ["same_cycle_time"], indirect=True)
def test_v2_simulation_at_cycle_input_same_time_remains_unverified(frozen_trades):
    live, pairs = frozen_trades
    assert pairs["buy"][0]["cycle_order_authentication"] == "unknown"
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["summary"]["identity_unknown"] == 1
    assert not result["alert_authorized"]


def test_frozen_buy_and_sale_link_without_writes(frozen_trades):
    live, _ = frozen_trades
    before = {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")}
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 1
    assert result["application_authentication"] == "current_content_only"
    assert result["order_persistence_timing"] == "unknown"
    assert result["historical_initial_cash_authentication"] == "unknown"
    assert result["alert_authorized"] is False
    assert {p: p.read_bytes() for p in live.ledger.root.glob("*.jsonl")} == before


@pytest.mark.parametrize("different_prediction", [False, True])
def test_v3_and_legacy_source_conflict_never_counts(
    frozen_trades, monkeypatch, different_prediction
):
    from fund_research import main_strategy_rolling_action as rolling

    live, pairs = frozen_trades
    prediction = pairs["buy"][1]
    fake = {
        "identity": {
            "fund_code": prediction.fund_code,
            "target_date": prediction.target_nav_date.isoformat(),
            "action": {
                "prediction_id": "different" if different_prediction else prediction.prediction_id
            },
        }
    }
    monkeypatch.setattr(rolling, "_records", lambda *_: ({"event": fake}, {}, {}))
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["summary"]["identity_unknown"] == 1


def test_v3_verifier_routes_paid_trade_to_existing_profit_audit(frozen_trades, monkeypatch):
    """使用真实模拟买卖和净值；V3 来源 verifier 由隔离替身提供。"""
    from fund_research import main_strategy_rolling_action as rolling
    from fund_research import main_strategy_v3_history as v3_history
    from fund_research.provisional_workflow_win_rate import decide_provisional_win_rate

    live, pairs = frozen_trades
    events = {}
    cycle_by_prediction = {}
    for name, (frozen, prediction) in pairs.items():
        events[name] = {
            "identity": {
                "fund_code": prediction.fund_code,
                "target_date": prediction.target_nav_date.isoformat(),
                "action": {"prediction_id": prediction.prediction_id},
            }
        }
        cycle_by_prediction[prediction.prediction_id] = frozen["event"]["cycle_id"]
    monkeypatch.setattr(rolling, "_records", lambda *_: (events, {}, {}))
    monkeypatch.setattr(freezes, "_records", lambda *_: ({}, {}, {}))
    monkeypatch.setattr(
        v3_history,
        "verify_v3_trade_locked",
        lambda _session, _db, *, prediction, intent, order: {
            "cycle_id": cycle_by_prediction[prediction.prediction_id],
            "decision_source": "nav_baseline",
        },
    )
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 1, result
    assert result["alert_authorized"] is False
    batch = next(item for item in result["batches"] if item["workflow_status"] == "associated")
    assert batch["identity"]["buy"]["decision_source"] == "nav_baseline"
    assert batch["identity"]["sales"][0]["decision_source"] == "nav_baseline"
    decision = decide_provisional_win_rate(result)
    assert decision["sample"]["completed_associated"] == 1
    assert decision["sample"]["completed_associated"] < 20


def test_directly_registered_legacy_prediction_is_unknown(sentiment_cycles):
    live, _ = sentiment_cycles
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"
    assert result["alert_authorized"] is False


@pytest.mark.parametrize("frozen_trades", [True], indirect=True)
def test_two_partial_sales_each_need_proof(frozen_trades):
    live, pairs = frozen_trades
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 1
    assert len(result["batches"][0]["identity"]["sales"]) == 2
    freeze_id = pairs["second_sell"][0]["event"]["freeze_id"]
    path = live.ledger.root / f"{freezes._RECEIPTS}.jsonl"
    rows = [x for x in live.ledger._read(freezes._RECEIPTS) if x["freeze_id"] != freeze_id]
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("part", [freezes._EVENTS, freezes._COMPLETIONS, freezes._RECEIPTS])
def test_missing_each_advice_proof_is_unknown(frozen_trades, side, part):
    live, pairs = frozen_trades
    freeze_id = pairs[side][0]["event"]["freeze_id"]
    path = live.ledger.root / f"{part}.jsonl"
    rows = [x for x in live.ledger._read(part) if x["freeze_id"] != freeze_id]
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_missing_application_is_unknown(frozen_trades, side):
    live, pairs = frozen_trades
    target = pairs[side][1].target_nav_date
    (live.root / "applications" / f"{target}.json").unlink()
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


@pytest.mark.parametrize("kind", ["top_duplicate", "nested_duplicate", "nan", "infinity"])
def test_ambiguous_application_json_is_unknown(frozen_trades, kind):
    live, pairs = frozen_trades
    path = live.root / "applications" / f"{pairs['buy'][1].target_nav_date}.json"
    raw = path.read_text()
    if kind == "top_duplicate":
        raw = raw.replace('"method_id":', '"method_id":"conflicting", "method_id":', 1)
    elif kind == "nested_duplicate":
        raw = raw.replace('"probability":', '"probability":0.1, "probability":', 1)
    else:
        raw = raw.replace(
            "{", '{"invalid_value":' + ("NaN" if kind == "nan" else "Infinity") + ",", 1
        )
    path.write_text(raw)
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


@pytest.mark.parametrize("number", ["1e999", "-1e999"])
def test_nested_exponent_overflow_is_unknown(frozen_trades, number):
    live, pairs = frozen_trades
    path = live.root / "applications" / f"{pairs['buy'][1].target_nav_date}.json"
    path.write_text(path.read_text().replace("{", '{"extra":{"numeric":' + number + "},", 1))
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"
    assert "nonfinite" in result["batches"][0]["workflow_reason"]


def test_nested_finite_exponent_remains_valid(frozen_trades):
    live, pairs = frozen_trades
    path = live.root / "applications" / f"{pairs['buy'][1].target_nav_date}.json"
    path.write_text(path.read_text().replace("{", '{"extra":{"numeric":1e308},', 1))
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 1


def test_duplicate_guard_account_and_missing_primary_key_is_unknown(frozen_trades):
    live, _ = frozen_trades
    with sqlite3.connect(live.paper.path) as db:
        db.execute("ALTER TABLE accounts RENAME TO previous_accounts")
        db.execute("CREATE TABLE accounts (id TEXT, state TEXT NOT NULL)")
        db.execute("INSERT INTO accounts SELECT * FROM previous_accounts")
        db.execute("INSERT INTO accounts SELECT * FROM previous_accounts WHERE id='frequency'")
        db.execute("DROP TABLE previous_accounts")
        db.commit()
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"
    assert "schema or primary key" in result["batches"][0]["workflow_reason"]


def test_parser_change_after_last_snapshot_read_is_unknown(frozen_trades, monkeypatch):
    from fund_research import nav_snapshot_csv
    from fund_research import workflow_proof_audit as module

    live, _ = frozen_trades
    original = module._forecast_snapshot_history
    calls = []

    def drift(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(True)
        if len(calls) == 4:
            monkeypatch.setattr(nav_snapshot_csv, "PARSER_ID", "changed-after-last-parse")
        return result

    monkeypatch.setattr(module, "_forecast_snapshot_history", drift)
    result = audit_proven_workflow(live)
    assert len(calls) == 4
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"
    assert "parser environment" in result["batches"][0]["workflow_reason"]


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_same_advice_and_freeze_receipt_time_is_unknown(frozen_trades, side):
    live, pairs = frozen_trades
    freeze = pairs[side][0]
    request = freeze["event"]["advice"]["request_id"]
    with live.paper._connect() as db:
        db.execute("BEGIN IMMEDIATE")
        state = live.paper._load(db, "sentiment")
        row = next(a for a in state["advices"] if a["intent"]["request_id"] == request)
        row["recorded_at"] = freeze["completion_receipt"]["observed_at"]
        live.paper._save(db, state)
        db.commit()
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_changed_original_evidence_is_unknown(frozen_trades, side):
    live, pairs = frozen_trades
    evidence_id = pairs[side][1].evidence_ids[0]
    path = live.ledger.root / "evidence.jsonl"
    rows = live.ledger._read("evidence")
    next(r for r in rows if r["evidence_id"] == evidence_id)["content"] = "changed"
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    result = audit_proven_workflow(live)
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


def test_wal_account_write_during_audit_is_rejected(frozen_trades, monkeypatch):
    from fund_research import workflow_proof_audit as module

    live, _ = frozen_trades
    with sqlite3.connect(live.paper.path) as db:
        db.execute("PRAGMA journal_mode=WAL")
    original = module._forecast_snapshot_history
    done = []

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        if not done:
            with sqlite3.connect(live.paper.path) as db:
                row = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()
                state = json.loads(row[0])
                state["synthetic_revision"] = 1
                db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
                db.commit()
            done.append(True)
        return result

    monkeypatch.setattr(module, "_forecast_snapshot_history", mutate)
    with pytest.raises(ValueError, match="account (view or clock )?changed"):
        audit_proven_workflow(live)
    assert done
