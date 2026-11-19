"""以临时账本串联真实周期登记、频率预测、模拟交易和 workflow 归属审计。

买卖分别在预测前冻结周期，使用受控时钟核验时序；注入验证器按真实登记结果检查
模拟账户数据库及账户身份。篡改和删除操作仅作用于 pytest 临时目录中的合成文件，
不访问网络、正式账户或外部服务，局部统计保留来源与公司行为覆盖未知的边界。
"""

import json
import stat
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import test_live

from fund_research import forward_cycle_registry as registry
from fund_research import trusted_model_bytes
from fund_research.context_adjustment import adjusted_probability, read_policy
from fund_research.forward import issue_frequency, register_forward_method
from fund_research.ledger import validate_history
from fund_research.live import atomic_json
from fund_research.models import EvidenceInput, ForecastInput
from fund_research.paired_portfolio_protocol import _digest
from fund_research.paper import _instant
from fund_research.workflow_trade_audit import audit_workflow


def registry_verifier(live):
    """示例消费者显式核验周期证明和账户范围；应用证明仍属于调用方职责。"""

    def verify(account, prediction, intent, order):
        cycle = registry.read_cycle_for_target(live.ledger, prediction.target_nav_date)
        guard = cycle["event"]["guard"]
        path = Path(live.paper.path).absolute()
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or path.resolve(strict=True) != path
            or guard["paper_path"] != str(path)
            or (guard["paper_dev"], guard["paper_ino"]) != (info.st_dev, info.st_ino)
            or account not in guard["account_ids"]
            or _instant(cycle["proof"]["completed_at"]) >= prediction.issued_at
        ):
            raise ValueError("cycle proof or paper guard mismatch")
        return {"cycle": cycle, "application_verified": False}

    return verify


def current_sentiment_verifier(live):
    """current_content_only：核对当前清单内容；不认证持久化完成时刻。"""
    verify_cycle = registry_verifier(live)

    def verify(account, prediction, intent, order):
        proof = verify_cycle(account, prediction, intent, order)
        context = proof["cycle"]["context"]
        path = live.root / "applications" / f"{prediction.target_nav_date}.json"
        application = json.loads(path.read_bytes())
        frozen_cycle = {
            **context,
            "frequency_method_id": context["method_id"],
            "strategy_thresholds": context["thresholds"],
        }
        status = live._partial_application_status(
            frozen_cycle, context["snapshot_sha256"], application
        )
        entry = application["funds"][intent.fund_code]
        if (
            account != "sentiment"
            or application["method_id"] != prediction.method_id
            or entry["prediction_id"] != prediction.prediction_id
            or entry["intent"] != intent.model_dump(mode="json")
            or entry["status"] != "applied"
            or status["application"]["funds"][intent.fund_code]["status"] != "applied"
        ):
            raise ValueError("current sentiment application mismatch")
        return {**proof, "application_verified": True}

    return verify


@pytest.fixture
def real_cycles(tmp_path):
    live, clock, market = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    method = register_forward_method(live.ledger, fund_codes=list(live.funds), lookback_dates=3)

    def issue(target, *, downward):
        base = clock[0].date()
        frames = []
        for code in live.funds:
            frame = live.fetcher(code)
            if downward:
                frame["unit_nav"] = [1.5 - i * 0.01 for i in range(len(frame))]
            frames.append(frame)
        path = live.root / f"synthetic-{base}.csv"
        pd.concat(frames).to_csv(path, index=False)
        cutoff = clock[0]
        deadline = cutoff + timedelta(minutes=14)
        context = dict(
            base_nav_date=str(base),
            target_nav_date=str(target),
            deadline=deadline.isoformat(),
            information_cutoff=cutoff.isoformat(),
            snapshot_path=str(path),
            snapshot_sha256=sha256(path.read_bytes()).hexdigest(),
            method_id=method.method_id,
            funds={code: fund.rules.model_dump(mode="json") for code, fund in live.funds.items()},
            thresholds=dict(
                buy_threshold=live.settings.buy_threshold,
                sell_threshold=live.settings.sell_threshold,
            ),
        )
        frozen = registry.freeze_cycle(live.ledger, live.paper, context)
        clock[0] += timedelta(seconds=1)
        predictions = issue_frequency(
            live.ledger,
            path,
            fund_codes=list(live.funds),
            target_nav_date=target,
            information_cutoff=cutoff,
            deadline=deadline,
            method_id=method.method_id,
            expected_base_date=base,
            lookback_dates=3,
            reject_late=True,
        )
        prediction = next(p for p in predictions if p.fund_code == "000001")
        history = validate_history(pd.read_csv(path, dtype={"fund_code": str}), clock[0])
        live._orders("frequency", [prediction], history, target, deadline)
        return frozen, prediction

    first, buy_prediction = issue(date(2025, 3, 4), downward=False)
    clock[0] = datetime(2025, 3, 4, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    rows = [
        dict(fund_code="000001", nav_date="2025-03-04", nav="1", observed_at=clock[0].isoformat())
    ]
    live.paper.advance(rows)
    clock[0] = datetime(2025, 3, 5, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.paper.advance(rows)
    market["last"] = date(2025, 3, 5)
    second, sell_prediction = issue(date(2025, 3, 6), downward=True)
    clock[0] = datetime(2025, 3, 6, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    rows.append(
        dict(fund_code="000001", nav_date="2025-03-06", nav="1.2", observed_at=clock[0].isoformat())
    )
    live.paper.advance(rows)
    clock[0] = datetime(2025, 3, 10, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.paper.advance(rows)
    return live, {"buy": (first, buy_prediction), "sell": (second, sell_prediction)}


@pytest.fixture
def sentiment_cycles(tmp_path):
    live, clock, market = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    frequency = register_forward_method(live.ledger, fund_codes=list(live.funds), lookback_dates=3)
    sentiment = live.ledger.add_method(
        name="synthetic bounded sentiment",
        hypothesis="synthetic",
        files={
            "config/context-adjustment-policy.json": Path(
                "config/context-adjustment-policy.json"
            ).read_text()
        },
    )

    def issue(target, *, downward):
        base, cutoff = clock[0].date(), clock[0]
        deadline = cutoff + timedelta(minutes=14)
        frames = []
        for code in live.funds:
            frame = live.fetcher(code)
            if downward:
                frame["unit_nav"] = [1.5 - i * 0.01 for i in range(len(frame))]
            frames.append(frame)
        path = live.root / f"synthetic-sentiment-{base}.csv"
        pd.concat(frames).to_csv(path, index=False)
        digest = sha256(path.read_bytes()).hexdigest()
        rules = {code: fund.rules.model_dump(mode="json") for code, fund in live.funds.items()}
        thresholds = dict(
            buy_threshold=live.settings.buy_threshold, sell_threshold=live.settings.sell_threshold
        )
        context = dict(
            base_nav_date=str(base),
            target_nav_date=str(target),
            deadline=deadline.isoformat(),
            information_cutoff=cutoff.isoformat(),
            snapshot_path=str(path),
            snapshot_sha256=digest,
            method_id=frequency.method_id,
            funds=rules,
            thresholds=thresholds,
        )
        frozen = registry.freeze_cycle(live.ledger, live.paper, context)
        atomic_json(
            live.root / "cycle-latest.json",
            dict(
                generated_at=cutoff.isoformat(),
                base_nav_date=str(base),
                target_nav_date=str(target),
                snapshot=str(path),
                snapshot_sha256=digest,
                frequency_method_id=frequency.method_id,
                fund_rules=rules,
                strategy_thresholds=thresholds,
                deadline=deadline.isoformat(),
                bootstrap=False,
                information_cutoff=cutoff.isoformat(),
                baseline_status="ready",
                registry={"schema": "forward_cycle_registry_v1", "cycle_id": frozen["cycle_id"]},
                shadow_config={"enabled": False},
            ),
        )
        clock[0] += timedelta(seconds=1)
        baselines = issue_frequency(
            live.ledger,
            path,
            fund_codes=list(live.funds),
            target_nav_date=target,
            information_cutoff=cutoff,
            deadline=deadline,
            method_id=frequency.method_id,
            expected_base_date=base,
            lookback_dates=3,
            reject_late=True,
        )
        baseline = next(p for p in baselines if p.fund_code == "000001")
        clock[0] += timedelta(seconds=1)
        evidence = live.ledger.add_evidence(
            EvidenceInput(
                url="https://example.org/synthetic",
                content="synthetic",
                query="fixture",
                observed_at=clock[0],
                related_funds=["000001"],
            )
        )
        evidence_cutoff = clock[0]
        clock[0] += timedelta(seconds=1)
        delta = 0.1 if downward else -0.1
        request = baseline.model_dump(include=set(ForecastInput.model_fields))
        request.update(
            method_id=sentiment.method_id,
            evidence_ids=[evidence.evidence_id],
            p_up=adjusted_probability(baseline.p_up, delta, read_policy(sentiment)),
            information_cutoff=evidence_cutoff,
            rationale="synthetic sentiment",
            context_adjustment={
                "baseline_prediction_id": baseline.prediction_id,
                "delta": delta,
                "support": "directional",
            },
        )
        prediction = live.ledger.add_forecast(ForecastInput.model_validate(request), snapshot=path)
        # 构造旧版本已执行申请，供历史账本审计；当前入口只读取旧周期。
        expected = live._partial_intent(
            prediction,
            {"target_nav_date": str(target), "deadline": deadline.isoformat()},
            thresholds,
        )
        application = {
            "schema_version": 2,
            "target_nav_date": str(target),
            "base_nav_date": str(base),
            "deadline": deadline.isoformat(),
            "snapshot_sha256": digest,
            "method_id": sentiment.method_id,
            "thresholds": thresholds,
            "funds": {
                "000001": {
                    "prediction_id": prediction.prediction_id,
                    "status": "planned",
                    "intent": expected,
                }
            },
        }
        application_path = live.root / "applications" / f"{target}.json"
        atomic_json(application_path, application)
        history = validate_history(pd.read_csv(path, dtype={"fund_code": str}), clock[0])
        live._orders(
            "sentiment",
            [prediction],
            history,
            target,
            deadline,
            only_selected=True,
            thresholds=thresholds,
        )
        application["funds"]["000001"]["status"] = live._partial_advice_outcome(expected)
        atomic_json(application_path, application)
        return frozen, prediction

    first, buy = issue(date(2025, 3, 4), downward=False)
    clock[0] = datetime(2025, 3, 4, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    rows = [
        dict(fund_code="000001", nav_date="2025-03-04", nav="1", observed_at=clock[0].isoformat())
    ]
    live.paper.advance(rows)
    clock[0] = datetime(2025, 3, 5, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.paper.advance(rows)
    market["last"] = date(2025, 3, 5)
    second, sell = issue(date(2025, 3, 6), downward=True)
    clock[0] = datetime(2025, 3, 6, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    rows.append(
        dict(fund_code="000001", nav_date="2025-03-06", nav="1.2", observed_at=clock[0].isoformat())
    )
    live.paper.advance(rows)
    clock[0] = datetime(2025, 3, 10, 20, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
    live.paper.advance(rows)
    return live, {"buy": (first, buy), "sell": (second, sell)}


def replace_ledger(ledger, name, records):
    (ledger.root / f"{name}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    )


def test_actual_registry_contexts_bind_both_trades(real_cycles):
    live, cycles = real_cycles
    for cycle, prediction in cycles.values():
        assert _instant(cycle["proof"]["completed_at"]) < prediction.issued_at
        guard = cycle["event"]["guard"]
        path = Path(live.paper.path).absolute()
        info = path.stat()
        assert guard["paper_path"] == str(path)
        assert (guard["paper_dev"], guard["paper_ino"]) == (info.st_dev, info.st_ino)
        assert "frequency" in guard["account_ids"]
    assert cycles["buy"][1].p_up == 1.0 and cycles["sell"][1].p_up == 0.0
    result = audit_workflow(live, "frequency", cycle_verifier=registry_verifier(live))
    assert result["summary"] == {"associated_completed": 1, "profitable": 1, "identity_unknown": 0}
    case = next(c for c in result["batches"] if c["status"] == "completed")
    assert case["workflow_status"] == "associated"
    assert case["identity"]["buy"]["cycle_id"] == cycles["buy"][0]["cycle_id"]
    assert case["identity"]["sales"][0]["cycle_id"] == cycles["sell"][0]["cycle_id"]
    assert result["association_authentication"] == "caller_declared"
    assert result["account_totals_consistency"] == "not_verified"
    assert result["corporate_action_coverage"] == "unknown"
    assert result["alert_authorized"] is False


def test_actual_sentiment_applications_bind_both_trades(sentiment_cycles):
    live, cycles = sentiment_cycles
    for cycle, prediction in cycles.values():
        assert _instant(cycle["proof"]["completed_at"]) < prediction.issued_at
        assert prediction.context_adjustment is not None and prediction.evidence_ids
        application = json.loads(
            (live.root / "applications" / f"{prediction.target_nav_date}.json").read_bytes()
        )
        assert application["method_id"] == prediction.method_id
        assert (
            application["funds"][prediction.fund_code]["prediction_id"] == prediction.prediction_id
        )
    result = audit_workflow(live, "sentiment", cycle_verifier=current_sentiment_verifier(live))
    assert result["summary"] == {"associated_completed": 1, "profitable": 1, "identity_unknown": 0}
    case = next(c for c in result["batches"] if c["status"] == "completed")
    assert case["identity"]["buy"]["cycle_id"] == cycles["buy"][0]["cycle_id"]
    assert case["identity"]["sales"][0]["cycle_id"] == cycles["sell"][0]["cycle_id"]
    assert result["association_authentication"] == "caller_declared"
    assert result["alert_authorized"] is False
    # 未提供申请内容核验声明时保持未知。
    without_application = audit_workflow(live, "sentiment", cycle_verifier=registry_verifier(live))
    assert without_application["summary"]["associated_completed"] == 0
    assert "application proof unavailable" in without_application["batches"][0]["workflow_reason"]


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("change", ["missing", "method", "intent"])
def test_sentiment_missing_or_conflicting_application_is_unknown(sentiment_cycles, side, change):
    live, cycles = sentiment_cycles
    prediction = cycles[side][1]
    path = live.root / "applications" / f"{prediction.target_nav_date}.json"
    if change == "missing":
        path.unlink()
    else:
        app = json.loads(path.read_bytes())
        if change == "method":
            app["method_id"] = "different-method"
        else:
            app["funds"]["000001"]["intent"]["probability"] = 0.42
        path.write_text(json.dumps(app))
    result = audit_workflow(live, "sentiment", cycle_verifier=current_sentiment_verifier(live))
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_recreated_application_exposes_current_content_only_boundary(sentiment_cycles, side):
    live, cycles = sentiment_cycles
    prediction = cycles[side][1]
    path = live.root / "applications" / f"{prediction.target_nav_date}.json"
    original = path.read_bytes()
    path.unlink()
    missing = audit_workflow(live, "sentiment", cycle_verifier=current_sentiment_verifier(live))
    assert missing["summary"]["associated_completed"] == 0
    path.write_bytes(original)
    recreated = audit_workflow(live, "sentiment", cycle_verifier=current_sentiment_verifier(live))
    assert "current_content_only" in current_sentiment_verifier.__doc__
    assert recreated["summary"]["associated_completed"] == 1
    assert recreated["association_authentication"] == "caller_declared"
    assert recreated["cycle_authentication"] == "caller_declared"
    assert recreated["alert_authorized"] is False


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_rewritten_evidence_exposes_current_content_only_boundary(sentiment_cycles, side):
    live, cycles = sentiment_cycles
    prediction = cycles[side][1]
    evidence = live.ledger._read("evidence")
    item = next(row for row in evidence if row["evidence_id"] == prediction.evidence_ids[0])
    item["content"] = "synthetic content replaced after forecast"
    replace_ledger(live.ledger, "evidence", evidence)
    # 当前依赖入口核对引用和时间；原文历史不可由该记录自证。
    result = audit_workflow(live, "sentiment", cycle_verifier=current_sentiment_verifier(live))
    assert result["summary"]["associated_completed"] == 1
    assert result["association_authentication"] == "caller_declared"
    assert result["cycle_authentication"] == "caller_declared"
    assert result["alert_authorized"] is False
    replace_ledger(
        live.ledger,
        "evidence",
        [row for row in evidence if row["evidence_id"] != item["evidence_id"]],
    )
    missing = audit_workflow(live, "sentiment", cycle_verifier=current_sentiment_verifier(live))
    assert missing["summary"]["associated_completed"] == 0
    assert "证据不存在" in missing["batches"][0]["workflow_reason"]


def test_symlink_to_original_database_cannot_satisfy_guard(real_cycles):
    live, _ = real_cycles
    path = Path(live.paper.path)
    moved = path.with_name("moved.sqlite3")
    path.rename(moved)
    path.symlink_to(moved)
    # 链接仍指向同一 inode，但登记的是原本的规范普通文件路径。
    result = audit_workflow(live, "frequency", cycle_verifier=registry_verifier(live))
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"
    assert "paper guard mismatch" in result["batches"][0]["workflow_reason"]


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("record", ["event", "receipt", "proof"])
def test_missing_actual_proof_excludes_completed_trade(real_cycles, side, record):
    live, cycles = real_cycles
    event_id = cycles[side][0]["event"]["event_id"]
    name = {"event": registry._EVENTS, "receipt": registry._RECEIPTS, "proof": registry._PROOFS}[
        record
    ]
    rows = [r for r in live.ledger._read(name) if r["event_id"] != event_id]
    replace_ledger(live.ledger, name, rows)
    result = audit_workflow(live, "frequency", cycle_verifier=registry_verifier(live))
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_context_tampering_is_unknown(real_cycles, side):
    live, cycles = real_cycles
    event_id = cycles[side][0]["event"]["event_id"]
    events = live.ledger._read(registry._EVENTS)
    event = next(row for row in events if row["event_id"] == event_id)
    event["context"]["thresholds"]["buy_threshold"] = 0.99
    replace_ledger(live.ledger, registry._EVENTS, events)
    result = audit_workflow(live, "frequency", cycle_verifier=registry_verifier(live))
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_rehashed_context_still_must_match_the_strategy_policy(real_cycles, side):
    live, cycles = real_cycles
    event_id = cycles[side][0]["event"]["event_id"]
    events = live.ledger._read(registry._EVENTS)
    receipts = live.ledger._read(registry._RECEIPTS)
    proofs = live.ledger._read(registry._PROOFS)
    event = next(row for row in events if row["event_id"] == event_id)
    event["context"]["thresholds"]["buy_threshold"] = 0.99
    raw = json.dumps(
        event["context"], sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    event["cycle_id"] = trusted_model_bytes.put_bytes(live.ledger.root / registry._ARTIFACTS, raw)
    event["event_sha256"] = _digest({k: v for k, v in event.items() if k != "event_sha256"})
    receipt = next(row for row in receipts if row["event_id"] == event_id)
    receipt["event_sha256"] = event["event_sha256"]
    receipt["receipt_sha256"] = _digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
    proof = next(row for row in proofs if row["event_id"] == event_id)
    proof["receipt_sha256"] = receipt["receipt_sha256"]
    proof["proof_sha256"] = _digest({k: v for k, v in proof.items() if k != "proof_sha256"})
    replace_ledger(live.ledger, registry._EVENTS, events)
    replace_ledger(live.ledger, registry._RECEIPTS, receipts)
    replace_ledger(live.ledger, registry._PROOFS, proofs)
    assert registry.read_cycle(live.ledger, event["cycle_id"])["context"] == event["context"]
    result = audit_workflow(live, "frequency", cycle_verifier=registry_verifier(live))
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"
    assert "cycle context mismatch" in result["batches"][0]["workflow_reason"]


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("field", ["database", "account"])
def test_guard_scope_must_match_actual_paper_and_account(real_cycles, side, field):
    live, cycles = real_cycles
    event_id = cycles[side][0]["event"]["event_id"]
    events = live.ledger._read(registry._EVENTS)
    receipts = live.ledger._read(registry._RECEIPTS)
    proofs = live.ledger._read(registry._PROOFS)
    event = next(row for row in events if row["event_id"] == event_id)
    if field == "database":
        event["guard"]["paper_ino"] += 1
    else:
        event["guard"]["account_ids"].remove("frequency")
    event["event_sha256"] = _digest({k: v for k, v in event.items() if k != "event_sha256"})
    receipt = next(row for row in receipts if row["event_id"] == event_id)
    receipt["event_sha256"] = event["event_sha256"]
    receipt["receipt_sha256"] = _digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
    proof = next(row for row in proofs if row["event_id"] == event_id)
    proof["receipt_sha256"] = receipt["receipt_sha256"]
    proof["proof_sha256"] = _digest({k: v for k, v in proof.items() if k != "proof_sha256"})
    replace_ledger(live.ledger, registry._EVENTS, events)
    replace_ledger(live.ledger, registry._RECEIPTS, receipts)
    replace_ledger(live.ledger, registry._PROOFS, proofs)
    # 完整的未签名哈希链能读取；验证器仍须将声明的 guard 与真实账户核对。
    assert registry.read_cycle(live.ledger, event["cycle_id"])["event"]["guard"] == event["guard"]
    result = audit_workflow(live, "frequency", cycle_verifier=registry_verifier(live))
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"
    assert "paper guard mismatch" in result["batches"][0]["workflow_reason"]


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_completion_after_prediction_is_unknown(real_cycles, side):
    live, cycles = real_cycles
    event_id = cycles[side][0]["event"]["event_id"]
    prediction = cycles[side][1]
    proofs = live.ledger._read(registry._PROOFS)
    proof = next(row for row in proofs if row["event_id"] == event_id)
    proof["completed_at"] = (prediction.issued_at + timedelta(seconds=1)).isoformat()
    proof["proof_sha256"] = _digest({k: v for k, v in proof.items() if k != "proof_sha256"})
    replace_ledger(live.ledger, registry._PROOFS, proofs)
    result = audit_workflow(live, "frequency", cycle_verifier=registry_verifier(live))
    assert result["summary"]["associated_completed"] == 0
    assert result["batches"][0]["workflow_status"] == "unknown"
