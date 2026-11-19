"""构建和归档已关联模拟交易的暂定研究案例。

build_provisional_trade_cases 在周期锁、账本锁和账户库写保留锁内复用
workflow_proof_audit，固定模拟买入、全部平仓卖出、预测及截止前依赖。已结清且
关联完整的批次按模拟净额给出暂定正负零标签；其余批次保留未知和原因。
archive_provisional_trade_cases 将案例追加到独立 Ledger 版本链，在案例文件和目录
同步后追加写后观察回执；回执时间是该案例版本标签可用时间的保守本机上界。
新回执和重新读取的既有回执均同步文件及目录；同步失败保留文件并拒绝交接。
输出可交给 trade_learning.prepare_trade_learning 检查时间隔离与数据充足性，
verified_provisional_case_snapshot 持上述锁核对最新版本与当前账户，向训练调用方
交接案例和写后回执身份；当前内容变化、归档损坏或缺失时明确报错。
不会伪造 trade_case_archive 的 verified_snapshot 或调用训练、行情及交易入口。
来源、独立时间、公司行为覆盖、历史初始本金和账户总额均保持现有审计状态。
目录被绕锁替换或整体回滚、回执本身的写后时序及外部来源真实性仍为未知。
"""

import os
import sqlite3
import uuid
from collections import Counter
from contextlib import closing, contextmanager
from datetime import date
from decimal import Decimal
from pathlib import Path

from . import paired_portfolio_protocol as directories
from .daily_supervision import read_account_snapshots
from .models import Forecast
from .paper import _instant
from .trade_case_archive import _content_hash
from .trade_learning import prepare_trade_learning
from .workflow_proof_audit import audit_proven_workflow

_EVENTS = "provisional_trade_case_events"
_RECEIPTS = "provisional_trade_case_receipts"
_QUALITY = "provisional_simulated_ledger"


def _records_by_id(ledger, name, field):
    records = ledger.records(name)
    counts = Counter(item[field] for item in records)
    if any(count != 1 for count in counts.values()):
        raise ValueError(f"duplicate {name} identity")
    return {item[field]: item for item in records}


def _project(ledger, state, batch, records):
    """恢复被审计买单的预测输入、材料和持仓时间，不引入平仓后材料。"""
    predictions, methods, evidence, annotations = records
    identity = batch["identity"]
    if any(
        methods[item["method_id"]]["name"] == "pooled_recent_up_frequency"
        for item in (identity["buy"], *identity["sales"])
    ):
        raise ValueError("missing-evidence fallback excluded from sentiment training")
    buy = next(order for order in state["orders"] if order["order_id"] == batch["buy_order_id"])
    prediction = Forecast.model_validate(predictions[identity["buy"]["prediction_id"]])
    dependencies = [prediction]
    if prediction.context_adjustment is not None:
        dependencies.append(
            Forecast.model_validate(
                predictions[prediction.context_adjustment.baseline_prediction_id]
            )
        )
    ledger.validate_forecast_dependencies(dependencies)
    evidence_ids = {key for item in dependencies for key in item.evidence_ids}
    snapshot_ids = {key for item in dependencies for key in item.sentiment_snapshot_ids}
    sources = [evidence[key] for key in sorted(evidence_ids)]
    snapshots = [ledger.sentiment_snapshot(key) for key in sorted(snapshot_ids)]
    annotation_ids = {
        key for snap in snapshots for key in snap["result"]["manifest"]["annotation_ids"]
    }
    cited_annotations = [annotations[key] for key in sorted(annotation_ids)]
    method_ids = {item.method_id for item in dependencies} | {
        snap["result"]["manifest"][key]
        for snap in snapshots
        for key in ("annotation_method_id", "feature_method_id")
    }
    sales = [
        next(order for order in state["orders"] if order["order_id"] == item["order_id"])
        for item in identity["sales"]
    ]
    start = date.fromisoformat(buy["execution_date"])
    end = max(date.fromisoformat(sale["confirm_date"]) for sale in sales)
    if end < start:
        raise ValueError("invalid holding interval")
    return dict(
        prediction=prediction.model_dump(mode="json"),
        method=methods[prediction.method_id],
        method_dependencies={key: methods[key] for key in sorted(method_ids)},
        evidence=sources,
        sentiment_snapshots=snapshots,
        annotations=cited_annotations,
        baseline_predictions=[item.model_dump(mode="json") for item in dependencies[1:]],
        forecast_snapshot={"sha256": prediction.data_snapshot_sha256},
        grouping={
            "fund_code": prediction.fund_code,
            "target_nav_date": prediction.target_nav_date.isoformat(),
            "holding_start": start.isoformat(),
            "holding_end": end.isoformat(),
        },
    )


@contextmanager
def _reserve_account(session):
    """阻止独立 PaperStore 在读取、归档及回执期间改写账户。"""
    path = Path(session.paper.path).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            yield path
        finally:
            db.rollback()


def _build_reserved(session, path):
    """周期锁、账本锁及账户库写保留锁由调用者持有。"""
    view = read_account_snapshots(path, "sentiment", include_requests=True)
    audit = audit_proven_workflow(session, "sentiment")
    current = read_account_snapshots(path, "sentiment", include_requests=True)
    if _content_hash(view) != _content_hash(current):
        raise ValueError("account view changed during case projection")
    state = view["state"]
    records = (
        _records_by_id(session.ledger, "predictions", "prediction_id"),
        _records_by_id(session.ledger, "methods", "method_id"),
        _records_by_id(session.ledger, "evidence", "evidence_id"),
        _records_by_id(session.ledger, "annotations", "annotation_id"),
    )
    cases = []
    for batch in audit["batches"]:
        case = dict(
            account_id="sentiment",
            buy_order_id=batch["buy_order_id"],
            status=batch["status"],
            label="unknown",
            label_quality=_QUALITY,
            label_available_at=None,
            final_profit_exact=None,
            reasons=list(batch["reasons"]),
            workflow_identity=batch["identity"],
            workflow_status=batch["workflow_status"],
            audit_limits={
                key: audit[key]
                for key in (
                    "corporate_action_coverage",
                    "price_source_authentication",
                    "source_authentication",
                    "inference_authentication",
                    "order_persistence_timing",
                    "historical_initial_cash_authentication",
                    "account_totals_consistency",
                    "application_authentication",
                )
            },
            independent_time_authentication="unknown",
        )
        if batch["status"] == "completed":
            try:
                if batch["workflow_status"] != "associated":
                    raise ValueError(batch["workflow_reason"] or "workflow unknown")
                bound = [batch["identity"]["buy"], *batch["identity"]["sales"]]
                if any(x["cycle_order_authentication"] != "recorded_before" for x in bound):
                    raise ValueError("cycle order unknown")
                case.update(_project(session.ledger, state, batch, records))
                amount = Decimal(batch["ledger_profit_exact"])
                if not amount.is_finite():
                    raise ValueError("invalid profit")
                case.update(
                    label="positive" if amount > 0 else "negative" if amount < 0 else "zero",
                    final_profit_exact=str(amount),
                    reasons=[],
                )
            except (
                KeyError,
                TypeError,
                ValueError,
                ArithmeticError,
                StopIteration,
            ) as exc:
                case.update(status="unresolved", reasons=[f"projection_unknown: {exc}"])
        cases.append(case)
    return {"generated_at": audit["observed_at"], "cases": cases}


def build_provisional_trade_cases(session):
    """读取一致模拟账户视图，返回尚未归档的逐批案例。"""
    with session.lock, session.ledger.lock, _reserve_account(session) as path:
        return _build_reserved(session, path)


def _validated_archive(ledger, now):
    events, receipts = ledger._read(_EVENTS), ledger._read(_RECEIPTS)
    latest, by_id = {}, {}
    for event in events:
        try:
            if set(event) != {
                "event_id",
                "previous_event_id",
                "content_sha256",
                "generated_at",
                "recorded_at",
                "case",
            }:
                raise ValueError("invalid event fields")
            case = event["case"]
            key = (case["account_id"], case["buy_order_id"])
            generated, recorded = _instant(event["generated_at"]), _instant(event["recorded_at"])
            uuid.UUID(event["event_id"])
            if (
                key[0] != "sentiment"
                or not isinstance(key[1], str)
                or not key[1].strip()
                or key[1] != key[1].strip()
                or event["event_id"] in by_id
                or event["previous_event_id"]
                != (latest[key]["event_id"] if key in latest else None)
                or event["content_sha256"] != _content_hash(case)
                or not generated <= recorded <= now
                or (key in latest and recorded < _instant(latest[key]["recorded_at"]))
                or case["label_quality"] != _QUALITY
                or case["label_available_at"] is not None
                or "verified_snapshot" in case
            ):
                raise ValueError("invalid event identity or time")
            if case["status"] == "completed":
                value = Decimal(case["final_profit_exact"])
                expected = "positive" if value > 0 else "negative" if value < 0 else "zero"
                if (
                    not value.is_finite()
                    or case["label"] != expected
                    or case["workflow_status"] != "associated"
                    or not isinstance(case["workflow_identity"], dict)
                    or case["reasons"]
                ):
                    raise ValueError("invalid completed case")
            elif (
                case["status"] not in {"holding", "pending_payment", "unresolved"}
                or case["label"] != "unknown"
                or case["final_profit_exact"] is not None
            ):
                raise ValueError("invalid incomplete case")
        except (KeyError, TypeError, AttributeError, ArithmeticError, ValueError) as exc:
            raise ValueError("invalid provisional case version chain") from exc
        by_id[event["event_id"]] = event
        latest[key] = event
    observations = {}
    for receipt in receipts:
        try:
            if set(receipt) != {"event_id", "content_sha256", "observed_at"}:
                raise ValueError("invalid receipt fields")
            event = by_id[receipt["event_id"]]
            observed = _instant(receipt["observed_at"])
            if (
                receipt["event_id"] in observations
                or receipt["content_sha256"] != event["content_sha256"]
                or not _instant(event["recorded_at"]) <= observed <= now
            ):
                raise ValueError("invalid receipt identity or time")
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid provisional case receipt") from exc
        observations[receipt["event_id"]] = receipt
    return latest, observations


def _sync_receipts(ledger, check_root):
    """同步回执文件与目录；失败后重试必须先完成同步。"""
    check_root()
    with (ledger.root / f"{_RECEIPTS}.jsonl").open("rb") as handle:
        os.fsync(handle.fileno())
    directories._sync_ledger_directory(ledger)
    check_root()


@contextmanager
def verified_provisional_case_snapshot(session):
    """持账户保留锁核验当前案例版本，供调用方在锁内完成后续记录。"""
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check_root,
        _reserve_account(session) as path,
    ):
        built = _build_reserved(session, path)
        latest, observations = _validated_archive(session.ledger, _instant(session.clock()))
        if observations:
            _sync_receipts(session.ledger, check_root)
        current = {(case["account_id"], case["buy_order_id"]): case for case in built["cases"]}
        if len(current) != len(built["cases"]) or set(current) != set(latest):
            raise ValueError("provisional case identities changed since archive")
        refs = []
        for key, case in sorted(current.items()):
            event = latest[key]
            receipt = observations.get(event["event_id"])
            if event["content_sha256"] != _content_hash(case) or receipt is None:
                raise ValueError("provisional case version or receipt changed")
            refs.append(
                dict(
                    account_id=key[0],
                    buy_order_id=key[1],
                    event_id=event["event_id"],
                    content_sha256=event["content_sha256"],
                    receipt_observed_at=receipt["observed_at"],
                )
            )
        check_root()
        yield refs
        check_root()


def archive_provisional_trade_cases(session, *, n_splits=2, min_train_samples=4):
    """追加案例与同步回执，返回带保守标签时间的样本及数据充足性。"""
    prepare_trade_learning(
        {"generated_at": _instant(session.clock()).isoformat(), "cases": []},
        n_splits=n_splits,
        min_train_samples=min_train_samples,
    )
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check_root,
        _reserve_account(session) as path,
    ):
        built = _build_reserved(session, path)
        latest, observations = _validated_archive(session.ledger, _instant(session.clock()))
        if observations:
            _sync_receipts(session.ledger, check_root)
        present = {(case["account_id"], case["buy_order_id"]) for case in built["cases"]}
        if len(present) != len(built["cases"]) or not set(latest).issubset(present):
            raise ValueError("previously archived buy is missing from account")
        result = []
        for case in built["cases"]:
            key = (case["account_id"], case["buy_order_id"])
            digest = _content_hash(case)
            prior = latest.get(key)
            event = prior if prior and prior["content_sha256"] == digest else None
            if event is None:
                recorded = _instant(session.clock())
                if recorded < _instant(built["generated_at"]) or (
                    prior and recorded < _instant(prior["recorded_at"])
                ):
                    raise ValueError("case archive clock moved backwards")
                event = dict(
                    event_id=uuid.uuid4().hex,
                    previous_event_id=prior["event_id"] if prior else None,
                    content_sha256=digest,
                    generated_at=built["generated_at"],
                    recorded_at=recorded.isoformat(),
                    case=case,
                )
                session.ledger._append(_EVENTS, event)
                latest[key] = event
            receipt = observations.get(event["event_id"])
            if receipt is None:
                check_root()
                with (session.ledger.root / f"{_EVENTS}.jsonl").open("rb") as handle:
                    os.fsync(handle.fileno())
                directories._sync_ledger_directory(session.ledger)
                observed = _instant(session.clock())
                if observed < _instant(event["recorded_at"]):
                    raise ValueError("case receipt clock moved backwards")
                receipt = dict(
                    event_id=event["event_id"],
                    content_sha256=digest,
                    observed_at=observed.isoformat(),
                )
                session.ledger._append(_RECEIPTS, receipt)
                _sync_receipts(session.ledger, check_root)
                observations[event["event_id"]] = receipt
            result.append(
                {
                    **case,
                    "label_available_at": receipt["observed_at"]
                    if case["status"] == "completed"
                    else None,
                    "archive_event_id": event["event_id"],
                    "archive_content_sha256": event["content_sha256"],
                    "archive_receipt_observed_at": receipt["observed_at"],
                }
            )
        generated = _instant(session.clock())
        if generated < _instant(built["generated_at"]) or any(
            _instant(receipt["observed_at"]) > generated for receipt in observations.values()
        ):
            raise ValueError("case archive clock moved backwards")
        case_output = {"generated_at": generated.isoformat(), "cases": result}
        prepared = prepare_trade_learning(
            case_output, n_splits=n_splits, min_train_samples=min_train_samples
        )
        prepared["label_quality"] = _QUALITY
        for sample in prepared["samples"]:
            sample["label_quality"] = _QUALITY
        return {"case_output": case_output, "preparation": prepared}
