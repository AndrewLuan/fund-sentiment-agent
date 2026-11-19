"""逐基金事前冻结完整模拟建议，关联已完成的舆情预测及周期证明。

冻结使用 Ledger 锁与 PaperStore 写事务，先检查账户行动与预测写后证明，再同步
冻结事件及完成观察。完成观察是事件持久化的上界；相同时刻与未完成事件为未知。
来源真实性、模型实际推理、跨存储事务及同时回滚保持未知。此模块不创建建议或订单。
账户当前本金来自可变账户记录，历史本金认证与正式截止前执行资格均保持未知。
read_advice_freeze 在核验周期 v2 的账户快照、预测和完整建议后，返回受控本机时钟
下的暂定模拟资格；freeze_advice 创建冻结并返回同一资格。下游在提交订单时仍需
在事务中重新检查账户及截止时间；完整账本回滚、来源和独立时间认证保持未知。
"""

import os
import re
import stat
from contextlib import closing
from datetime import date
from decimal import Decimal, InvalidOperation

from . import paired_portfolio_protocol as directories
from . import sentiment_forecast_intent as forecasts
from . import sentiment_input_registry as inputs
from .paired_action_rules import nav_intent
from .paper import AdviceIntent, _instant, policy_sha256
from .partial_nav_capture import _MonotoneLedger

_EVENTS = "sentiment_advice_freezes"
_COMPLETIONS = "sentiment_advice_freeze_completions"
_RECEIPTS = "sentiment_advice_freeze_receipts"
_EXPIRIES = "sentiment_advice_expiry_observations"
_EXPIRY_ANCHORS = "sentiment_advice_expiry_anchors"
_HASH = re.compile(r"[a-f0-9]{64}\Z")


class _PolicyUnavailable(ValueError):
    """账户策略或冻结身份无法核验。"""


def _account_identity(paper, db, cycle):
    from .live import ACCOUNT_NAMES

    state = paper._load(db, "sentiment")
    context = cycle["context"]
    expected = {
        "funds": sorted(context["funds"]),
        **context["thresholds"],
        "allocation": "initial_cash_equal_sleeves",
        "rules": context["funds"],
    }
    try:
        initial = state["initial_cash"]
        amount = Decimal(initial)
        if (
            state["account_id"] != "sentiment"
            or state["name"] != ACCOUNT_NAMES["sentiment"]
            or state["policy"] != expected
            or not amount.is_finite()
            or amount <= 0
        ):
            raise _PolicyUnavailable("sentiment account policy unavailable or differs from cycle")
        return {
            "account_id": state["account_id"],
            "name": state["name"],
            "initial_cash_exact": initial,
            "policy": expected,
            "policy_sha256": policy_sha256(expected),
        }
    except (KeyError, TypeError, InvalidOperation) as exc:
        raise _PolicyUnavailable(
            "sentiment account policy unavailable or differs from cycle"
        ) from exc


def _sync(ledger, check):
    for name in (_EVENTS, _COMPLETIONS, _RECEIPTS, _EXPIRIES, _EXPIRY_ANCHORS):
        path = ledger.root / f"{name}.jsonl"
        try:
            original = os.lstat(path)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(original.st_mode):
            raise ValueError("regular advice freeze file required")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            before = os.fstat(fd)
            os.fsync(fd)
            if before.st_size:
                os.lseek(fd, -1, os.SEEK_END)
                if os.read(fd, 1) != b"\n":
                    raise ValueError("incomplete advice freeze line")
            after, current = os.fstat(fd), os.lstat(path)
            if not (
                inputs.cycles._file_identity(original)
                == inputs.cycles._file_identity(before)
                == inputs.cycles._file_identity(after)
                == inputs.cycles._file_identity(current)
            ):
                raise ValueError("advice freeze file changed")
        finally:
            os.close(fd)
    directories._sync_ledger_directory(ledger)
    check()


def _records(ledger, now):
    events = inputs._records(ledger, _EVENTS, "freeze_id")
    completions = inputs._records(ledger, _COMPLETIONS, "freeze_id")
    receipts = inputs._records(ledger, _RECEIPTS, "freeze_id")
    identities = set()
    for identity, event in events.items():
        if set(event) != {
            "freeze_id",
            "forecast_intent_id",
            "prediction_id",
            "prediction_proof_sha256",
            "cycle_id",
            "bundle_id",
            "account_id",
            "advice",
            "advice_sha256",
            "guard",
            "account_identity",
            "recorded_at",
            "event_sha256",
        }:
            raise ValueError("invalid advice freeze event")
        advice = AdviceIntent.model_validate(event["advice"])
        logical = (event["account_id"], advice.fund_code, advice.execution_date)
        basis = {
            key: event[key]
            for key in (
                "forecast_intent_id",
                "prediction_id",
                "cycle_id",
                "bundle_id",
                "account_id",
                "advice_sha256",
            )
        }
        if (
            event["account_id"] != "sentiment"
            or advice.model_dump(mode="json") != event["advice"]
            or event["prediction_id"] != advice.prediction_id
            or event["advice_sha256"] != directories._digest(event["advice"])
            or identity != directories._digest(basis)
            or logical in identities
            or event["event_sha256"]
            != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
            or _instant(event["recorded_at"]) > min(now, _instant(advice.deadline))
        ):
            raise ValueError("invalid or duplicate advice freeze")
        identities.add(logical)
        completion = completions.get(identity)
        if completion is not None and (
            set(completion) != {"freeze_id", "event_sha256", "observed_at", "completion_sha256"}
            or completion["event_sha256"] != event["event_sha256"]
            or completion["completion_sha256"]
            != directories._digest(
                {k: v for k, v in completion.items() if k != "completion_sha256"}
            )
            or not _instant(event["recorded_at"])
            <= _instant(completion["observed_at"])
            <= min(now, _instant(advice.deadline))
        ):
            raise ValueError("invalid advice freeze completion")
        receipt = receipts.get(identity)
        if receipt is not None and (
            completion is None
            or set(receipt) != {"freeze_id", "completion_sha256", "observed_at", "receipt_sha256"}
            or receipt["completion_sha256"] != completion["completion_sha256"]
            or receipt["receipt_sha256"]
            != directories._digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
            or not _instant(completion["observed_at"])
            <= _instant(receipt["observed_at"])
            <= min(now, _instant(advice.deadline))
        ):
            raise ValueError("invalid advice freeze receipt")
    if set(completions) - set(events):
        raise ValueError("orphan advice freeze completion")
    if set(receipts) - set(completions):
        raise ValueError("orphan advice freeze receipt")
    return events, completions, receipts


def _expiry_records(ledger):
    """核验持久过期观察；时钟回拨不会撤销已经同步的观察。"""
    records = inputs._records(ledger, _EXPIRIES, "expiry_id")
    anchors = inputs._records(ledger, _EXPIRY_ANCHORS, "expiry_id")
    if records != anchors:
        raise ValueError("advice expiry observation and anchor mismatch")
    keys = set()
    for identity, event in records.items():
        if set(event) != {
            "expiry_id",
            "account_id",
            "fund_code",
            "execution_date",
            "deadline",
            "observed_at",
            "event_sha256",
        }:
            raise ValueError("invalid advice expiry observation")
        fund, target = event["fund_code"], event["execution_date"]
        try:
            valid_day = isinstance(target, str) and date.fromisoformat(target).isoformat() == target
            valid_time = _instant(event["observed_at"]) > _instant(event["deadline"])
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid advice expiry observation") from exc
        key = (event["account_id"], fund, target)
        basis = {
            key: event[key] for key in ("account_id", "fund_code", "execution_date", "deadline")
        }
        if (
            event["account_id"] != "sentiment"
            or not isinstance(fund, str)
            or re.fullmatch(r"[0-9]{6}", fund) is None
            or not valid_day
            or not valid_time
            or identity != directories._digest(basis)
            or event["event_sha256"]
            != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
            or key in keys
        ):
            raise ValueError("invalid advice expiry observation")
        keys.add(key)
    return records


def _expired(ledger, advice, check):
    """在返回过期前同步观察；同一目标日的过期结果不会因时钟回拨而改变。"""
    records = _expiry_records(ledger)
    key = ("sentiment", advice.fund_code, advice.execution_date.isoformat())
    matches = [
        x for x in records.values() if (x["account_id"], x["fund_code"], x["execution_date"]) == key
    ]
    if matches:
        if _instant(matches[0]["deadline"]) != _instant(advice.deadline):
            raise ValueError("advice expiry deadline conflict")
        return matches[0]
    now = _instant(ledger.clock())
    if now <= _instant(advice.deadline):
        return None
    basis = dict(
        account_id=key[0],
        fund_code=key[1],
        execution_date=key[2],
        deadline=_instant(advice.deadline).isoformat(),
    )
    event = dict(expiry_id=directories._digest(basis), **basis, observed_at=now.isoformat())
    event["event_sha256"] = directories._digest(event)
    ledger._append(_EXPIRY_ANCHORS, event)
    _sync(ledger, check)
    if inputs._records(ledger, _EXPIRY_ANCHORS, "expiry_id").get(event["expiry_id"]) != event:
        raise ValueError("advice expiry anchor changed")
    ledger._append(_EXPIRIES, event)
    _sync(ledger, check)
    stored = _expiry_records(ledger).get(event["expiry_id"])
    if stored != event:
        raise ValueError("advice expiry observation changed")
    check()
    return event


def _verified(ledger, paper, event, completion, *, db=None):
    linked = forecasts.verify_forecast_prediction(
        ledger, paper, intent_id=event["forecast_intent_id"], prediction_id=event["prediction_id"]
    )
    intent, prediction = linked["intent"], linked["prediction"]
    cycle = inputs.cycles.read_cycle(ledger, event["cycle_id"])
    context = cycle["context"]
    advice = AdviceIntent.model_validate(event["advice"])
    proof = linked["persistence_observation"]
    if db is None:
        with closing(paper._connect()) as connection:
            connection.execute("BEGIN")
            account_identity = _account_identity(paper, connection, cycle)
    else:
        account_identity = _account_identity(paper, db, cycle)
    if account_identity != event["account_identity"]:
        raise _PolicyUnavailable("sentiment account frozen identity changed")
    if (
        proof is None
        or linked["timing_score_eligibility"] != "eligible_if_other_checks_pass"
        or proof["proof_sha256"] != event["prediction_proof_sha256"]
        or intent["event"]["cycle_id"] != event["cycle_id"]
        or intent["event"]["bundle_id"] != event["bundle_id"]
        or inputs._guard(paper, cycle) != event["guard"]
        or prediction.fund_code != advice.fund_code
        or prediction.target_nav_date != advice.execution_date
        or _instant(prediction.deadline) != _instant(advice.deadline)
        or prediction.p_up != advice.probability
        or advice.action != nav_intent(prediction.p_up, **context["thresholds"])
        or advice.request_id != f"sentiment:{advice.fund_code}:{advice.execution_date}"
        or _instant(proof["observed_at"]) >= _instant(event["recorded_at"])
    ):
        raise ValueError("advice and prediction proof mismatch")
    return dict(
        event=event,
        completion=completion,
        advice=advice,
        forecast=linked,
        cycle_schema_version=context.get("schema_version", 1),
        cycle_order_authentication=linked["cycle_order_authentication"],
        source_authentication="unknown",
        inference_authentication="caller_declared",
        persistence_order=(
            "recorded_before_completion"
            if completion is not None
            and _instant(event["recorded_at"]) < _instant(completion["observed_at"])
            else "unknown"
        ),
        whole_ledger_rollback="unknown",
        account_identity=account_identity,
        initial_cash_authentication="unknown",
        historical_freeze_status="complete" if completion is not None else "unconfirmed",
        execution_eligibility="unknown",
        provisional_execution_eligibility="unknown",
    )


def _before(paper, db, cycle, advice):
    class NoPredictionLedger:
        def _read(self, name):
            return []

    inputs._before(
        NoPredictionLedger(),
        paper,
        db,
        advice.fund_code,
        advice.execution_date.isoformat(),
        cycle["context"]["method_id"],
    )


def read_advice_freeze(ledger, paper, freeze_id):
    if not isinstance(freeze_id, str) or _HASH.fullmatch(freeze_id) is None:
        raise ValueError("invalid advice freeze identity")
    ledger = _MonotoneLedger(ledger)
    with ledger.lock, directories._pinned_root(ledger) as check:
        _sync(ledger, check)
        events, completions, receipts = _records(ledger, _instant(ledger.clock()))
        _expiry_records(ledger)
        if freeze_id not in events:
            return dict(
                status="unknown",
                reason="advice_freeze_completion_unverified",
                provisional_execution_eligibility="unknown",
            )
        advice = AdviceIntent.model_validate(events[freeze_id]["advice"])
        expiry = _expired(ledger, advice, check)
        if freeze_id not in completions or freeze_id not in receipts:
            return dict(
                status="unknown",
                reason="advice_execution_deadline_expired"
                if expiry
                else "advice_freeze_completion_unverified",
                execution_eligibility="expired" if expiry else "unknown",
                provisional_execution_eligibility="expired" if expiry else "unknown",
            )
        try:
            result = _verified(ledger, paper, events[freeze_id], completions[freeze_id])
        except _PolicyUnavailable as exc:
            return dict(
                status="unknown", reason=str(exc), provisional_execution_eligibility="unknown"
            )
        result["completion_receipt"] = receipts[freeze_id]
        # 核验过程可能跨过截止时间，在返回模拟资格前再次检查并写入过期水位。
        expiry = expiry or _expired(ledger, advice, check)
        if expiry:
            result.update(
                status="unknown",
                reason="advice_execution_deadline_expired",
                execution_eligibility="expired",
                provisional_execution_eligibility="expired",
                expiry_observation=expiry,
            )
        elif (
            result["cycle_schema_version"] == 2
            and result["forecast"]["execution_eligibility"] == "provisional_under_controlled_clock"
        ):
            result["provisional_execution_eligibility"] = "provisional_under_controlled_clock"
        check()
        return result


def freeze_advice(ledger, paper, *, forecast_intent_id, prediction_id, advice):
    """保存事前建议及完成上界；未知时序返回 unknown，不补造事件。"""
    advice = AdviceIntent.model_validate(advice)
    ledger = _MonotoneLedger(ledger)
    with ledger.lock, directories._pinned_root(ledger) as check:
        _sync(ledger, check)
        now = _instant(ledger.clock())
        events, completions, receipts = _records(ledger, now)
        linked = forecasts.verify_forecast_prediction(
            ledger, paper, intent_id=forecast_intent_id, prediction_id=prediction_id
        )
        prediction = linked["prediction"]
        if (
            advice.prediction_id != prediction_id
            or advice.fund_code != prediction.fund_code
            or advice.execution_date != prediction.target_nav_date
            or _instant(advice.deadline) != _instant(prediction.deadline)
        ):
            raise ValueError("advice and prediction identity mismatch")
        intent = linked["intent"]["event"]
        cycle = inputs.cycles.read_cycle(ledger, intent["cycle_id"])
        canonical = advice.model_dump(mode="json")
        basis = dict(
            forecast_intent_id=forecast_intent_id,
            prediction_id=prediction_id,
            cycle_id=intent["cycle_id"],
            bundle_id=intent["bundle_id"],
            account_id="sentiment",
            advice_sha256=directories._digest(canonical),
        )
        identity = directories._digest(basis)
        expiry = _expired(ledger, advice, check)
        if expiry:
            if identity in receipts:
                return read_advice_freeze(ledger, paper, identity)
            return dict(
                status="unknown",
                reason="advice_execution_deadline_expired",
                execution_eligibility="expired",
                provisional_execution_eligibility="expired",
                expiry_observation=expiry,
            )
        if identity in receipts:
            result = read_advice_freeze(ledger, paper, identity)
            if result.get("status") == "unknown":
                return result
            return dict(result, status="complete", created=False)
        key = ("sentiment", advice.fund_code, advice.execution_date)
        for event in events.values():
            existing = AdviceIntent.model_validate(event["advice"])
            if (event["account_id"], existing.fund_code, existing.execution_date) == key and event[
                "freeze_id"
            ] != identity:
                raise ValueError("advice freeze identity conflict")
        proof = linked["persistence_observation"]
        if (
            now > _instant(advice.deadline)
            or proof is None
            or linked["timing_score_eligibility"] != "eligible_if_other_checks_pass"
            or _instant(proof["observed_at"]) >= now
        ):
            return dict(
                status="unknown",
                reason="forecast_order_or_deadline_unverified",
                provisional_execution_eligibility="unknown",
            )
        guard = inputs._guard(paper, cycle)
        with closing(paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            if inputs._guard(paper, cycle) != guard:
                raise ValueError("cycle guard changed")
            try:
                account_identity = _account_identity(paper, db, cycle)
            except _PolicyUnavailable as exc:
                return dict(
                    status="unknown", reason=str(exc), provisional_execution_eligibility="unknown"
                )
            try:
                _before(paper, db, cycle, advice)
            except ValueError as exc:
                if str(exc) in {
                    "sentiment advice already exists",
                    "sentiment order already exists",
                }:
                    return dict(
                        status="unknown",
                        reason=str(exc),
                        provisional_execution_eligibility="unknown",
                    )
                raise
            prior = events.get(identity)
            event = prior or dict(
                freeze_id=identity,
                **basis,
                prediction_proof_sha256=proof["proof_sha256"],
                advice=canonical,
                guard=guard,
                account_identity=account_identity,
                recorded_at=_instant(ledger.clock()).isoformat(),
            )
            if prior is None:
                event["event_sha256"] = directories._digest(event)
            try:
                _verified(ledger, paper, event, None, db=db)
            except _PolicyUnavailable as exc:
                return dict(
                    status="unknown", reason=str(exc), provisional_execution_eligibility="unknown"
                )
            if prior is None:
                ledger._append(_EVENTS, event)
            _sync(ledger, check)
            _before(paper, db, cycle, advice)
            observed = _instant(ledger.clock())
            if observed > _instant(advice.deadline):
                expiry = _expired(ledger, advice, check)
                return dict(
                    status="unknown",
                    reason="advice_freeze_completion_late",
                    execution_eligibility="expired",
                    provisional_execution_eligibility="expired",
                    expiry_observation=expiry,
                )
            completion = completions.get(identity)
            if completion is None:
                completion = dict(
                    freeze_id=identity,
                    event_sha256=event["event_sha256"],
                    observed_at=observed.isoformat(),
                )
                completion["completion_sha256"] = directories._digest(completion)
                ledger._append(_COMPLETIONS, completion)
            _sync(ledger, check)
            _before(paper, db, cycle, advice)
            after_completion = _instant(ledger.clock())
            if after_completion > _instant(advice.deadline):
                expiry = _expired(ledger, advice, check)
                return dict(
                    status="unknown",
                    reason="advice_freeze_completion_unverified",
                    execution_eligibility="expired",
                    provisional_execution_eligibility="expired",
                    expiry_observation=expiry,
                )
            receipt = dict(
                freeze_id=identity,
                completion_sha256=completion["completion_sha256"],
                observed_at=after_completion.isoformat(),
            )
            receipt["receipt_sha256"] = directories._digest(receipt)
            ledger._append(_RECEIPTS, receipt)
            _sync(ledger, check)
            _before(paper, db, cycle, advice)
            result = read_advice_freeze(ledger, paper, identity)
            if result.get("status") == "unknown":
                return result
            db.commit()
            return dict(result, status="complete", created=prior is None)
