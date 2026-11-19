"""事前固定舆情预测请求，并核验它与实际预测记录的关系。

freeze_forecast_intent 固定完整 ForecastInput、输入包、周期和账户身份，使用 Ledger
锁、PaperStore 写事务、内容哈希及追加日志，分别记录事件和持久化完成观察。未完成的
事件只可在同一请求、截止时间内且目标方法尚无预测、对应账户尚无先行动作时恢复；
SQLite 事务内复用输入包的请求和订单一致性检查；已完成事件可幂等读取。
read_forecast_intent 重验日志和输入包；verify_forecast_prediction 比较完整预测请求、
证据和实际登记时点，add_sentiment_forecast 持两侧锁核查动作后复用 Ledger 登记预测；
已存在预测的重试复核原身份、内容和时序。
新预测通过受监控的 Ledger 代理执行；追加前复核意图完成下界、当前时钟和截止时间。
追加并同步预测文件和目录后保存完成观察；跨截止或缺观察的预测不满足准时评分条件。
时序评分资格要求输入包先于意图、意图先于预测，两段均须独立得到确认。
Ledger.score 目前仍读取 Forecast.late；集成时须显式按本模块的写后观察过滤评分。
时间相等时严格先后未知；来源与实际推理分别保持 unknown 和 caller_declared。
JSONL 与 SQLite 不构成单事务；目录祖先和绕过共享锁的写入由调用方控制。此模块尚未
接入 live，冻结及关联证明只表达本地记录与时间的关系，不认证来源或模型实际推理。
"""

import os
import re
import stat
from contextlib import closing
from pathlib import Path

from . import paired_portfolio_protocol as directories
from . import sentiment_input_registry as inputs
from .ledger import Ledger
from .models import Forecast, ForecastInput
from .paper import _instant
from .partial_nav_capture import _MonotoneLedger

_EVENTS = "sentiment_forecast_intents"
_COMPLETIONS = "sentiment_forecast_intent_completions"
_PERSISTENCES = "sentiment_forecast_persistence_observations"
_HASH = re.compile(r"[a-f0-9]{64}\Z")


class _ForecastLedger(_MonotoneLedger):
    """在预测实际追加前检查受监控时钟与事前意图证明。"""

    def __init__(self, ledger, *, intent_id, completion, deadline):
        super().__init__(ledger)
        self.intent_id = intent_id
        self.completion_record = completion
        self.completion = _instant(completion["observed_at"])
        self.deadline = _instant(deadline)

    def _append(self, name, item):
        if name == "predictions":
            now = _instant(self.clock())
            issued = _instant(item["issued_at"])
            if not self.completion <= issued <= now <= self.deadline:
                raise ValueError("forecast append outside verified intent time window")
            saved = self.ledger._append(name, item)
            with directories._pinned_root(self) as check:
                _sync(self, check)
                observed = _instant(self.clock())
                proof = dict(
                    prediction_id=item["prediction_id"],
                    intent_id=self.intent_id,
                    intent_completion_sha256=self.completion_record["completion_sha256"],
                    prediction_sha256=directories._digest(item),
                    observed_at=observed.isoformat(),
                )
                proof["proof_sha256"] = directories._digest(proof)
                self.ledger._append(_PERSISTENCES, proof)
                _sync(self, check)
                self.clock()
            return saved
        return self.ledger._append(name, item)


def _sync(ledger, check):
    """同步日志和预测记录，拒绝半截行、链接及同步期间的替换。"""
    for name in (_EVENTS, _COMPLETIONS, _PERSISTENCES, "predictions"):
        path = ledger.root / f"{name}.jsonl"
        try:
            original = os.lstat(path)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(original.st_mode):
            raise ValueError("regular intent registry file required")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            before = os.fstat(fd)
            os.fsync(fd)
            if before.st_size:
                os.lseek(fd, -1, os.SEEK_END)
                if os.read(fd, 1) != b"\n":
                    raise ValueError("incomplete intent registry line")
            after, current = os.fstat(fd), os.lstat(path)

            def identity(x):
                return x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns

            if not identity(original) == identity(before) == identity(after) == identity(current):
                raise ValueError("intent registry file changed")
        finally:
            os.close(fd)
    directories._sync_ledger_directory(ledger)
    check()


def _rows(ledger, now):
    events = inputs._records(ledger, _EVENTS, "intent_id")
    completions = inputs._records(ledger, _COMPLETIONS, "intent_id")
    keys = set()
    for identity, event in events.items():
        if set(event) != {
            "intent_id",
            "bundle_id",
            "cycle_id",
            "request",
            "request_sha256",
            "input_completion_sha256",
            "guard",
            "recorded_at",
            "event_sha256",
        }:
            raise ValueError("invalid forecast intent event")
        request = ForecastInput.model_validate(event["request"])
        canonical = request.model_dump(mode="json")
        basis = {k: event[k] for k in ("bundle_id", "cycle_id", "request_sha256")}
        key = (request.fund_code, request.target_nav_date, request.method_id, request.mode)
        if (
            canonical != event["request"]
            or event["request_sha256"] != directories._digest(canonical)
            or identity != directories._digest(basis)
            or key in keys
            or event["event_sha256"]
            != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
            or _instant(event["recorded_at"]) > min(now, request.deadline)
        ):
            raise ValueError("invalid or duplicate forecast intent")
        keys.add(key)
        completion = completions.get(identity)
        if completion is not None and (
            set(completion) != {"intent_id", "event_sha256", "observed_at", "completion_sha256"}
            or completion["event_sha256"] != event["event_sha256"]
            or completion["completion_sha256"]
            != directories._digest(
                {k: v for k, v in completion.items() if k != "completion_sha256"}
            )
            or not _instant(event["recorded_at"])
            <= _instant(completion["observed_at"])
            <= min(now, request.deadline)
        ):
            raise ValueError("invalid forecast intent completion")
    if set(completions) - set(events):
        raise ValueError("orphan forecast intent completion")
    return events, completions


def _request(value):
    return ForecastInput.model_validate(
        value.model_dump() if isinstance(value, ForecastInput) else value
    )


def _matches_bundle(request, frozen):
    context = frozen["bundle"]["context"]
    if (
        request.mode != "forward"
        or request.fund_code != context["fund_code"]
        or request.target_nav_date.isoformat() != context["target_nav_date"]
        or request.method_id != context["method_id"]
        or _instant(request.information_cutoff) != _instant(context["information_cutoff"])
        or request.evidence_ids != context["evidence_ids"]
        or request.sentiment_snapshot_ids != context["sentiment_snapshot_ids"]
    ):
        raise ValueError("forecast request and input bundle mismatch")
    return context


def _validated(ledger, paper, event, completion):
    frozen = inputs.read_sentiment_inputs(ledger, paper, event["bundle_id"])
    request = _request(event["request"])
    context = _matches_bundle(request, frozen)
    cycle = inputs.cycles.read_cycle(ledger, event["cycle_id"])
    cycle_context = cycle["context"]
    if (
        context["cycle_id"] != event["cycle_id"]
        or frozen["completion"]["completion_sha256"] != event["input_completion_sha256"]
        or inputs._guard(paper, cycle) != event["guard"]
        or request.base_nav_date.isoformat() != cycle_context["base_nav_date"]
        or request.data_snapshot_sha256 != cycle_context["snapshot_sha256"]
        or _instant(request.deadline) != _instant(cycle_context["deadline"])
        or _instant(frozen["completion"]["observed_at"]) > _instant(event["recorded_at"])
    ):
        raise ValueError("forecast intent dependency mismatch")
    return dict(
        event=event,
        completion=completion,
        request=request,
        input_bundle=frozen,
        input_order_authentication=(
            "recorded_before"
            if _instant(frozen["completion"]["observed_at"]) < _instant(event["recorded_at"])
            else "unknown"
        ),
        source_authentication="unknown",
        inference_authentication="caller_declared",
    )


def _prediction_rows(ledger):
    rows = inputs._records(ledger, "predictions", "prediction_id")
    predictions = {key: Forecast.model_validate(row) for key, row in rows.items()}
    keys = [
        (item.fund_code, item.target_nav_date, item.method_id, item.mode)
        for item in predictions.values()
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate forecast logical identity")
    return predictions


def _persistence_observations(ledger, now):
    """复验写后观察与原预测和事前完成证明的完整绑定。"""
    events, completions = _rows(ledger, now)
    raw_predictions = inputs._records(ledger, "predictions", "prediction_id")
    predictions = _prediction_rows(ledger)
    proofs = inputs._records(ledger, _PERSISTENCES, "prediction_id")
    for prediction_id, proof in proofs.items():
        if set(proof) != {
            "prediction_id",
            "intent_id",
            "intent_completion_sha256",
            "prediction_sha256",
            "observed_at",
            "proof_sha256",
        }:
            raise ValueError("invalid forecast persistence observation")
        intent_id = proof["intent_id"]
        if (
            intent_id not in events
            or intent_id not in completions
            or prediction_id not in predictions
        ):
            raise ValueError("orphan forecast persistence observation")
        prediction = predictions[prediction_id]
        request = _request(prediction.model_dump(include=set(ForecastInput.model_fields)))
        if (
            proof["intent_completion_sha256"] != completions[intent_id]["completion_sha256"]
            or proof["prediction_sha256"] != directories._digest(raw_predictions[prediction_id])
            or proof["proof_sha256"]
            != directories._digest({k: v for k, v in proof.items() if k != "proof_sha256"})
            or request.model_dump(mode="json") != events[intent_id]["request"]
            or not _instant(completions[intent_id]["observed_at"])
            <= _instant(prediction.issued_at)
            <= _instant(proof["observed_at"])
            <= now
        ):
            raise ValueError("invalid forecast persistence observation")
    return proofs


def _before(ledger, paper, db, request, baseline_method):
    key = (request.fund_code, request.target_nav_date, request.method_id, request.mode)
    for forecast in _prediction_rows(ledger).values():
        if (forecast.fund_code, forecast.target_nav_date, forecast.method_id, forecast.mode) == key:
            raise ValueError("forecast already exists before intent")

    class MethodScopedLedger:
        """复用输入包的账户校验，同时保持预测预检限定于本意图方法。"""

        def _read(self, name):
            rows = ledger._read(name)
            if name == "predictions":
                return [
                    row
                    for row in rows
                    if Forecast.model_validate(row).method_id == request.method_id
                ]
            return rows

    inputs._before(
        MethodScopedLedger(),
        paper,
        db,
        request.fund_code,
        request.target_nav_date.isoformat(),
        baseline_method,
    )


def read_forecast_intent(ledger, paper, intent_id):
    """读取完成的请求冻结；重新核验周期、输入包及账户文件身份。"""
    if not isinstance(intent_id, str) or _HASH.fullmatch(intent_id) is None:
        raise ValueError("invalid forecast intent identity")
    ledger = _MonotoneLedger(ledger)
    with ledger.lock, directories._pinned_root(ledger) as check:
        _sync(ledger, check)
        events, completions = _rows(ledger, _instant(ledger.clock()))
        if intent_id not in events or intent_id not in completions:
            raise ValueError("forecast intent completion unavailable")
        result = _validated(ledger, paper, events[intent_id], completions[intent_id])
        check()
        ledger.clock()
        return result


def freeze_forecast_intent(ledger, paper, *, bundle_id, request):
    """预测前保存完整请求；中断恢复复用原事件且重新检查前置条件。"""
    request = _request(request)
    ledger = _MonotoneLedger(ledger)
    with ledger.lock, directories._pinned_root(ledger) as check:
        _sync(ledger, check)
        now = _instant(ledger.clock())
        events, completions = _rows(ledger, now)
        frozen = inputs.read_sentiment_inputs(ledger, paper, bundle_id)
        context = _matches_bundle(request, frozen)
        cycle = inputs.cycles.read_cycle(ledger, context["cycle_id"])
        guard = inputs._guard(paper, cycle)
        canonical = request.model_dump(mode="json")
        basis = dict(
            bundle_id=bundle_id,
            cycle_id=context["cycle_id"],
            request_sha256=directories._digest(canonical),
        )
        identity = directories._digest(basis)
        key = (request.fund_code, request.target_nav_date, request.method_id, request.mode)
        same = [
            x
            for x in events.values()
            if ((r := _request(x["request"])).fund_code, r.target_nav_date, r.method_id, r.mode)
            == key
        ]
        if same and same[0]["intent_id"] != identity:
            raise ValueError("forecast intent identity conflict")
        if identity in completions:
            return dict(read_forecast_intent(ledger, paper, identity), created=False)
        if now > request.deadline:
            raise ValueError("forecast intent deadline expired")
        with closing(paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            if inputs._guard(paper, cycle) != guard:
                raise ValueError("cycle guard changed")
            _before(ledger, paper, db, request, cycle["context"]["method_id"])
            if same:
                event = same[0]
            else:
                event = dict(
                    intent_id=identity,
                    **basis,
                    request=canonical,
                    input_completion_sha256=frozen["completion"]["completion_sha256"],
                    guard=guard,
                    recorded_at=_instant(ledger.clock()).isoformat(),
                )
                if _instant(event["recorded_at"]) > request.deadline:
                    raise ValueError("forecast intent deadline expired")
                event["event_sha256"] = directories._digest(event)
                # 检查周期、完整请求和输入包后才追加事件。
                _validated(ledger, paper, event, None)
                ledger._append(_EVENTS, event)
            _sync(ledger, check)
            _before(ledger, paper, db, request, cycle["context"]["method_id"])
            observed = _instant(ledger.clock())
            if observed > request.deadline:
                raise ValueError("forecast intent deadline expired")
            completion = dict(
                intent_id=identity,
                event_sha256=event["event_sha256"],
                observed_at=observed.isoformat(),
            )
            completion["completion_sha256"] = directories._digest(completion)
            ledger._append(_COMPLETIONS, completion)
            _sync(ledger, check)
            _before(ledger, paper, db, request, cycle["context"]["method_id"])
            result = read_forecast_intent(ledger, paper, identity)
            if _instant(ledger.clock()) > request.deadline:
                raise ValueError("forecast intent deadline expired")
            db.commit()
            return dict(result, created=not bool(same))


def verify_forecast_prediction(ledger, paper, *, intent_id, prediction_id):
    """关联已登记预测；时间相等返回 unknown，较早的预测拒绝。"""
    ledger = _MonotoneLedger(ledger)
    with ledger.lock, directories._pinned_root(ledger) as check:
        _sync(ledger, check)
        intent = read_forecast_intent(ledger, paper, intent_id)
        prediction = _prediction_rows(ledger).get(prediction_id)
        if prediction is None:
            raise ValueError("forecast unavailable")
        request = _request(prediction.model_dump(include=set(ForecastInput.model_fields)))
        observed = _instant(intent["completion"]["observed_at"])
        issued = _instant(prediction.issued_at)
        if (
            request != intent["request"]
            or issued < observed
            or issued > _instant(ledger.clock())
            or issued > _instant(request.deadline)
            or prediction.late
        ):
            raise ValueError("forecast and intent mismatch")
        proofs = _persistence_observations(ledger, _instant(ledger.clock()))
        proof = proofs.get(prediction_id)
        if proof is not None and proof["intent_id"] != intent_id:
            raise ValueError("forecast persistence intent mismatch")
        status = (
            "unverified"
            if proof is None
            else "within_deadline"
            if _instant(proof["observed_at"]) <= _instant(request.deadline)
            else "after_deadline"
        )
        order = (
            "recorded_before" if status == "within_deadline" and observed < issued else "unknown"
        )
        check()
        return dict(
            intent=intent,
            prediction=prediction,
            persistence_observation=proof,
            prediction_persistence_status=status,
            prediction_order_authentication=order,
            timing_score_eligibility=(
                "eligible_if_other_checks_pass"
                if order == "recorded_before"
                and intent["input_order_authentication"] == "recorded_before"
                else "late"
                if status == "after_deadline"
                else "unknown"
            ),
            source_authentication="unknown",
            inference_authentication="caller_declared",
        )


def add_sentiment_forecast(ledger, paper, *, intent_id):
    """按已完成意图调用现有 Ledger；允许故障后的同请求幂等重试。"""
    ledger = _MonotoneLedger(ledger)
    with ledger.lock:
        intent = read_forecast_intent(ledger, paper, intent_id)
        cycle = inputs.cycles.read_cycle(ledger, intent["event"]["cycle_id"])
        request = intent["request"]
        key = (request.fund_code, request.target_nav_date, request.method_id, request.mode)
        existing = [
            item
            for item in _prediction_rows(ledger).values()
            if (item.fund_code, item.target_nav_date, item.method_id, item.mode) == key
        ]
        if existing:
            return verify_forecast_prediction(
                ledger, paper, intent_id=intent_id, prediction_id=existing[0].prediction_id
            )
        with closing(paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            if inputs._guard(paper, cycle) != intent["event"]["guard"]:
                raise ValueError("cycle guard changed")
            _before(ledger, paper, db, request, cycle["context"]["method_id"])
            guarded = _ForecastLedger(
                ledger,
                intent_id=intent_id,
                completion=intent["completion"],
                deadline=request.deadline,
            )
            prediction = Ledger.add_forecast(
                guarded, request, snapshot=Path(cycle["context"]["snapshot_path"]), reject_late=True
            )
            result = verify_forecast_prediction(
                ledger, paper, intent_id=intent_id, prediction_id=prediction.prediction_id
            )
            if inputs._guard(paper, cycle) != intent["event"]["guard"]:
                raise ValueError("cycle guard changed")
            db.commit()
            return result
