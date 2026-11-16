"""从当前已认证案例归档生成不可变的离线开发评价。

research_live_trade_cases 仅接受 LiveSession、策略账户及切分参数；依次持有周期锁、
Ledger 锁调用 archive_live_trade_cases，再将本次事件案例送入 trade_training。
输入身份、协议和导入时源码指纹确定运行身份；Ledger JSONL 追加与 fsync 保存尝试，
成功或数据不足时同身份重试复用，失败和部分完成允许重试。模型拟合在锁外执行。模块不接受外部标签、不修改订单或策略、不执行网络调用；
输出只描述开发折，不代表独立未来评价或自动选择。
"""

import hashlib
import json
import uuid
from pathlib import Path

from . import (
    attitude,
    context_adjustment,
    daily_supervision,
    experiment,
    ledger,
    live,
    lot_feedback,
    models,
    paired_action_rules,
    paper,
    sentiment,
    trade_case_archive,
    trade_cases,
    trade_learning,
    trade_success,
    trade_training,
)
from .paper import _instant

_NAME = "trade_research"


def _canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _method_hash():
    digest = hashlib.sha256()
    for module in (
        trade_training,
        trade_learning,
        experiment,
        attitude,
        trade_case_archive,
        trade_cases,
        trade_success,
        daily_supervision,
        paper,
        ledger,
        live,
        lot_feedback,
        sentiment,
        context_adjustment,
        models,
        paired_action_rules,
    ):
        raw = Path(module.__file__).read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    raw = Path(__file__).read_bytes()
    digest.update(len(raw).to_bytes(8, "big"))
    digest.update(raw)
    return digest.hexdigest()


_LOADED_METHOD_SHA256 = _method_hash()


def _read_runs(ledger, run_id):
    """核验追加顺序，返回该运行的尝试列表。"""
    seen_ids, attempts, success = set(), {}, set()
    selected = []
    for item in ledger._read(_NAME):
        key = item["run_id"]
        number = item["attempt"]
        if (
            item["event_id"] in seen_ids
            or _digest(item["identity"]) != key
            or _digest(item["result"]) != item["result_sha256"]
            or number != attempts.get(key, 0) + 1
            or (key in success and item["status"] != "stale")
            or item["status"]
            not in ("completed", "partial", "failed", "insufficient_data", "stale")
        ):
            raise ValueError("invalid research archive")
        seen_ids.add(item["event_id"])
        attempts[key] = number
        if item["status"] in ("completed", "insufficient_data"):
            success.add(key)
        elif item["status"] == "stale":
            success.discard(key)
        if key == run_id:
            selected.append(item)
    return selected


def research_live_trade_cases(live_session, account_ids, *, n_splits=2, min_train_samples=4):
    """冻结案例后在锁外评价，再重新核验并追加尝试。"""
    if (
        not isinstance(account_ids, (list, tuple))
        or not account_ids
        or len(set(account_ids)) != len(account_ids)
    ):
        raise ValueError("explicit unique strategy accounts required")
    if any(x not in ("frequency", "sentiment") for x in account_ids):
        raise ValueError("only strategy accounts supported")
    if (
        type(n_splits) is not int
        or n_splits < 2
        or type(min_train_samples) is not int
        or min_train_samples < 2
    ):
        raise ValueError("invalid research protocol")
    with live_session.lock:
        with live_session.ledger.lock:
            method = _method_hash()
            if method != _LOADED_METHOD_SHA256:
                raise RuntimeError("research source changed; reload modules")
            archived = trade_case_archive.archive_live_trade_cases(live_session, account_ids)
            refs = sorted(
                (
                    dict(
                        event_id=e["event_id"],
                        content_sha256=e["content_sha256"],
                        account_id=e["account_id"],
                        buy_order_id=e["buy_order_id"],
                    )
                    for e in archived["events"]
                ),
                key=lambda x: (x["account_id"], x["buy_order_id"]),
            )
            protocol = dict(
                evaluation_mode="development_only",
                n_splits=n_splits,
                min_train_samples=min_train_samples,
                account_ids=sorted(account_ids),
            )
            identity = dict(case_events=refs, protocol=protocol, method_sha256=method)
            run_id = _digest(identity)
            prior = _read_runs(live_session.ledger, run_id)
            if prior and prior[-1]["status"] in ("completed", "insufficient_data"):
                return dict(prior[-1], created=False)
            started_after_attempt = len(prior)
            case_output = json.loads(
                _canonical(
                    dict(
                        generated_at=archived["generated_at"],
                        cases=[e["case"] for e in archived["events"]],
                    )
                )
            )
            input_manifest = dict(
                generated_at=case_output["generated_at"],
                event_ids=[event["event_id"] for event in archived["events"]],
                input_sha256=_digest(case_output),
            )
            started = _instant(live_session.clock())
            if started < _instant(archived["generated_at"]):
                raise ValueError("research clock precedes case generation")
    # 模型拟合在两个锁之外；冻结案例及身份不会随运行期间的账本变化而改变。
    try:
        result = trade_training.evaluate_trade_candidates(
            case_output, n_splits=n_splits, min_train_samples=min_train_samples
        )
        if result["evaluation_mode"] != "development_only":
            raise ValueError("unexpected evaluation mode")
        if (
            result.get("input_sha256", input_manifest["input_sha256"])
            != input_manifest["input_sha256"]
        ):
            raise ValueError("evaluation input hash mismatch")
        candidate_states = [c["status"] for c in result["candidates"].values()]
        if result["preparation_status"] == "insufficient_data":
            status = "insufficient_data"
        elif not candidate_states or all(x == "no_result" for x in candidate_states):
            status = "failed"
        elif any(x != "ok" for x in candidate_states) or result["baseline"]["status"] != "ok":
            status = "partial"
        else:
            status = "completed"
    except Exception as exc:
        status = "failed"
        result = dict(evaluation_mode="development_only", error=f"{type(exc).__name__}: {exc}")
    result = dict(result, case_input_manifest=input_manifest)
    with live_session.lock:
        with live_session.ledger.lock:
            invalidation = None
            try:
                if _method_hash() != method or method != _LOADED_METHOD_SHA256:
                    raise RuntimeError("research source changed; reload modules")
                current = trade_case_archive.archive_live_trade_cases(live_session, account_ids)
                current_refs = sorted(
                    (
                        dict(
                            event_id=e["event_id"],
                            content_sha256=e["content_sha256"],
                            account_id=e["account_id"],
                            buy_order_id=e["buy_order_id"],
                        )
                        for e in current["events"]
                    ),
                    key=lambda x: (x["account_id"], x["buy_order_id"]),
                )
                if current_refs != refs:
                    raise ValueError("current case versions changed during evaluation")
                events, _ = trade_case_archive._validated_events(live_session.ledger)
                index = {event["event_id"]: event for event in events}
                for ref in refs:
                    event = index.get(ref["event_id"])
                    if not event or any(
                        event[k] != ref[k]
                        for k in ("event_id", "content_sha256", "account_id", "buy_order_id")
                    ):
                        raise ValueError("frozen case archive changed")
            except Exception as exc:
                invalidation = f"{type(exc).__name__}: {exc}"
            prior = _read_runs(live_session.ledger, run_id)
            concurrent_stale = next(
                (item for item in prior[started_after_attempt:] if item["status"] == "stale"), None
            )
            if concurrent_stale is not None:
                return dict(concurrent_stale, created=False)
            if (
                invalidation is None
                and prior
                and prior[-1]["status"] in ("completed", "insufficient_data")
            ):
                return dict(prior[-1], created=False)
            if invalidation is not None:
                status = "stale"
                result = dict(result, invalidation=invalidation)
            recorded = _instant(live_session.clock())
            if recorded < started:
                raise ValueError("research clock moved backwards")
            item = dict(
                run_id=run_id,
                attempt=len(prior) + 1,
                event_id=uuid.uuid4().hex,
                identity=identity,
                generated_at=started.isoformat(),
                recorded_at=recorded.isoformat(),
                status=status,
                result=result,
                result_sha256=_digest(result),
            )
            live_session.ledger._append(_NAME, item)
            return dict(item, created=True)
