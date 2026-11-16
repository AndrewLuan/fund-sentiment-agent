"""将已审计交易案例追加到 Ledger 的不可变 JSONL 事件中。

archive_live_trade_cases 按周期锁、账本锁顺序调用 build_live_trade_cases，使用同一
账本的 _read/_append 和 fsync 追加事件。每个账户和买单形成独立版本链；最新内容
相同复用，变化或回退都追加并引用前一事件。读取时核验身份、内容哈希与链顺序；
部分完整事件写入后的重试可恢复，损坏或半截 JSONL 保持原样并报错。
read_trade_case_archive 持账本锁返回已核验事件；模块不读取行情、不调用模型，
也不创建模拟订单。时间来自 LiveSession 的实际注入时钟，未来案例拒绝归档。
"""

import json
import uuid
from decimal import Decimal, InvalidOperation
from hashlib import sha256

from .paper import _instant
from .trade_cases import build_live_trade_cases

_NAME = "trade_case_archive"


def _content_hash(content):
    raw = json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(raw.encode("utf-8")).hexdigest()


def _validated_events(ledger):
    events = ledger._read(_NAME)
    latest, identities = {}, set()
    for item in events:
        try:
            event_id = item["event_id"]
            key = (item["account_id"], item["buy_order_id"])
            case = item["case"]
            if (
                not isinstance(event_id, str)
                or not event_id
                or event_id in identities
                or case["account_id"] != key[0]
                or case["buy_order_id"] != key[1]
                or _content_hash(case) != item["content_sha256"]
                or item["previous_event_id"] != (latest[key]["event_id"] if key in latest else None)
                or _instant(item["generated_at"]) > _instant(item["recorded_at"])
                or (
                    key in latest
                    and _instant(latest[key]["recorded_at"]) > _instant(item["recorded_at"])
                )
            ):
                raise ValueError("invalid trade case archive chain")
            identities.add(event_id)
            latest[key] = item
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid trade case archive event") from exc
    return events, latest


def read_trade_case_archive(ledger):
    """只读返回已校验的完整事件列表。"""
    with ledger.lock:
        return _validated_events(ledger)[0]


def archive_live_trade_cases(live_session, account_ids):
    """冻结真实构建结果并追加新版本，返回本次每个案例对应的事件。"""
    with live_session.lock:
        with live_session.ledger.lock:
            built = build_live_trade_cases(live_session, account_ids)
            now = _instant(live_session.clock())
            generated = _instant(built["generated_at"])
            if generated > now:
                raise ValueError("case generation is in the future")
            cases = built["cases"]
            seen = set()
            prepared = []
            for case in cases:
                key = (case["account_id"], case["buy_order_id"])
                if (
                    key in seen
                    or key[0] not in account_ids
                    or not all(isinstance(x, str) and x for x in key)
                ):
                    raise ValueError("duplicate or invalid case identity")
                seen.add(key)
                status, label = case["status"], case["label"]
                if status not in ("holding", "pending_payment", "unresolved", "completed"):
                    raise ValueError("invalid case status")
                if status == "completed":
                    try:
                        value = Decimal(str(case["final_profit_exact"]))
                    except InvalidOperation as exc:
                        raise ValueError("invalid completed case profit") from exc
                    if not value.is_finite():
                        raise ValueError("invalid completed case profit")
                    expected = "positive" if value > 0 else "negative" if value < 0 else "zero"
                    if (
                        label != expected
                        or not case.get("verified_snapshot")
                        or case.get("label_available_at") is None
                        or _instant(case["label_available_at"]) > generated
                        or _instant(case["label_available_at"])
                        < _instant(case["verified_snapshot"]["captured_at"])
                    ):
                        raise ValueError("invalid completed case label or availability")
                elif label != "unknown" or case.get("label_available_at") is not None:
                    raise ValueError("unfinished case must remain unknown")
                prepared.append((key, case, _content_hash(case)))
            events, latest = _validated_events(live_session.ledger)
            if any(_instant(event["recorded_at"]) > now for event in events):
                raise ValueError("archive contains future event")
            out = []
            for key, case, digest in prepared:
                previous = latest.get(key)
                if previous and previous["content_sha256"] == digest:
                    out.append(previous)
                    continue
                recorded = _instant(live_session.clock())
                if recorded < generated or (
                    previous and recorded < _instant(previous["recorded_at"])
                ):
                    raise ValueError("archive clock precedes case or prior event")
                item = dict(
                    event_id=uuid.uuid4().hex,
                    account_id=key[0],
                    buy_order_id=key[1],
                    content_sha256=digest,
                    generated_at=generated.isoformat(),
                    recorded_at=recorded.isoformat(),
                    previous_event_id=previous["event_id"] if previous else None,
                    case=case,
                )
                live_session.ledger._append(_NAME, item)
                latest[key] = item
                out.append(item)
            return {"generated_at": generated.isoformat(), "events": out}
