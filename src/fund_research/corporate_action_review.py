"""追加及重放公司行为公告审阅记录，保留原件引用和版本链。

结果只表示本地记录与原件引用可重放；观察时间、公告语义和目录覆盖仍待认证。
调用方须控制账本及原件目录；本模块不生成覆盖完整性或收益结论。
"""

import base64
import hashlib
import json
import re
import uuid
from datetime import date
from pathlib import Path

from . import bosera_discovery, huaan_discovery, zofund_discovery
from .official_announcement_discovery import _request
from .paper import _instant

_NAME = "corporate_action_reviews"


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _read_file(ref):
    if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
        raise ValueError("invalid file reference")
    if not isinstance(ref["path"], str) or not Path(ref["path"]).is_absolute():
        raise ValueError("absolute file path required")
    if not isinstance(ref["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]):
        raise ValueError("invalid file hash")
    raw = Path(ref["path"]).read_bytes()
    if not raw or hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("file missing or changed")
    return raw


def _review_content(content, now):
    scope = content["scope"]
    if set(scope) != {
        "account_id",
        "fund_code",
        "share_class",
        "from_date",
        "through_date",
        "site",
    }:
        raise ValueError("invalid scope")
    if scope["account_id"] not in ("frequency", "sentiment"):
        raise ValueError("invalid account")
    if not isinstance(scope["share_class"], str) or not scope["share_class"].strip():
        raise ValueError("invalid share class")
    if (scope["site"], scope["fund_code"], scope["share_class"]) not in {
        ("huaan", "022653", "I"),
        ("bosera", "023520", "A"),
        ("zofund", "003096", "C"),
    }:
        raise ValueError("unsupported fund share identity")
    start, end = (date.fromisoformat(scope[k]) for k in ("from_date", "through_date"))
    if (
        start > end
        or start.isoformat() != scope["from_date"]
        or end.isoformat() != scope["through_date"]
    ):
        raise ValueError("invalid scope dates")
    directory = content["directory"]
    capture = json.loads(_read_file(directory["capture"]))
    if capture["schema"] != "official_capture_v1":
        raise ValueError("invalid capture schema")
    record = capture["record"]
    page = record["page"]
    if type(page) is not int or page < 1:
        raise ValueError("invalid page")
    method, endpoint, params = _request(scope["site"], scope["fund_code"], page)
    if (record["method"], record["endpoint"], record["parameters"]) != (method, endpoint, params):
        raise ValueError("directory request mismatch")
    response = record["fetch"]["result"]
    if record["fetch"]["worker_status"] != "completed" or response["complete"] is not True:
        raise ValueError("incomplete directory capture")
    raw = base64.b64decode(response["raw_base64"], validate=True)
    if hashlib.sha256(raw).hexdigest() != response["sha256"]:
        raise ValueError("directory bytes mismatch")
    observed = _instant(response["observed_at"])
    verified = _instant(content["verified_at"])
    if observed > verified or verified > now:
        raise ValueError("invalid review time")
    common = dict(observed_at=response["observed_at"], sha256=response["sha256"])
    if scope["site"] == "huaan":
        parsed = huaan_discovery.parse_directory(raw, url=endpoint, **common)
    elif scope["site"] == "bosera":
        parsed = bosera_discovery.parse_directory(
            raw,
            fund_code=scope["fund_code"],
            page=page,
            endpoint=endpoint,
            method=method,
            form=params,
            **common,
        )
    else:
        parsed = zofund_discovery.parse_directory(
            raw, endpoint=endpoint, method=method, params=params, **common
        )
    index = directory["position"]
    if type(index) is not int or index < 0 or index >= len(parsed["announcements"]):
        raise ValueError("directory position unavailable")
    item = parsed["announcements"][index]
    if item.get("url") != content["announcement"]["url"]:
        raise ValueError("announcement link mismatch")
    _read_file(content["announcement"]["file"])
    if _instant(content["announcement"]["observed_at"]) > verified:
        raise ValueError("announcement observed after review")
    position = content["announcement"]["location"]
    if not isinstance(position, str) or not position.strip():
        raise ValueError("announcement location required")
    event = content["event"]
    if not isinstance(event, dict) or not event or "complete" in event:
        raise ValueError("event description required")
    return item


def _validated(ledger, now):
    events = ledger._read(_NAME)
    latest, seen = {}, set()
    for item in events:
        key = item["review_id"]
        if (
            item["event_id"] in seen
            or _digest(item["identity"]) != key
            or item.get("event_sha256")
            != _digest({k: v for k, v in item.items() if k != "event_sha256"})
            or item["previous_event_id"] != (latest[key]["event_id"] if key in latest else None)
            or item["content_sha256"] != _digest(item["content"])
            or item["action"] not in ("review", "revoke")
            or _instant(item["recorded_at"]) > now
            or _instant(item["content"]["verified_at"]) > _instant(item["recorded_at"])
            or _instant(item["content"]["announcement"]["observed_at"])
            > _instant(item["content"]["verified_at"])
            or (
                item["action"] == "revoke"
                and (
                    key not in latest
                    or latest[key]["action"] != "review"
                    or item["content_sha256"] != latest[key]["content_sha256"]
                )
            )
            or (
                key in latest
                and _instant(item["recorded_at"]) < _instant(latest[key]["recorded_at"])
            )
        ):
            raise ValueError("invalid review chain")
        if item["identity"] != {
            "scope": item["content"]["scope"],
            "url": item["content"]["announcement"]["url"],
        }:
            raise ValueError("review identity mismatch")
        seen.add(item["event_id"])
        latest[key] = item
    return events, latest


def append_review(ledger, content, *, action="review"):
    """账本锁内复核输入并追加审阅或撤销；同内容重试复用最后版本。"""
    content = json.loads(json.dumps(content, ensure_ascii=False, allow_nan=False))
    if action not in ("review", "revoke"):
        raise ValueError("invalid review action")
    with ledger.lock:
        now = _instant(ledger.clock())
        _, latest = _validated(ledger, now)
        if action == "review":
            _review_content(content, now)
        identity = {"scope": content["scope"], "url": content["announcement"]["url"]}
        key = _digest(identity)
        previous = latest.get(key)
        if previous and now < _instant(previous["recorded_at"]):
            raise ValueError("review clock moved backwards")
        digest = _digest(content)
        if previous and previous["action"] == action and previous["content_sha256"] == digest:
            return dict(previous, created=False)
        if action == "revoke" and (
            not previous or previous["action"] != "review" or previous["content_sha256"] != digest
        ):
            raise ValueError("matching active review required for revocation")
        event = dict(
            event_id=uuid.uuid4().hex,
            review_id=key,
            identity=identity,
            action=action,
            content=content,
            content_sha256=digest,
            previous_event_id=previous["event_id"] if previous else None,
            recorded_at=now.isoformat(),
        )
        event["event_sha256"] = _digest(event)
        ledger._append(_NAME, event)
        return dict(event, created=True)


def replay_reviews(ledger):
    """返回版本链与逐项原件可重放状态；所有覆盖结论保持 unknown。"""
    with ledger.lock:
        now = _instant(ledger.clock())
        events, latest = _validated(ledger, now)
        result = []
        for item in latest.values():
            status, reason = "unknown", "revoked"
            if item["action"] == "review":
                try:
                    _review_content(item["content"], now)
                    reason = "review_replayed_coverage_unverified"
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
            result.append(
                dict(
                    review_id=item["review_id"],
                    event_id=item["event_id"],
                    status=status,
                    reason=reason,
                )
            )
        return dict(events=events, reviews=result, coverage_status="unknown")
