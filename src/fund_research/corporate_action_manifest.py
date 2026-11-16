"""离线检查公司行为目录页链和逐条审阅引用，覆盖结论始终未知。

复用持久捕获封装、站点解析及审阅链；结果描述所给原件和引用的一致性。
目录权威性、筛选召回、观察时钟、正文语义和份额适用性均需独立认证。
文件复核是非原子观察；Ledger 锁协调账本访问，外部文件仍可能随时变化。
"""

import base64
import hashlib
import json
from datetime import date

from . import bosera_discovery, corporate_action_review, huaan_discovery, zofund_discovery
from .official_announcement_discovery import _request
from .paper import _instant


def _page(ref, scope, now):
    capture = json.loads(corporate_action_review._read_file(ref))
    if capture["schema"] != "official_capture_v1":
        raise ValueError("invalid capture schema")
    record = capture["record"]
    page = record["page"]
    if type(page) is not int or page < 1:
        raise ValueError("invalid page number")
    method, endpoint, params = _request(scope["site"], scope["fund_code"], page)
    if (record["method"], record["endpoint"], record["parameters"]) != (method, endpoint, params):
        raise ValueError("request identity mismatch")
    fetch = record["fetch"]
    response = fetch["result"]
    if fetch["worker_status"] != "completed" or response["complete"] is not True:
        raise ValueError("incomplete capture")
    raw = base64.b64decode(response["raw_base64"], validate=True)
    if hashlib.sha256(raw).hexdigest() != response["sha256"]:
        raise ValueError("response hash mismatch")
    if _instant(response["observed_at"]) > now:
        raise ValueError("future observation")
    common = dict(observed_at=response["observed_at"], sha256=response["sha256"])
    if scope["site"] == "huaan":
        result = huaan_discovery.parse_directory(raw, url=endpoint, **common)
    elif scope["site"] == "bosera":
        result = bosera_discovery.parse_directory(
            raw,
            fund_code=scope["fund_code"],
            page=page,
            endpoint=endpoint,
            method=method,
            form=params,
            **common,
        )
    else:
        result = zofund_discovery.parse_directory(
            raw, endpoint=endpoint, method=method, params=params, **common
        )
    return dict(
        page=page,
        capture=dict(ref),
        response_sha256=response["sha256"],
        observed_at=response["observed_at"],
        pagination=result["pagination"],
        candidates=result["announcements"],
    )


def inspect_manifest(ledger, scope, capture_refs):
    """只读重放已给页与审阅；所有候选包含位置和缺口，不推断完整覆盖。"""
    scope = json.loads(json.dumps(scope, allow_nan=False))
    if set(scope) != {
        "account_id",
        "site",
        "fund_code",
        "share_class",
        "from_date",
        "through_date",
    }:
        raise ValueError("invalid scope")
    if scope["account_id"] not in ("frequency", "sentiment") or (
        scope["site"],
        scope["fund_code"],
        scope["share_class"],
    ) not in {("huaan", "022653", "I"), ("bosera", "023520", "A"), ("zofund", "003096", "C")}:
        raise ValueError("unsupported account or fund share")
    start, end = date.fromisoformat(scope["from_date"]), date.fromisoformat(scope["through_date"])
    if (
        start.isoformat() != scope["from_date"]
        or end.isoformat() != scope["through_date"]
        or start > end
    ):
        raise ValueError("invalid scope interval")
    if not isinstance(capture_refs, list):
        raise ValueError("capture references must be a list")
    with ledger.lock:
        now = _instant(ledger.clock())
        before = corporate_action_review.replay_reviews(ledger)
        events = {e["event_id"]: e for e in before["events"]}
        pages, failures = [], []
        for index, ref in enumerate(capture_refs):
            try:
                pages.append(_page(ref, scope, now))
            except Exception as exc:
                failures.append(
                    dict(index=index, capture=ref, reason=f"{type(exc).__name__}: {exc}")
                )
        numbers = [p["page"] for p in pages]
        contiguous = bool(numbers) and not failures and numbers == list(range(1, len(numbers) + 1))
        candidates = []
        used_reviews = []
        for page in pages:
            for row in page["candidates"]:
                matches = []
                for state in before["reviews"]:
                    event = events[state["event_id"]]
                    content = event["content"]
                    if (
                        content["scope"] == scope
                        and content["directory"]["capture"] == page["capture"]
                        and content["directory"]["position"] == row["position"]
                        and content["announcement"]["url"] == row["url"]
                    ):
                        matches.append(state)
                accepted = (
                    len(matches) == 1
                    and matches[0]["reason"] == "review_replayed_coverage_unverified"
                )
                if accepted:
                    used_reviews.append(events[matches[0]["event_id"]]["content"])
                candidates.append(
                    dict(
                        page=page["page"],
                        position=row["position"],
                        url=row["url"],
                        title=row.get("title"),
                        availability=row.get("availability"),
                        review_event_id=matches[0]["event_id"] if len(matches) == 1 else None,
                        review_status="replayed" if accepted else "unknown",
                        reason=None if accepted else "review_missing_ambiguous_or_unavailable",
                    )
                )
        after = corporate_action_review.replay_reviews(ledger)
        if corporate_action_review._digest(before) != corporate_action_review._digest(after):
            raise ValueError("reviews or source changed during inspection")
        for page in pages:
            try:
                corporate_action_review._read_file(page["capture"])
            except (OSError, ValueError) as exc:
                raise ValueError("capture changed during inspection") from exc
        for content in used_reviews:
            try:
                corporate_action_review._read_file(content["directory"]["capture"])
                corporate_action_review._read_file(content["announcement"]["file"])
            except (OSError, ValueError) as exc:
                raise ValueError("review source changed during inspection") from exc
        rechecked = _instant(ledger.clock())
        if rechecked < now:
            raise ValueError("inspection clock moved backwards")
        return dict(
            scope=scope,
            inspected_at=now.isoformat(),
            rechecked_at=rechecked.isoformat(),
            source_check_scope="non_atomic_observation",
            pages=pages,
            failures=failures,
            page_sequence_contiguous=contiguous,
            candidates=candidates,
            review_gap_count=sum(c["review_status"] != "replayed" for c in candidates),
            coverage_status="unknown",
            authority_status="unknown",
            time_verified=False,
        )
