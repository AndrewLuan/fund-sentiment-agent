# 功能概述：从本机公告捕获和审阅账本发现主账户已结清交易的复核材料。
# 主要职责：按真实订单日期、审阅范围和基金请求身份匹配页文件，并保留歧义。
# 代码库关系：复用现有逐批复核、workflow 胜率判定及暂定 outbox。
# 输入输出与副作用：仅读取调用方指定目录与模拟账本；显式要求时登记暂定提醒。

import hashlib
import json
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import corporate_action_manifest as manifests
from . import corporate_action_review as reviews
from .daily_supervision import read_account_snapshots
from .official_announcement_discovery import _request
from .paper import _day, _instant
from .provisional_workflow_win_rate import decide_provisional_win_rate
from .reviewed_workflow_win_rate import inspect_reviewed_workflow
from .workflow_proof_audit import audit_proven_workflow

_FUNDS = {"023520": ("bosera", "A"), "022653": ("huaan", "I"), "003096": ("zofund", "C")}


def _sources(session, directories, batches):
    """按目录或持久批次清单归组，原件及不同轮次均保留。"""
    replay = reviews.replay_reviews(session.ledger)
    events = {event["event_id"]: event for event in replay["events"]}
    active = [
        events[row["event_id"]]
        for row in replay["reviews"]
        if events[row["event_id"]]["action"] == "review"
    ]
    explicit = {}
    for name, paths in batches.items():
        if not isinstance(name, str) or not name or not isinstance(paths, list) or not paths:
            raise ValueError("invalid capture batch")
        for path in paths:
            if not isinstance(path, str) or not Path(path).is_absolute():
                raise ValueError("absolute capture batch path required")
            resolved = str(Path(path).resolve())
            if resolved in explicit:
                raise ValueError("capture belongs to multiple explicit batches")
            explicit[resolved] = "batch:" + name
    refs, roots = {}, set()
    for event in active:
        ref = event["content"]["directory"]["capture"]
        path = str(Path(ref["path"]).resolve())
        refs[(path, ref["sha256"])] = ref
        roots.add(Path(path).parent)
    for path in explicit:
        raw = Path(path).read_bytes()
        refs[(path, hashlib.sha256(raw).hexdigest())] = {
            "path": path,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    for directory in [*roots, *directories]:
        root = Path(directory)
        if not root.is_dir():
            raise ValueError(f"capture directory unavailable: {root}")
        for path in root.glob("capture-*.json"):
            raw = path.read_bytes()
            ref = {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
            refs[(ref["path"], ref["sha256"])] = ref
    return active, [
        {"ref": ref, "group": explicit.get(path, "directory:" + str(Path(path).parent))}
        for (path, _), ref in refs.items()
    ]


def _choose_evidence(session, item, state, active, refs):
    fund, buy_id = item["fund_code"], item["buy_order_id"]
    if fund not in _FUNDS:
        raise ValueError("fund discovery unsupported")
    site, share = _FUNDS[fund]
    buys = [o for o in state["orders"] if o.get("order_id") == buy_id and o.get("side") == "buy"]
    sales = [
        o
        for o in state["orders"]
        if o.get("side") == "sell"
        and any(part.get("buy_order_id") == buy_id for part in (o.get("allocations") or []))
    ]
    if len(buys) != 1 or not sales:
        raise ValueError("batch order dates unavailable")
    start = _day(buys[0]["execution_date"])
    end = max(_day(o["confirm_date"]) for o in sales)
    scopes = {}
    for event in active:
        scope = event["content"]["scope"]
        if (scope["account_id"], scope["fund_code"], scope["site"], scope["share_class"]) != (
            "sentiment",
            fund,
            site,
            share,
        ):
            continue
        if _day(scope["from_date"]) <= start and _day(scope["through_date"]) >= end:
            scopes[reviews._digest(scope)] = scope
    if len(scopes) > 1:
        raise ValueError("multiple applicable review scopes")
    scope = next(
        iter(scopes.values()),
        dict(
            account_id="sentiment",
            site=site,
            fund_code=fund,
            share_class=share,
            from_date=start.isoformat(),
            through_date=end.isoformat(),
        ),
    )
    scope_end = datetime.combine(
        _day(scope["through_date"]) + timedelta(days=1), time.min, tzinfo=ZoneInfo("Asia/Shanghai")
    )
    groups, unranked = {}, []
    now = _instant(session.clock())
    for entry in refs:
        ref = entry["ref"]
        try:
            capture = json.loads(reviews._read_file(ref))
            record = capture["record"]
            page = record["page"]
            if type(page) is not int or page < 1:
                raise ValueError("capture page identity unavailable")
            if (record["method"], record["endpoint"], record["parameters"]) != _request(
                site, fund, page
            ):
                continue
            observed = _instant(record["fetch"]["result"]["observed_at"])
            if observed > now:
                raise ValueError("capture observation in future")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            unranked.append(
                {"group": entry["group"], "capture": ref, "reason": f"{type(exc).__name__}: {exc}"}
            )
            continue
        if observed < scope_end:
            continue
        group = groups.setdefault(entry["group"], {"pages": {}, "observed_at": observed})
        group["observed_at"] = max(group["observed_at"], observed)
        group["pages"].setdefault(page, []).append(ref)
    if unranked:
        return None, {
            "status": "unknown",
            "reason": "capture group timing or identity unavailable",
            "unranked": unranked,
            "groups": [
                {
                    "group": key,
                    "observed_at": value["observed_at"].isoformat(),
                    "pages": sorted(value["pages"]),
                }
                for key, value in sorted(groups.items())
            ],
        }
    if not groups:
        raise ValueError("no matching directory captures")
    latest = max(group["observed_at"] for group in groups.values())
    selected = [key for key, value in groups.items() if value["observed_at"] == latest]
    if len(selected) != 1:
        return None, {
            "status": "unknown",
            "reason": "multiple capture groups share latest time",
            "groups": [
                {
                    "group": key,
                    "observed_at": value["observed_at"].isoformat(),
                    "pages": sorted(value["pages"]),
                }
                for key, value in sorted(groups.items())
            ],
        }
    selected = selected[0]
    pages = groups[selected]["pages"]
    diagnostics = [
        {
            "group": key,
            "observed_at": value["observed_at"].isoformat(),
            "pages": sorted(value["pages"]),
            "selected": key == selected,
            "duplicate_pages": sorted(
                p for p, values in value["pages"].items() if len(values) != 1
            ),
        }
        for key, value in sorted(groups.items())
    ]
    if any(len(values) != 1 for values in pages.values()):
        return None, {
            "status": "unknown",
            "reason": "multiple captures for a directory page",
            "groups": diagnostics,
        }
    if sorted(pages) != list(range(1, len(pages) + 1)):
        return None, {
            "status": "unknown",
            "reason": "directory page sequence incomplete",
            "groups": diagnostics,
        }
    try:
        for values in pages.values():
            manifests._page(values[0], scope, now)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return None, {
            "status": "unknown",
            "reason": f"{type(exc).__name__}: {exc}",
            "groups": diagnostics,
        }
    return {"scope": scope, "capture_refs": [pages[p][0] for p in sorted(pages)]}, {
        "status": "selected",
        "reason": None,
        "groups": diagnostics,
    }


def inspect_discovered_workflow(session, capture_dirs=(), *, record_provisional=False):
    """自动发现证据，逐笔保留失败原因，并复用既有暂定 outbox。"""
    if not isinstance(capture_dirs, (list, tuple)):
        raise ValueError("capture_dirs must be a list or tuple")
    with session.lock, session.ledger.lock:
        decision = decide_provisional_win_rate(audit_proven_workflow(session, "sentiment"))
        state = read_account_snapshots(session.paper.path, "sentiment")["state"]
        evidence, diagnostics = {}, {}
        try:
            manifest = session.root / "official-capture-batches.json"
            batches, stored_dirs = {}, []
            if manifest.exists():
                stored = json.loads(manifest.read_text())
                if (
                    not {"schema", "batches"} <= set(stored)
                    or set(stored) - {"schema", "batches", "directories"}
                    or stored["schema"] != "official_capture_batches_v1"
                    or not isinstance(stored["batches"], dict)
                ):
                    raise ValueError("invalid persisted capture batches")
                batches = stored["batches"]
                stored_dirs = stored.get("directories", [])
                if not isinstance(stored_dirs, list) or any(
                    not isinstance(path, str) or not Path(path).is_absolute()
                    for path in stored_dirs
                ):
                    raise ValueError("absolute persisted capture directories required")
            default_dir = session.root / "official-captures"
            defaults = []
            if default_dir.exists():
                if not default_dir.is_dir():
                    raise ValueError("default capture directory unavailable")
                defaults = [default_dir, *(path for path in default_dir.iterdir() if path.is_dir())]
            active, refs = _sources(session, [*capture_dirs, *stored_dirs, *defaults], batches)
            source_error = None
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            active, refs, source_error = [], [], f"{type(exc).__name__}: {exc}"
        for item in decision["included"]:
            buy_id = item["buy_order_id"]
            try:
                if source_error:
                    raise ValueError(source_error)
                chosen, diagnostics[buy_id] = _choose_evidence(session, item, state, active, refs)
                if chosen is not None:
                    evidence[buy_id] = chosen
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                diagnostics[buy_id] = {
                    "status": "unknown",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
        result = inspect_reviewed_workflow(session, evidence, record_provisional=record_provisional)
        result["discovery"] = {
            "batches": diagnostics,
            "capture_group_authentication": "unknown",
            "selection_rule": "latest_max_observed_at_in_applicable_group_without_fallback",
            "multipage_consistency_assumption": "directory_stable_during_page_capture",
        }
        return result
