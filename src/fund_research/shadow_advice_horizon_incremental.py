# 功能概述：为已归档的逐建议影子案例提供本机增量检查提示。
# 代码库关系：复用期限绑定、退出证明、版本净值、模拟账户及内容寻址原件。
# 输入输出与副作用：只为已复核结果追加指纹；变更或缺失交由完整审计处理。
# 指纹只用于安排复审；跨进程完成、来源、时钟及训练资格各自保持未知。

import hashlib
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from . import paired_portfolio_protocol as directories
from . import shadow as shadow_module
from . import shadow_advice_horizon_archive as archive
from . import shadow_advice_horizon_binding as bindings
from . import shadow_advice_horizon_control as controls
from . import shadow_advice_horizon_control_execution as control_exit
from . import shadow_advice_horizon_execution as buy_exit
from . import versioned_nav_store as versions
from .paper import PaperStore, _instant

_EVENTS = "shadow_advice_horizon_incremental_hints"
_DETERMINISTIC_CONFLICTS = {
    "cash or recorded fees do not reconcile",
    "net profit does not reconcile with cash",
    "execution NAV original or current version unavailable",
    "exit raw NAV or version unavailable",
    "sell cash or fee conservation unavailable",
    "holding control cash or assumed cost mismatch",
}


def _nav_identity(session):
    """冻结版本账本字节，允许安全复用本轮已验证索引。"""
    values = {}
    for name in (versions._EVENTS, versions._RECEIPTS, versions._ABORTS):
        path = session.ledger.root / f"{name}.jsonl"
        if not path.exists():
            values[name] = None
            continue
        if path.is_symlink():
            raise ValueError("NAV ledger symlink unavailable")
        before = path.stat()
        raw = path.read_bytes()
        after = path.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("NAV ledger changed during identity check")
        values[name] = hashlib.sha256(raw).hexdigest()
    return values


def begin_pass(session):
    """一次完整验证后保存本轮索引及账本字节身份。"""
    with session.lock, session.ledger.lock:
        before = _nav_identity(session)
        index = versions._validate_chain(session.ledger)[1]
        if _nav_identity(session) != before:
            raise ValueError("NAV chain changed while preparing incremental pass")
        return {"nav_identity": before, "nav_index": index}


def _proofs(session, module, binding_id, now, *, mode=None):
    args = {} if mode is None else {mode: True}
    events, observations, finals = module._records(session, now, **args)
    selected = [
        event
        for event in events.values()
        if event["identity"].get("binding_id") == binding_id
        or event["identity"].get("policy_id") == binding_id
    ]
    ids = {event["event_id"] for event in selected}
    final_name = module._FINALS
    if mode == "order":
        final_name = module._ORDER_FINALS
    elif mode == "created":
        final_name = module._CREATION_FINALS
    sync = [
        row
        for row in session.ledger._read(final_name + "_sync_observations")
        if row.get("event_id") in ids
    ]
    uncertain = [
        row
        for row in session.ledger._read(final_name + "_uncertainties")
        if row.get("event_id") in ids
    ]
    if any(event_id not in observations or event_id not in finals for event_id in ids):
        raise ValueError("shadow order proof incomplete")
    if len(selected) != 1:
        raise ValueError("shadow order proof missing or ambiguous")
    return {
        "events": selected,
        "observations": [observations[key] for key in sorted(ids)],
        "finals": [finals[key] for key in sorted(ids)],
        "sync": sync,
        "uncertainties": uncertain,
    }


def _artifact_hashes(session, value):
    """核对已冻结批次内的清单及原件；不扫描别的日期。"""
    root = (session.root / "nav-captures").absolute()
    result = {}

    def visit(item):
        if isinstance(item, dict):
            if isinstance(item.get("path"), str) and isinstance(item.get("sha256"), str):
                path = Path(item["path"]).absolute()
                try:
                    path.relative_to(root)
                except ValueError:
                    pass
                else:
                    if path.resolve(strict=True) != path or path.is_symlink():
                        raise ValueError("NAV artifact symlink unavailable")
                    payload = path.read_bytes()
                    digest = hashlib.sha256(payload).hexdigest()
                    if digest != item["sha256"]:
                        raise ValueError("NAV artifact changed")
                    result[str(path)] = digest
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    return result


def snapshot(session, binding_id, inputs, *, nav_index=None, source=None):
    """计算相关证据指纹；不认证历史完成或收益。"""
    with session.lock, session.ledger.lock:
        now = _instant(session.clock())
        bound = bindings.read_binding(session, binding_id)
        if bound.get("status") != "ready":
            raise ValueError("binding unavailable for incremental inspection")
        item = bound["event"]["identity"]["binding"]
        key = (str(session.ledger.root.absolute()), binding_id)
        if (
            key in buy_exit._UNCERTAIN
            or key in controls._UNCERTAIN
            or key in control_exit._UNCERTAIN
        ):
            raise ValueError("shadow execution observation uncertain")
        if nav_index is None:
            nav_index = versions._validate_chain(session.ledger)[1]
        if source is None:
            source = archive._implementation()
        modules = (
            [(buy_exit, None), (buy_exit, "order")]
            if item["action"] == "buy"
            else [
                (controls, None),
                (controls, "created"),
                (control_exit, None),
                (control_exit, "order"),
            ]
        )
        proof = [_proofs(session, module, binding_id, now, mode=mode) for module, mode in modules]
        accounts = [item["scenario_id"]]
        if item["action"] == "sell":
            accounts.append(shadow_module.holding_control_identity(item["scenario_id"], binding_id))
        path = session.root / "shadow.sqlite3"
        info = path.stat()
        if path.is_symlink() or (info.st_dev, info.st_ino) != (
            item["shadow_device"],
            item["shadow_inode"],
        ):
            raise ValueError("shadow store changed")
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, isolation_level=None)
        ) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            state = {}
            date_keys = set()
            order_navs = []
            for account in accounts:
                value = PaperStore._load(db, account)
                value.pop("equity_curve", None)
                for order in value["orders"]:
                    date_keys.add((order["fund_code"], order["execution_date"]))
                    if order.get("nav") is not None:
                        order_navs.append(
                            (order["fund_code"], order["execution_date"], order["nav"])
                        )
                state[account] = {
                    "state": value,
                    "requests": db.execute(
                        "SELECT request,payload,order_id FROM requests WHERE account=? ORDER BY request",
                        (account,),
                    ).fetchall(),
                    "scenario": db.execute(
                        "SELECT payload FROM scenarios WHERE id=?", (account,)
                    ).fetchall(),
                }
            state["advice"] = db.execute(
                "SELECT payload,status,detail FROM shadow_advice WHERE id=?", (item["scenario_id"],)
            ).fetchall()
            state["verified"] = db.execute(
                "SELECT payload_sha256,proof,verified_at FROM shadow_advice_verified WHERE id=?",
                (item["scenario_id"],),
            ).fetchall()
            db.rollback()
            if db.execute("PRAGMA data_version").fetchone()[0] != version:
                raise ValueError("shadow account changed during incremental inspection")
        relevant_nav = {
            f"{code}:{day}": nav_index.get((code, day)) for code, day in sorted(date_keys)
        }
        if any(value is None for value in relevant_nav.values()):
            raise ValueError("shadow order NAV version unavailable")
        nav_conflict = any(
            Decimal(str(nav_index[(code, day)]["unit_nav"])) != Decimal(str(nav))
            for code, day, nav in order_navs
        )
        artifacts = _artifact_hashes(session, {"inputs": inputs, "proofs": proof})
        value = {
            "binding_event": bound["event"],
            "binding_sync": bound["final_sync_observation"],
            "source": source,
            "accounts": state,
            "proofs": proof,
            "nav_versions": relevant_nav,
            "artifacts": artifacts,
        }
        return {
            "binding_id": binding_id,
            "fingerprint": directories._digest(value),
            "observed_at": _instant(session.clock()).isoformat(),
            "nav_conflict": nav_conflict,
        }


def _hints(session, binding_id):
    rows = []
    for row in session.ledger._read(_EVENTS):
        if row.get("binding_id") != binding_id:
            continue
        if row.get("event_sha256") != directories._digest(
            {key: value for key, value in row.items() if key != "event_sha256"}
        ):
            raise ValueError("incremental hint changed")
        rows.append(row)
    return rows


def existing_hint(session, binding_id, *, nav_index=None, source=None, pass_cache=None):
    """只检查现存归档的相关指纹；不认定历史跨进程完成。"""
    try:
        with session.lock, session.ledger.lock:
            now = _instant(session.clock())
            _, _, _, latest = archive._records(session, now)
            matches = [
                event for (identity, _kind), event in latest.items() if identity == binding_id
            ]
            if len(matches) != 1:
                return {"status": "waiting", "reason": "archive_missing_or_ambiguous"}
            event = matches[0]
            hints = _hints(session, binding_id)
            if not hints:
                return {
                    "status": "waiting",
                    "reason": "incremental_hint_unavailable",
                    "event": event,
                }
            hint = hints[-1]
            inputs = event["identity"]["case"]["content"]["inputs"]
            if pass_cache is not None:
                context = pass_cache.get("nav")
                if context is None or _nav_identity(session) != context["nav_identity"]:
                    context = begin_pass(session)
                    pass_cache["nav"] = context
                nav_index = context["nav_index"]
            current = snapshot(session, binding_id, inputs, nav_index=nav_index, source=source)
            if pass_cache is not None and _nav_identity(session) != context["nav_identity"]:
                pass_cache.pop("nav", None)
                raise ValueError("NAV chain changed during incremental inspection")
            if (
                hint["archive_event_sha256"] != event["event_sha256"]
                or hint["fingerprint"] != current["fingerprint"]
            ):
                return {"status": "changed", "reason": "relevant_evidence_changed", "event": event}
            if hint.get("review_status") == "deterministic_conflict":
                return {
                    "status": "unknown",
                    "reason": "previous_deterministic_conflict",
                    "detail": hint.get("review_detail"),
                    "skip_revalidation": True,
                    "current_observed_at": current["observed_at"],
                    "cross_process_completion_authentication": "unknown",
                    "local_research_eligible": False,
                }
            return {
                "status": "archived_unchanged",
                "binding_id": binding_id,
                "archive_event_sha256": event["event_sha256"],
                "hint_observed_at": hint["observed_at"],
                "current_observed_at": current["observed_at"],
                "cross_process_completion_authentication": "unknown",
                "local_research_eligible": False,
                "main_account_win_rate": "excluded",
                "previously_recorded_result": event["identity"]["case"]["content"]["result"],
            }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        return {
            "status": "unknown",
            "reason": "incremental_evidence_unavailable",
            "detail": str(exc),
        }


def save_hint(session, binding_id, archived, before, inputs, *, nav_index=None, source=None):
    """仅在完整审计前后的相关证据一致时，保存以后可比较的本机提示。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            review_status = "observed"
            review_detail = None
            if archived.get("status") == "observed":
                archived_event = archived["event"]
            elif (
                archived.get("status") == "unknown"
                and archived.get("detail") in _DETERMINISTIC_CONFLICTS
            ):
                if (
                    archived["detail"]
                    in {
                        "execution NAV original or current version unavailable",
                        "exit raw NAV or version unavailable",
                    }
                    and before.get("nav_conflict") is not True
                ):
                    raise ValueError("unconfirmed NAV failure remains retryable")
                _, _, _, latest = archive._records(session, _instant(session.clock()))
                matches = [
                    event for (identity, _kind), event in latest.items() if identity == binding_id
                ]
                if len(matches) != 1:
                    raise ValueError("previous archive unavailable for conflict")
                archived_event = matches[0]
                review_status = "deterministic_conflict"
                review_detail = archived["detail"]
            else:
                raise ValueError("transient or unclassified failure remains retryable")
            after = snapshot(session, binding_id, inputs, nav_index=nav_index, source=source)
            if before["fingerprint"] != after["fingerprint"] or _instant(
                after["observed_at"]
            ) < _instant(before["observed_at"]):
                raise ValueError("shadow evidence changed around archive")
            event = {
                "binding_id": binding_id,
                "archive_event_sha256": archived_event["event_sha256"],
                "fingerprint": after["fingerprint"],
                "observed_at": after["observed_at"],
                "review_status": review_status,
                "review_detail": review_detail,
            }
            event["event_sha256"] = directories._digest(event)
            existing = _hints(session, binding_id)
            if existing and all(
                existing[-1].get(key) == event[key]
                for key in ("archive_event_sha256", "fingerprint", "review_status", "review_detail")
            ):
                return {"status": "existing", "event": existing[-1]}
            session.ledger._append(_EVENTS, event)
            directories._sync_ledger_directory(session.ledger)
            check()
            return {
                "status": "recorded",
                "event": event,
                "final_observation_durability_authentication": "unknown",
            }
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error) as exc:
        return {"status": "unknown", "reason": "incremental_hint_unavailable", "detail": str(exc)}
