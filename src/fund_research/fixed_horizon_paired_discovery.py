"""只读发现固定期限配对策略与模拟账户的当前状态。

读取固定策略、动作、skip 和受控账户证明；逐项返回本机观察及未知原因。
SQLite 仅以只读模式打开，输入来自本地账本与已存在的模拟账户。
"""

import json
import os
import sqlite3
import stat
from contextlib import closing, contextmanager
from pathlib import Path

from . import fixed_horizon_paired_evidence as evidence
from . import fixed_horizon_paired_executor as executor
from . import fixed_horizon_paired_guard as guard
from . import fixed_horizon_paired_skip as skip
from . import paired_portfolio_protocol as directories
from . import provisional_paired_cases as paired_cases
from . import provisional_paired_discovery as legacy
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from .paper import _instant


@contextmanager
def _reader(path, clock):
    """固定普通文件身份，开启只读一致视图。"""
    path = Path(path)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("symlink paired database rejected")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        initial = os.fstat(fd)
        if not stat.S_ISREG(initial.st_mode):
            raise ValueError("paired database must be a regular file")
        identity = (initial.st_dev, initial.st_ino)
        resolved = path.resolve(strict=True)

        def check():
            current = os.lstat(path)
            if (
                path.is_symlink()
                or path.parent.is_symlink()
                or path.resolve(strict=True) != resolved
                or (current.st_dev, current.st_ino) != identity
                or (os.fstat(fd).st_dev, os.fstat(fd).st_ino) != identity
            ):
                raise ValueError("paired database identity changed")

        check()
        with closing(
            sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        ) as db:
            db.execute("BEGIN")
            db.execute("PRAGMA query_only = ON")
            view = paired._inspect_db(db, now=_instant(clock()))
            yield db, view, check
            check()
            db.rollback()
    finally:
        os.close(fd)


def _records(ledger, now):
    policies = evidence._records(
        ledger, now, evidence._POLICIES, evidence._POLICY_OBSERVATIONS, evidence._POLICY_FINALS
    )
    actions = evidence._records(
        ledger, now, evidence._ACTIONS, evidence._ACTION_OBSERVATIONS, evidence._ACTION_FINALS
    )
    return policies, actions, skip.records(ledger, now)


def _activity(db, view, guard_state, policy_id, actions, skips, now, *, liquidation, ledger):
    """报告已保存动作的观察，结果验证失败时保留未知。"""
    result_table = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (executor._TABLE,)
    ).fetchone()
    saved = {}
    verification = "verified"
    reason = None
    if result_table:
        try:
            executor._validate_results(
                db, view, actions[0], allow_settled=True, verified_liquidation_requests=liquidation
            )
            saved = {
                key: json.loads(raw)
                for key, raw in db.execute(f"SELECT action_id,payload FROM {executor._TABLE}")
            }
            for action_id in saved:
                matching = [
                    event for event in actions[0].values() if event["record_id"] == action_id
                ]
                if len(matching) != 1:
                    raise ValueError("fixed result action unavailable")
                identity = matching[0]["identity"]
                if (
                    identity["policy_id"] != policy_id
                    or identity["carrier_protocol_id"]
                    != guard_state["identity"]["carrier_protocol_id"]
                    or identity["fund_code"] != identity["decision"]["fund_code"]
                    or identity["target_date"] != identity["decision"]["target_nav_date"]
                    or identity["policy_event_sha256"] != guard_state["policy_event_sha256"]
                    or identity["policy_final_sha256"] != guard_state["policy_final_sha256"]
                ):
                    raise ValueError("fixed result policy identity mismatch")
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, ArithmeticError) as exc:
            verification, reason = "unknown", f"{type(exc).__name__}: {exc}"
    elif any(state["orders"] or state.get("advices") for state in view["accounts"].values()):
        verification, reason = "unknown", "fixed result table unavailable"
    rows = []
    for event in actions[0].values():
        ident = event["identity"]
        if ident["policy_id"] != policy_id:
            continue
        final = actions[2].get(event["event_id"])
        item = {
            "action_id": event["record_id"],
            "fund_code": ident["fund_code"],
            "target_date": ident["target_date"],
            "deadline": ident["decision"]["deadline"],
            "observation_status": "observed" if final else "unknown",
            "status": "unknown",
        }
        payload = saved.get(event["record_id"])
        identity_matches = (
            ident["carrier_protocol_id"] == guard_state["identity"]["carrier_protocol_id"]
            and ident["policy_event_sha256"] == guard_state["policy_event_sha256"]
            and ident["policy_final_sha256"] == guard_state["policy_final_sha256"]
            and ident["fund_code"] == ident["decision"]["fund_code"]
            and ident["target_date"] == ident["decision"]["target_nav_date"]
        )
        if not identity_matches:
            item["observation_status"] = "unknown"
            item["reason"] = "action_policy_or_carrier_mismatch"
        elif payload is not None and verification == "verified":
            try:
                _, completed = executor._completion(
                    db, payload, now, deadline=ident["decision"]["deadline"]
                )
                if completed is not None and final is not None:
                    syncs = [
                        row
                        for row in ledger._read(evidence._ACTION_FINALS + "_sync_observations")
                        if row["event_id"] == event["event_id"]
                    ]
                    if (
                        len(syncs) != 1
                        or syncs[0]["final_sha256"] != final["final_sha256"]
                        or syncs[0]["sync_observation_sha256"]
                        != directories._digest(
                            {k: v for k, v in syncs[0].items() if k != "sync_observation_sha256"}
                        )
                        or not _instant(final["observed_at"])
                        <= _instant(syncs[0]["observed_at"])
                        < _instant(ident["decision"]["deadline"])
                        or any(
                            _instant(arm["advice"]["recorded_at"])
                            <= _instant(syncs[0]["observed_at"])
                            for arm in payload["arms"].values()
                        )
                    ):
                        raise ValueError("fixed action sync timing unavailable")
                    item["status"] = "applied"
                else:
                    item["reason"] = "execution_observation_unavailable"
            except (OSError, sqlite3.Error, KeyError, TypeError, ValueError) as exc:
                item["reason"] = f"{type(exc).__name__}: {exc}"
        elif verification == "unknown":
            item["reason"] = "result_proof_unavailable"
        elif final is None:
            item["reason"] = "action_observation_unavailable"
        elif now > _instant(ident["decision"]["deadline"]):
            item.update(status="expired", reason="deadline_passed")
        else:
            item["status"] = "pending"
        rows.append(item)
    skipped = []
    for event in skips[0].values():
        ident = event["identity"]
        if ident["policy_id"] == policy_id:
            identity_matches = (
                ident["carrier_protocol_id"] == guard_state["identity"]["carrier_protocol_id"]
                and ident["policy_event_sha256"] == guard_state["policy_event_sha256"]
                and ident["policy_final_sha256"] == guard_state["policy_final_sha256"]
            )
            item = {
                "skip_id": event["record_id"],
                "fund_code": ident["fund_code"],
                "target_date": ident["target_date"],
                "reason": ident["decision"]["reason"],
                "observation_status": "observed"
                if identity_matches and event["event_id"] in skips[2]
                else "unknown",
            }
            if not identity_matches:
                item["error"] = "skip_policy_or_carrier_mismatch"
            elif event["event_id"] not in skips[2]:
                item["error"] = "skip_observation_unavailable"
            skipped.append(item)

    rows.sort(key=lambda x: (x["target_date"], x["fund_code"]))
    skipped.sort(key=lambda x: (x["target_date"], x["fund_code"]))
    return {
        "actions": rows,
        "skips": skipped,
        "result_verification": verification,
        "result_error": reason,
        "pending_actions": sum(row["status"] == "pending" for row in rows),
        "applied_actions": sum(row["status"] == "applied" for row in rows),
        "unknown_actions": sum(row["status"] == "unknown" for row in rows),
    }


def discover_fixed_paired(session):
    """读取现有固定策略与账户；每个无法验证的环节返回 unknown 和原因。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check_root:
        now = _instant(session.clock())
        output = {
            "schema": "fixed_horizon_paired_discovery_v1",
            "observed_at": now.isoformat(),
            "forward_enabled": session.settings.enabled is True,
            "registry_status": "verified",
            "registry_error": None,
            "carriers": [],
            "unclassified_stores": [],
            "independent_time_authentication": "unknown",
        }
        try:
            claims = guard._claims(session.ledger, now)
            policies, actions, skips = _records(session.ledger, now)
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, RuntimeError) as exc:
            output.update(registry_status="unknown", registry_error=f"{type(exc).__name__}: {exc}")
            return output
        policy_by_carrier = {
            event["identity"]["carrier_protocol_id"]: event for event in policies[0].values()
        }
        carrier_ids = set(claims) | set(policy_by_carrier)
        folder = Path(session.root) / "provisional-paired"
        if folder.is_symlink():
            output.update(
                registry_status="unknown",
                registry_error="ValueError: paired directory is a symlink",
            )
            return output
        # 读取已有专库中的孤立 guard；其他旧配对账户继续由原入口发现。
        if folder.is_dir():
            for path in folder.glob("*.sqlite3"):
                if path.stem in carrier_ids:
                    continue
                try:
                    with _reader(path, session.clock) as (db, _, check):
                        if guard._read(db, now) is not None:
                            carrier_ids.add(path.stem)
                        check()
                except (OSError, sqlite3.Error, KeyError, TypeError, ValueError) as exc:
                    output["unclassified_stores"].append(
                        {
                            "path": str(path),
                            "status": "unknown",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        if not carrier_ids:
            check_root()
            return output
        try:
            reservation = cases._reserve_account(session)
            reserved = reservation.__enter__()
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, RuntimeError) as exc:
            reserved = None
            reserve_error = f"{type(exc).__name__}: {exc}"
        try:
            for carrier_id in sorted(carrier_ids):
                claim, event = claims.get(carrier_id), policy_by_carrier.get(carrier_id)
                identity = event["identity"] if event else (claim["identity"] if claim else None)
                policy = identity["policy"] if identity else None
                path = folder / f"{carrier_id}.sqlite3"
                entry = {
                    "carrier_protocol_id": carrier_id,
                    "policy_id": event["record_id"] if event else None,
                    "paired_path": str(path),
                    "state": "unknown",
                    "window_status": legacy._window(policy, now) if policy else "unknown",
                    "funds": sorted(policy["funds"]) if policy else None,
                    "nav_method_id": policy["nav_method_id"] if policy else None,
                    "model_id": policy["model_id"] if policy else None,
                    "model_sha256": policy["model_sha256"] if policy else None,
                    "binding_status": "unknown",
                    "executor_identity_status": "unknown",
                    "accounts": None,
                    "settlement_status": "unknown",
                    "activity": None,
                    "errors": [],
                }
                try:
                    with _reader(path, session.clock) as (db, view, check_pair):
                        g = guard._read(db, now)
                        if g is None:
                            raise ValueError("fixed carrier guard unavailable")
                        guard._claim_matches(g, claim)
                        if (
                            g["identity"]["carrier_protocol_id"] != carrier_id
                            or g["identity"]["store_sha256"] != view["identity_sha256"]
                        ):
                            raise ValueError("fixed carrier identity mismatch")
                        if g["state"] == "pending":
                            entry["state"] = "pending"
                        elif (
                            event is not None
                            and event["event_id"] in policies[2]
                            and g["policy_record_id"] == event["record_id"]
                            and g["policy_event_sha256"] == event["event_sha256"]
                            and g["policy_final_sha256"]
                            == policies[2][event["event_id"]]["final_sha256"]
                            and guard._activation(session.ledger, g, now) is not None
                        ):
                            entry["state"] = "active"
                        else:
                            entry["errors"].append(
                                "fixed activation or policy observation unavailable"
                            )
                        try:
                            entry["executor_identity_status"] = (
                                "matching"
                                if guard.executor_identity() == g["identity"]["executor_identity"]
                                else "changed"
                            )
                        except (OSError, ValueError) as exc:
                            entry["errors"].append(
                                f"executor identity: {type(exc).__name__}: {exc}"
                            )
                        entry["accounts"] = legacy._outstanding(view["accounts"])
                        entry["settlement_status"] = (
                            "pending"
                            if any(
                                a["pending_orders"] or a["open_lots"] or a["pending_dividends"]
                                for a in entry["accounts"].values()
                            )
                            else "clear"
                        )
                        liquidation = {}
                        binding = None
                        if reserved is None:
                            entry["state"] = "unknown"
                            entry["errors"].append("main account reservation: " + reserve_error)
                        else:
                            try:
                                binding = guard.control.verify_controlled_binding(
                                    session, path, carrier_id, reserved_account=reserved, db=db
                                )
                                if (
                                    binding["binding"]["sha256"]
                                    != g["identity"]["carrier_binding_sha256"]
                                ):
                                    raise ValueError("fixed carrier binding mismatch")
                                entry["binding_status"] = binding["status"]
                            except (
                                OSError,
                                sqlite3.Error,
                                KeyError,
                                TypeError,
                                ValueError,
                                RuntimeError,
                            ) as exc:
                                binding = None
                                entry["state"] = "unknown"
                                entry["errors"].append(
                                    f"controlled binding: {type(exc).__name__}: {exc}"
                                )
                        if any(
                            order.get("prediction_id") is None
                            for state in view["accounts"].values()
                            for order in state["orders"]
                        ):
                            if binding is None:
                                raise ValueError("liquidation binding unavailable")
                            liquidation = paired_cases._liquidation_proofs(
                                session, db, view, binding["protocol"], binding, now, check_root
                            )
                            if any(
                                item["kind"] != "liquidation_v2" for item in liquidation.values()
                            ):
                                raise ValueError("v2 liquidation proof unavailable")
                        if event is not None:
                            entry["activity"] = _activity(
                                db,
                                view,
                                g,
                                event["record_id"],
                                actions,
                                skips,
                                now,
                                liquidation=liquidation,
                                ledger=session.ledger,
                            )
                        check_pair()
                except (
                    OSError,
                    sqlite3.Error,
                    KeyError,
                    TypeError,
                    ValueError,
                    RuntimeError,
                ) as exc:
                    entry["state"] = "unknown"
                    entry["errors"].append(f"{type(exc).__name__}: {exc}")
                output["carriers"].append(entry)
            try:
                if guard._claims(session.ledger, _instant(session.clock())) != claims or _records(
                    session.ledger, _instant(session.clock())
                ) != (policies, actions, skips):
                    raise ValueError("fixed records changed during discovery")
            except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, RuntimeError) as exc:
                output.update(
                    registry_status="unknown", registry_error=f"{type(exc).__name__}: {exc}"
                )
                for item in output["carriers"]:
                    item["state"] = "unknown"
                    item["errors"].append("fixed records changed during discovery")
            check_root()
            return output
        finally:
            if reserved is not None:
                reservation.__exit__(None, None, None)
