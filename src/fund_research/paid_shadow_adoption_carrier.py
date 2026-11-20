# 功能概述：为已固定的采用研究计划创建独立配对模拟账户，并绑定实际账户身份。
# 主要职责：initialize 创建独立 SQLite 并事前登记绑定；read_carrier 重验计划、路径和账户身份。
# 代码库关系：复用 adoption_carrier_plan、provisional_paired_store 与 local_event_proofs。
# 输入输出与副作用：仅在 paid-adoption-paired 目录创建模拟账户和本地证明；不提交订单。
# 中断、逾期、非协作写入和独立时钟状态按结果保留。

import hashlib
import sqlite3
from pathlib import Path

from . import local_event_proofs as proofs
from . import paid_shadow_adoption_carrier_plan as plans
from . import paired_portfolio_protocol as directories
from . import paired_store
from . import provisional_paired_store as paired
from .paper import _instant

_EVENTS = (
    "paid_adoption_carrier_bindings",
    "paid_adoption_carrier_binding_observations",
    "paid_adoption_carrier_binding_finals",
)
_UNCERTAIN = set()


def _source():
    root = Path(__file__).parent
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in (
            "paid_shadow_adoption_carrier.py",
            "paid_shadow_adoption_carrier_plan.py",
            "paid_shadow_adoption_executor.py",
            "paid_shadow_adoption_transaction.py",
            "paid_shadow_adoption_action.py",
            "paid_shadow_adoption_intent.py",
            "paid_shadow_adoption_fallback.py",
            "paid_shadow_adoption_scope.py",
            "paid_shadow_adoption_cycle.py",
            "paid_shadow_adoption_runner.py",
            "paid_shadow_adoption_prepare.py",
            "paid_shadow_research_workflow.py",
            "provisional_paired_daily.py",
            "provisional_paired_refresh.py",
            "provisional_paired_store.py",
            "paired_store.py",
            "paper.py",
            "local_event_proofs.py",
        )
    }


def _result(status, **values):
    return {
        "status": status,
        **values,
        "scope": "independent_paired_simulation",
        "order_authorized": False,
        "main_strategy_authorized": False,
        "independent_time_authentication": "unknown",
        "noncooperative_write_authentication": "unknown",
        "loaded_runtime_equivalence": "unknown",
    }


def _path(session, plan_id, *, create=False):
    if (
        not isinstance(plan_id, str)
        or len(plan_id) != 64
        or any(c not in "0123456789abcdef" for c in plan_id)
    ):
        raise ValueError("invalid carrier plan identity")
    root = Path(session.root).resolve(strict=True)
    folder = root / "paid-adoption-paired"
    if folder.is_symlink():
        raise ValueError("paired directory is a symlink")
    if create:
        folder.mkdir(exist_ok=True)
    if not folder.is_dir() or folder.resolve(strict=True).parent != root:
        raise ValueError("paired directory unavailable")
    path = folder / f"{plan_id}.sqlite3"
    if path.is_symlink():
        raise ValueError("paired account is a symlink")
    return path


def _plan_sync(session, event, now):
    events, _, finals = proofs._records(session.ledger, now, *plans._EVENTS)
    if events.get(event["event_id"]) != event or event["event_id"] not in finals:
        raise ValueError("carrier_plan_observation_unavailable")
    sync = [
        row
        for row in session.ledger._read(plans._EVENTS[2] + "_sync_observations")
        if row["event_id"] == event["event_id"]
    ]
    if len(sync) != 1:
        raise ValueError("carrier_plan_sync_unavailable")
    return sync[0]


def _inspect(session, path, plan_event, *, pristine=False):
    carrier = plan_event["identity"]["dependencies"]["carrier"]
    expected = paired._identity(carrier["protocol"], carrier["event_id"], carrier["event_sha256"])
    store = paired.inspect(path, clock=session.clock)
    if store["identity"] != expected or store["timing_status"] != "before_start":
        raise ValueError("paired_account_identity_unavailable")
    if pristine:
        states = {state["account_id"]: state for state in paired_store._states(expected)}
        if store["accounts"] != states:
            raise ValueError("paired_account_not_pristine")
        with sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True) as db:
            if (
                db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
                or db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0]
            ):
                raise ValueError("paired_account_not_pristine")
    stat = path.stat()
    return {
        "store_identity_sha256": store["identity_sha256"],
        "initialization_id": store["initialization_id"],
        "started_at": store["started_at"],
        "observation": store["observation"],
        "device": stat.st_dev,
        "inode": stat.st_ino,
    }


def read_carrier(session, binding_id):
    """重验已绑定配对账户；账户后续正常交易不改变初始化身份。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, observations, finals = proofs._records(session.ledger, now, *_EVENTS)
            found = [row for row in events.values() if row["record_id"] == binding_id]
            if not found:
                return _result("waiting", reason="carrier_binding_unavailable")
            if len(found) != 1:
                raise ValueError("carrier_binding_ambiguous")
            event = found[0]
            identity = event["identity"]
            key = (str(session.ledger.root.resolve()), identity["plan_id"])
            if (
                key in _UNCERTAIN
                or event["event_id"] not in observations
                or event["event_id"] not in finals
            ):
                raise ValueError("carrier_binding_incomplete")
            plan = plans.read_plan(session, identity["plan_id"])
            if (
                plan.get("status") != "locally_recorded"
                or plan["event"]["event_sha256"] != identity["plan_event_sha256"]
                or identity["source_hashes"] != _source()
            ):
                raise ValueError("carrier_binding_dependency_changed")
            plan_event = plan["event"]
            start = _instant(plan_event["identity"]["decision"]["deadline"])
            plan_sync = _plan_sync(session, plan_event, now)
            path = _path(session, identity["plan_id"])
            actual = _inspect(session, path, plan_event)
            if (
                identity["policy_id"] != identity["plan_id"]
                or identity["fund_code"] != "all"
                or _instant(identity["target_date"]) != start
                or _instant(identity["decision"]["deadline"]) != start
                or actual != identity["store"]
                or not _instant(plan_sync["observed_at"]) < _instant(actual["started_at"])
                or _instant(actual["observation"]["observed_at"]) >= start
                or _instant(actual["observation"]["observed_at"])
                > _instant(identity["decision"]["observed_at"])
            ):
                raise ValueError("carrier_binding_identity_or_time_invalid")
            check()
            return _result(
                "locally_recorded",
                binding_id=binding_id,
                event=event,
                account_path=str(path),
                carrier_identity_sha256=actual["store_identity_sha256"],
                archives_by_action=plan_event["identity"]["archives_by_action"],
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return _result(
            "unknown",
            reason="carrier_binding_read_unavailable",
            detail=f"{type(exc).__name__}: {exc}",
        )


def read_carrier_for_settlement(session, binding_id):
    """复核历史账户绑定，供已有模拟订单结算使用。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, observations, finals = proofs._records(session.ledger, now, *_EVENTS)
            matches = [row for row in events.values() if row["record_id"] == binding_id]
            if len(matches) != 1:
                raise ValueError("carrier_binding_unavailable")
            event = matches[0]
            identity = event["identity"]
            if (
                (str(session.ledger.root.resolve()), identity["plan_id"]) in _UNCERTAIN
                or event["event_id"] not in observations
                or event["event_id"] not in finals
            ):
                raise ValueError("carrier_binding_incomplete")
            plan_events, plan_observations, plan_finals = proofs._records(
                session.ledger, now, *plans._EVENTS
            )
            matching_plans = [
                row for row in plan_events.values() if row["record_id"] == identity["plan_id"]
            ]
            if len(matching_plans) != 1:
                raise ValueError("carrier_plan_unavailable")
            plan = matching_plans[0]
            plan_identity = plan["identity"]
            if (
                plan["event_id"] not in plan_observations
                or plan["event_id"] not in plan_finals
                or (str(session.ledger.root.resolve()), plan_identity["carrier_id"])
                in plans._UNCERTAIN
                or plan["event_sha256"] != identity["plan_event_sha256"]
                or plan_identity["policy_id"] != plan_identity["carrier_id"]
                or plan_identity["fund_code"] != "all"
                or identity["policy_id"] != identity["plan_id"]
                or identity["fund_code"] != "all"
            ):
                raise ValueError("carrier_plan_proof_invalid")
            start = _instant(plan_identity["dependencies"]["carrier"]["protocol"]["start_at"])
            plan_sync = _plan_sync(session, plan, now)
            path = _path(session, identity["plan_id"])
            actual = _inspect(session, path, plan)
            if (
                actual != identity["store"]
                or _instant(identity["target_date"]) != start
                or _instant(identity["decision"]["deadline"]) != start
                or _instant(plan_identity["target_date"]) != start
                or _instant(plan_identity["decision"]["deadline"]) != start
                or _instant(plan_identity["decision"]["observed_at"])
                <= _instant(plan_identity["dependencies"]["observed_through"])
                or not _instant(plan_sync["observed_at"]) < _instant(actual["started_at"])
                or _instant(actual["observation"]["observed_at"]) >= start
                or _instant(actual["observation"]["observed_at"])
                > _instant(identity["decision"]["observed_at"])
            ):
                raise ValueError("carrier_binding_identity_or_time_invalid")
            check()
            return _result(
                "locally_recorded",
                binding_id=binding_id,
                event=event,
                account_path=str(path),
                carrier_identity_sha256=actual["store_identity_sha256"],
                carrier_protocol_id=plan_identity["carrier_id"],
                current_source_status="not_revalidated_for_settlement",
                research_archive_proofs="not_revalidated_for_settlement",
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return _result(
            "unknown",
            reason="carrier_settlement_binding_unavailable",
            detail=f"{type(exc).__name__}: {exc}",
        )


def initialize(session, plan_id):
    """在计划截止前建立独立账户并登记其实际观察；同一绑定幂等复用。"""
    try:
        with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
            now = _instant(session.clock())
            events, _, _ = proofs._records(session.ledger, now, *_EVENTS)
            matches = [row for row in events.values() if row["identity"]["plan_id"] == plan_id]
            if len(matches) > 1:
                raise ValueError("carrier_binding_ambiguous")
            if matches:
                return read_carrier(session, matches[0]["record_id"])
            plan = plans.read_plan(session, plan_id)
            if plan.get("status") != "locally_recorded":
                return _result("unknown", reason="carrier_plan_unavailable")
            event = plan["event"]
            start = _instant(event["identity"]["decision"]["deadline"])
            if now >= start:
                return _result("waiting", reason="carrier_window_started")
            plan_sync = _plan_sync(session, event, now)
            if now <= _instant(plan_sync["observed_at"]):
                return _result("waiting", reason="carrier_plan_not_yet_observed")
            path = _path(session, plan_id, create=True)
            carrier = event["identity"]["dependencies"]["carrier"]
            paired.initialize(
                path,
                protocol=carrier["protocol"],
                protocol_event_id=carrier["event_id"],
                protocol_event_sha256=carrier["event_sha256"],
                clock=session.clock,
            )
            store = _inspect(session, path, event, pristine=True)
            if _instant(store["started_at"]) <= _instant(plan_sync["observed_at"]):
                raise ValueError("paired_account_predates_plan")
            now = _instant(session.clock())
            if now >= start:
                return _result("unknown", reason="carrier_binding_deadline_passed")
            if now < _instant(store["observation"]["observed_at"]):
                raise ValueError("carrier_binding_clock_moved_backwards")
            source = _source()
            identity = {
                "policy_id": plan_id,
                "plan_id": plan_id,
                "fund_code": "all",
                "target_date": start.isoformat(),
                "decision": {"observed_at": now.isoformat(), "deadline": start.isoformat()},
                "plan_event_sha256": event["event_sha256"],
                "store": store,
                "source_hashes": source,
            }

            def validate():
                check()
                current = plans.read_plan(session, plan_id)
                if (
                    current.get("status") != "locally_recorded"
                    or current["event"] != event
                    or _source() != source
                    or _inspect(session, path, event, pristine=True) != store
                ):
                    raise ValueError("carrier_binding_dependency_changed")

            key = (str(session.ledger.root.resolve()), plan_id)
            _UNCERTAIN.add(key)
            saved = proofs._save(session, *_EVENTS, identity, start, check, validate)
            if saved["status"] != "observed":
                return _result("unknown", reason="carrier_binding_write_incomplete")
            _UNCERTAIN.discard(key)
            return _result(
                "locally_recorded",
                binding_id=saved["event"]["record_id"],
                event=saved["event"],
                account_path=str(path),
                carrier_identity_sha256=store["store_identity_sha256"],
                archives_by_action=event["identity"]["archives_by_action"],
            )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        ArithmeticError,
        sqlite3.Error,
    ) as exc:
        return _result(
            "unknown",
            reason="carrier_initialization_unavailable",
            detail=f"{type(exc).__name__}: {exc}",
        )
