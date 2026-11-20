"""固定期限配对策略的载体隔离栏。

claim_fixed_carrier 在策略窗口前校验空的受控双账户并持久化 pending 身份；
activate_fixed_carrier 核验同策略的账本最终观察后推进 active。均采用周期、
账本、主账户、配对库的锁顺序，并在单一 SQLite 写事务内保护数据库身份。
require_legacy_carrier 供旧 paired daily 入口在同一事务内检查 guard 及固定
策略事件；存在任一隔离痕迹或损坏证据时拒绝旧写入。旧账本与账户保持原样。
中断、超期或身份冲突保留已提交的 pending，不能自动释放。持久化、独立时钟
及绕过协作锁的写入仍属未知；本模块不提交任何建议或订单。
"""

import ast
import hashlib
import json
import platform
import sqlite3
from decimal import Decimal
from importlib import metadata
from pathlib import Path

from . import fixed_horizon_paired_policy as mapping
from . import paired_portfolio_protocol as directories
from . import provisional_paired_control as control
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from . import trusted_model_bytes
from .paper import _instant

_TABLE = "fixed_horizon_paired_guard"
_SCHEMA = "fixed_horizon_paired_guard_v1"
_CLAIMS = "fixed_horizon_paired_guard_claims"
_ACTIVATIONS = "fixed_horizon_paired_guard_observations"
_REJECTIONS = "fixed_horizon_paired_guard_uncertainties"

_EXECUTOR_MODULES = (
    "fixed_horizon_paired_executor.py",
    "fixed_horizon_paired_guard.py",
    "fixed_horizon_paired_evidence.py",
    "fixed_horizon_paired_policy.py",
    "fixed_horizon_paired_skip.py",
    "fixed_horizon_paired_cases.py",
    "fixed_horizon_paired_auto_plan.py",
    "generic_paired_carrier_policy.py",
    "generic_paired_carrier_registry.py",
    "forward_cycle_registry.py",
    "provisional_paired_daily.py",
    "provisional_paired_store.py",
    "provisional_paired_control.py",
    "paired_action_rules.py",
    "main_strategy_sizing_v2.py",
    "paired_cash_conservation.py",
    "paper.py",
    "ledger.py",
    "local_event_proofs.py",
    "ledger_net_audit.py",
    "lot_feedback.py",
    "trade_success.py",
    "provisional_paired_cases.py",
    "provisional_liquidation_terms.py",
    "provisional_paired_lot_liquidation.py",
    "provisional_paired_live_evaluation.py",
    "provisional_paired_refresh.py",
    "trusted_model_bytes.py",
    "versioned_nav_store.py",
    "shadow_counterfactual_evaluation_signal.py",
    "shadow_counterfactual_model_load.py",
    "shadow_counterfactual_model_registry.py",
)


def _current_executor_identity():
    root = Path(__file__).resolve().parent
    modules = {}
    for name in _EXECUTOR_MODULES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("fixed executor identity unavailable")
        content = path.read_bytes()
        if name == "fixed_horizon_paired_executor.py":
            try:
                tree = ast.parse(content, filename=name)
            except (SyntaxError, ValueError) as exc:
                raise ValueError("fixed executor identity unavailable") from exc
            ready = any(
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "EXECUTOR_IMPLEMENTATION_READY"
                    for target in node.targets
                )
                and isinstance(node.value, ast.Constant)
                and node.value.value is True
                for node in tree.body
            )
            entry = any(
                isinstance(node, ast.FunctionDef) and node.name == "apply_fixed_action"
                for node in tree.body
            )
            if not ready or not entry:
                raise ValueError("fixed executor identity unavailable")
        modules[name] = hashlib.sha256(content).hexdigest()
    return {
        "schema": "fixed_horizon_paired_executor_v1",
        "modules": modules,
        "runtime": {
            "python_implementation": platform.python_implementation(),
            "python_version": platform.python_version(),
            "sqlite_version": sqlite3.sqlite_version,
            "distributions": {
                name: metadata.version(name)
                for name in ("pydantic", "exchange-calendars", "pandas", "numpy")
            },
        },
    }


try:
    _LOADED_EXECUTOR_IDENTITY = _current_executor_identity()
except (OSError, ValueError, metadata.PackageNotFoundError):
    _LOADED_EXECUTOR_IDENTITY = None


def executor_identity():
    """读取并核对执行器真实源码与运行版本；变化或缺失时拒绝。"""
    try:
        current = _current_executor_identity()
    except (OSError, ValueError, metadata.PackageNotFoundError) as exc:
        raise ValueError("fixed executor identity unavailable") from exc
    if _LOADED_EXECUTOR_IDENTITY is None or current != _LOADED_EXECUTOR_IDENTITY:
        raise ValueError("fixed executor identity unavailable")
    return json.loads(json.dumps(current))


def _require_executor(identity):
    if identity != executor_identity():
        raise ValueError("fixed executor identity changed")


def _claims(ledger, now):
    claims = {}
    for event in ledger._read(_CLAIMS):
        try:
            identity = event["identity"]
            policy = mapping.FixedHorizonPairedPolicy.model_validate(identity["policy"])
            carrier_id = identity["carrier_protocol_id"]
            if (
                set(event) != {"schema", "claim_id", "identity", "recorded_at", "event_sha256"}
                or event["schema"] != _SCHEMA
                or event["claim_id"] != directories._digest(identity)
                or event["event_sha256"]
                != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
                or carrier_id in claims
                or not _instant(policy.frozen_at)
                <= _instant(event["recorded_at"])
                < _instant(policy.start_at)
                or _instant(event["recorded_at"]) > now
            ):
                raise ValueError("claim proof invalid")
            claims[carrier_id] = event
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("fixed carrier claim invalid") from exc
    return claims


def _claim_matches(guard, claim):
    if (
        guard is None
        or claim is None
        or guard["identity"] != claim["identity"]
        or guard["claim_id"] != claim["claim_id"]
        or guard["claim_event_sha256"] != claim["event_sha256"]
        or guard["claimed_at"] != claim["recorded_at"]
    ):
        raise ValueError("fixed carrier claim and database guard differ")


def _activation(ledger, guard, now):
    found = None
    for item in ledger._read(_ACTIVATIONS):
        try:
            if (
                set(item) != {"claim_id", "guard_sha256", "observed_at", "observation_sha256"}
                or item["observation_sha256"]
                != directories._digest({k: v for k, v in item.items() if k != "observation_sha256"})
                or _instant(item["observed_at"]) > now
            ):
                raise ValueError("guard observation invalid")
            if item["claim_id"] == guard["claim_id"]:
                if found is not None or item["guard_sha256"] != guard["guard_sha256"]:
                    raise ValueError("guard observation conflict")
                if (
                    not _instant(guard["activated_at"])
                    <= _instant(item["observed_at"])
                    < _instant(guard["identity"]["policy"]["start_at"])
                ):
                    raise ValueError("guard observation outside window")
                found = item
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("fixed carrier activation observation invalid") from exc
    for item in ledger._read(_REJECTIONS):
        if (
            set(item) != {"claim_id", "recorded_at", "reason", "sha256"}
            or item["sha256"]
            != directories._digest({k: v for k, v in item.items() if k != "sha256"})
            or _instant(item["recorded_at"]) > now
        ):
            raise ValueError("fixed carrier uncertainty invalid")
        if item["claim_id"] == guard["claim_id"]:
            found = None
    return found


def _reject_activation(session, guard, reason, check):
    item = {
        "claim_id": guard["claim_id"],
        "recorded_at": _instant(session.clock()).isoformat(),
        "reason": reason,
    }
    item["sha256"] = directories._digest(item)
    session.ledger._append(_REJECTIONS, item)
    control._sync(session.ledger, _REJECTIONS, check)


def _schema(db):
    row = db.execute("SELECT type FROM sqlite_master WHERE name=?", (_TABLE,)).fetchone()
    if row is None:
        return False
    columns = db.execute(f"PRAGMA table_info({_TABLE})").fetchall()
    if (
        row[0] != "table"
        or [(v[1], v[2], v[5]) for v in columns]
        != [("singleton", "INTEGER", 1), ("payload", "TEXT", 0)]
        or db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (_TABLE,)
        ).fetchone()
    ):
        raise ValueError("fixed carrier guard schema invalid")
    return True


def _read(db, now):
    if not db.in_transaction:
        raise ValueError("fixed carrier guard requires an active transaction")
    if not _schema(db):
        return None
    rows = db.execute(f"SELECT singleton, payload FROM {_TABLE}").fetchall()
    if len(rows) != 1 or rows[0][0] != 1:
        raise ValueError("fixed carrier guard record missing or ambiguous")
    try:
        guard = paired._read_json(rows[0][1])
        fields = {
            "schema",
            "claim_id",
            "claim_event_sha256",
            "identity",
            "state",
            "claimed_at",
            "activated_at",
            "policy_record_id",
            "policy_event_sha256",
            "policy_final_sha256",
            "guard_sha256",
        }
        identity = guard["identity"]
        policy = mapping.FixedHorizonPairedPolicy.model_validate(identity["policy"])
        if (
            set(guard) != fields
            or set(identity)
            != {
                "carrier_protocol_id",
                "carrier_binding_sha256",
                "store_sha256",
                "policy",
                "policy_sha256",
                "executor_identity",
            }
            or guard["schema"] != _SCHEMA
            or identity["policy_sha256"] != directories._digest(policy.model_dump(mode="json"))
            or guard["guard_sha256"]
            != directories._digest({k: v for k, v in guard.items() if k != "guard_sha256"})
            or guard["state"] not in {"pending", "active"}
            or not _instant(policy.frozen_at)
            <= _instant(guard["claimed_at"])
            < _instant(policy.start_at)
            or _instant(guard["claimed_at"]) > now
        ):
            raise ValueError("invalid guard fields")
        refs = (
            guard["policy_record_id"],
            guard["policy_event_sha256"],
            guard["policy_final_sha256"],
        )
        if guard["state"] == "pending":
            if guard["activated_at"] is not None or any(x is not None for x in refs):
                raise ValueError("invalid pending guard")
        elif (
            any(
                not isinstance(x, str)
                or len(x) != 64
                or any(c not in "0123456789abcdef" for c in x)
                for x in refs
            )
            or not _instant(guard["claimed_at"])
            <= _instant(guard["activated_at"])
            < _instant(policy.start_at)
            or _instant(guard["activated_at"]) > now
        ):
            raise ValueError("invalid active guard")
        return guard
    except (KeyError, TypeError, ValueError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("fixed carrier guard record invalid") from exc


def _fixed_records(session, now):
    # 延迟导入避免 daily -> guard -> evidence -> daily 的模块初始化环。
    from . import fixed_horizon_paired_evidence as evidence

    return evidence._records(
        session.ledger,
        now,
        evidence._POLICIES,
        evidence._POLICY_OBSERVATIONS,
        evidence._POLICY_FINALS,
    )


def require_legacy_carrier(session, db, protocol_id):
    """在旧执行器的持锁事务内拒绝固定策略 guard 或账本残留。"""
    from . import fixed_horizon_paired_auto_plan as automatic

    now = _instant(session.clock())
    guard = _read(db, now)
    claims = _claims(session.ledger, now)
    events, _, _ = _fixed_records(session, now)
    if (
        guard is not None
        or protocol_id in claims
        or automatic.blocks_legacy(session, protocol_id, now)
        or any(item["identity"]["carrier_protocol_id"] == protocol_id for item in events.values())
    ):
        raise ValueError("fixed-horizon carrier blocks legacy paired decisions")


def _scope(policy, carrier):
    if (
        carrier["nav_method_id"] != policy.nav_method_id
        or carrier["buy_threshold"] != policy.buy_threshold
        or carrier["sell_threshold"] != policy.sell_threshold
        or carrier["funds"] != policy.model_dump(mode="json")["funds"]
        or _instant(carrier["start_at"]) > _instant(policy.start_at)
        or carrier["end_date"] != policy.end_date.isoformat()
    ):
        raise ValueError("fixed carrier policy scope mismatch")


def _empty(session, db, view, carrier_id):
    from . import provisional_paired_daily as daily

    events, _ = daily._read_events(session.ledger, _instant(session.clock()))
    if any(row["identity"]["protocol_id"] == carrier_id for row in events.values()):
        raise ValueError("legacy paired decision already exists")
    if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]:
        raise ValueError("paired requests already exist")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (daily._TABLE,)
    ).fetchone():
        if db.execute(f"SELECT 1 FROM {daily._TABLE} LIMIT 1").fetchone():
            raise ValueError("paired results already exist")
    for state in view["accounts"].values():
        if (
            state["orders"]
            or state["lots"]
            or state.get("advices")
            or state.get("cash_dividends")
            or Decimal(str(state["cash"])) != Decimal(str(state["initial_cash"]))
            or Decimal(str(state["fees_paid"])) != 0
        ):
            raise ValueError("fixed carrier account is not empty")


def _binding(session, path, protocol_id, reserved, db, view, policy):
    bound = control.verify_controlled_binding(
        session, path, protocol_id, reserved_account=reserved, db=db
    )
    if bound["status"] != "ready":
        raise ValueError("fixed carrier control unavailable")
    _scope(policy, bound["protocol"]["protocol"])
    return bound


def _identity(policy, protocol_id, bound, view, executor_identity):
    content = policy.model_dump(mode="json")
    return {
        "carrier_protocol_id": protocol_id,
        "carrier_binding_sha256": bound["binding"]["sha256"],
        "store_sha256": view["identity_sha256"],
        "policy": content,
        "policy_sha256": directories._digest(content),
        "executor_identity": executor_identity,
    }


def _write(db, guard):
    guard["guard_sha256"] = directories._digest(
        {k: v for k, v in guard.items() if k != "guard_sha256"}
    )
    db.execute(
        f"INSERT OR REPLACE INTO {_TABLE} VALUES (1, ?)",
        (json.dumps(guard, sort_keys=True, ensure_ascii=False, allow_nan=False),),
    )


def claim_fixed_carrier(session, paired_path, *, carrier_protocol_id, policy, executor_identity):
    """事前持久占用空载体；相同身份重试读取既有 pending/active。"""
    from . import provisional_paired_daily as daily

    policy = mapping.FixedHorizonPairedPolicy.model_validate(policy)
    _require_executor(executor_identity)
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        with (
            cases._reserve_account(session) as reserved,
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            now = _instant(session.clock())
            guard = _read(db, now)
            claims = _claims(session.ledger, now)
            bound = _binding(session, paired_path, carrier_protocol_id, reserved, db, view, policy)
            identity = _identity(policy, carrier_protocol_id, bound, view, executor_identity)
            if guard is not None:
                _claim_matches(guard, claims.get(carrier_protocol_id))
                if guard["identity"] != identity:
                    raise ValueError("fixed carrier already claimed by a different policy")
                return {
                    "status": guard["state"],
                    "guard": guard,
                    "created": False,
                    "activation_available": now < _instant(policy.start_at),
                    "execution_authorized": False,
                }
            if carrier_protocol_id in claims:
                raise ValueError("fixed carrier claim exists without database guard")
            if session.settings.enabled is not True or not _instant(
                policy.frozen_at
            ) <= now < _instant(policy.start_at):
                raise ValueError("fixed carrier claim outside enabled window")
            events, _, _ = _fixed_records(session, now)
            if any(
                item["identity"]["carrier_protocol_id"] == carrier_protocol_id
                for item in events.values()
            ):
                raise ValueError("fixed policy exists without prior carrier claim")
            _empty(session, db, view, carrier_protocol_id)
            claim = {
                "schema": _SCHEMA,
                "claim_id": directories._digest(identity),
                "identity": identity,
                "recorded_at": now.isoformat(),
            }
            claim["event_sha256"] = directories._digest(claim)
            session.ledger._append(_CLAIMS, claim)
            control._sync(session.ledger, _CLAIMS, check)
            if _claims(session.ledger, _instant(session.clock())).get(carrier_protocol_id) != claim:
                raise ValueError("fixed carrier claim changed")
            db.execute(
                f"CREATE TABLE {_TABLE} (singleton INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
            )
            guard = {
                "schema": _SCHEMA,
                "claim_id": claim["claim_id"],
                "claim_event_sha256": claim["event_sha256"],
                "identity": identity,
                "state": "pending",
                "claimed_at": now.isoformat(),
                "activated_at": None,
                "policy_record_id": None,
                "policy_event_sha256": None,
                "policy_final_sha256": None,
            }
            _write(db, guard)
            _empty(session, db, view, carrier_protocol_id)
            _require_executor(executor_identity)
            if session.settings.enabled is not True or _instant(session.clock()) >= _instant(
                policy.start_at
            ):
                raise ValueError("fixed carrier claim crossed start")
            if (
                _binding(session, paired_path, carrier_protocol_id, reserved, db, view, policy)[
                    "binding"
                ]
                != bound["binding"]
            ):
                raise ValueError("fixed carrier binding changed")
            check_pair()
            check()
            db.commit()
            check_pair()
            paired._sync_file_and_directory(Path(paired_path))
            return {
                "status": "pending",
                "guard": guard,
                "created": True,
                "activation_available": _instant(session.clock()) < _instant(policy.start_at),
                "execution_authorized": False,
            }


def activate_fixed_carrier(session, paired_path, *, carrier_protocol_id, policy, executor_identity):
    """将同身份 pending 与事前固定策略最终观察绑定。"""
    from . import fixed_horizon_paired_evidence as evidence
    from . import provisional_paired_daily as daily

    policy = mapping.FixedHorizonPairedPolicy.model_validate(policy)
    _require_executor(executor_identity)
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        current_binding = evidence._fixed_binding(session, policy, _instant(session.clock()), check)
        model = evidence._model_event(session, current_binding, _instant(session.clock()))
        with (
            evidence._reserve(session, model) as (reserved, check_training),
            daily._paired_database(paired_path, session.clock) as (db, view, check_pair),
        ):
            now = _instant(session.clock())
            guard = _read(db, now)
            claims = _claims(session.ledger, now)
            _claim_matches(guard, claims.get(carrier_protocol_id))
            bound = _binding(session, paired_path, carrier_protocol_id, reserved, db, view, policy)
            if guard is None or guard["identity"] != _identity(
                policy, carrier_protocol_id, bound, view, executor_identity
            ):
                raise ValueError("fixed carrier claim unavailable or mismatched")
            if guard["state"] == "pending" and (
                session.settings.enabled is not True or now >= _instant(policy.start_at)
            ):
                raise ValueError("fixed carrier activation outside enabled window")
            _empty(session, db, view, carrier_protocol_id)
            events, observations, finals = _fixed_records(session, now)
            matches = [
                event
                for event in events.values()
                if event["identity"]["carrier_protocol_id"] == carrier_protocol_id
            ]
            if len(matches) != 1:
                raise ValueError("fixed policy event unavailable or ambiguous")
            event = matches[0]
            obs, final = observations.get(event["event_id"]), finals.get(event["event_id"])
            identity = event["identity"]
            syncs = [
                item
                for item in session.ledger._read(evidence._POLICY_FINALS + "_sync_observations")
                if item["event_id"] == event["event_id"]
            ]
            if (
                obs is None
                or final is None
                or identity["policy"] != policy.model_dump(mode="json")
                or identity["carrier_binding_sha256"] != guard["identity"]["carrier_binding_sha256"]
                or identity["carrier_store_sha256"] != guard["identity"]["store_sha256"]
                or _instant(event["recorded_at"]) < _instant(guard["claimed_at"])
                or _instant(final["observed_at"]) >= now
                or len(syncs) != 1
                or _instant(syncs[0]["observed_at"]) >= now
                or identity["source_identity"] != evidence._LOADED_SOURCE
                or identity.get("executor_identity") != executor_identity
                or evidence._source_identity() != evidence._LOADED_SOURCE
            ):
                raise ValueError("fixed policy observation unavailable or mismatched")
            if guard["state"] == "active":
                if (
                    guard["policy_record_id"] != event["record_id"]
                    or guard["policy_event_sha256"] != event["event_sha256"]
                    or guard["policy_final_sha256"] != final["final_sha256"]
                ):
                    raise ValueError("active fixed carrier policy proof changed")
                observed = _activation(session.ledger, guard, now)
                return {
                    "status": "active" if observed else "unknown",
                    "guard": guard,
                    "activation_observation": observed,
                    "created": False,
                    "execution_authorized": False,
                }

            def validate_dependencies():
                _require_executor(executor_identity)
                check_training()
                current = evidence._fixed_binding(session, policy, _instant(session.clock()), check)
                if current != identity["evaluation"]:
                    raise ValueError("fixed carrier evaluation changed")
                evidence._model_event(session, current, _instant(session.clock()))
                trusted_model_bytes.read_bytes(
                    session.root / "shadow-counterfactual-models", policy.model_sha256
                )
                carrier = evidence._carrier(
                    session, paired_path, carrier_protocol_id, reserved, db, view, policy
                )
                if carrier["fixed_liquidation"] != identity["liquidation"]:
                    raise ValueError("fixed carrier liquidation terms changed")

            validate_dependencies()
            for name in (
                evidence._POLICIES,
                evidence._POLICY_OBSERVATIONS,
                evidence._POLICY_FINALS,
                evidence._POLICY_FINALS + "_sync_observations",
                evidence._POLICY_FINALS + "_uncertainties",
            ):
                if (session.ledger.root / f"{name}.jsonl").exists():
                    control._sync(session.ledger, name, check)
            completed = _instant(session.clock())
            if not now <= completed < _instant(policy.start_at):
                raise ValueError("fixed carrier activation crossed start")
            updated = {
                **guard,
                "state": "active",
                "activated_at": completed.isoformat(),
                "policy_record_id": event["record_id"],
                "policy_event_sha256": event["event_sha256"],
                "policy_final_sha256": final["final_sha256"],
            }
            _write(db, updated)
            if _fixed_records(session, _instant(session.clock())) != (events, observations, finals):
                raise ValueError("fixed policy proof changed during activation")
            validate_dependencies()
            _empty(session, db, view, carrier_protocol_id)
            if session.settings.enabled is not True or _instant(session.clock()) >= _instant(
                policy.start_at
            ):
                raise ValueError("fixed carrier activation crossed start")
            if (
                _binding(session, paired_path, carrier_protocol_id, reserved, db, view, policy)[
                    "binding"
                ]
                != bound["binding"]
            ):
                raise ValueError("fixed carrier binding changed")
            check_pair()
            check()
            db.commit()
            check_pair()
            paired._sync_file_and_directory(Path(paired_path))
            db.execute("BEGIN IMMEDIATE")
            if _read(db, _instant(session.clock())) != updated:
                raise ValueError("fixed carrier guard changed after commit")
            if _fixed_records(session, _instant(session.clock())) != (events, observations, finals):
                raise ValueError("fixed policy proof changed after commit")
            validate_dependencies()
            if (
                _binding(session, paired_path, carrier_protocol_id, reserved, db, view, policy)[
                    "binding"
                ]
                != bound["binding"]
            ):
                raise ValueError("fixed carrier binding changed after commit")
            check_pair()
            check()
            db.rollback()
            observed_at = _instant(session.clock())
            if not completed <= observed_at < _instant(policy.start_at):
                return {
                    "status": "unknown",
                    "guard": updated,
                    "activation_observation": None,
                    "created": True,
                    "execution_authorized": False,
                }
            observation = {
                "claim_id": updated["claim_id"],
                "guard_sha256": updated["guard_sha256"],
                "observed_at": observed_at.isoformat(),
            }
            observation["observation_sha256"] = directories._digest(observation)
            session.ledger._append(_ACTIVATIONS, observation)
            try:
                control._sync(session.ledger, _ACTIVATIONS, check)
            except (OSError, ValueError, RuntimeError):
                _reject_activation(session, updated, "observation_sync_failed", check)
                raise
            if not observed_at <= _instant(session.clock()) < _instant(policy.start_at):
                _reject_activation(session, updated, "observation_sync_crossed_start", check)
                return {
                    "status": "unknown",
                    "guard": updated,
                    "activation_observation": None,
                    "created": True,
                    "execution_authorized": False,
                }
            return {
                "status": "active",
                "guard": updated,
                "activation_observation": observation,
                "created": True,
                "execution_authorized": False,
                "independent_time_authentication": "unknown",
                "observation_durability_authentication": "unknown",
            }
