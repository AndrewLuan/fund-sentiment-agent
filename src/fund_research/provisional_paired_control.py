"""登记暂定比较协议并在固定位置初始化隔离的双账户。

initialize_comparison 使用 LiveSession 的周期锁和 Ledger 锁协调既有的
provisional_comparison_registry 与 provisional_paired_store。首次使用协议时，
它先检查目标库不存在，再追加初始化计划及实际写后观察，随后创建双账户，核对
协议、配置、模型和账户身份，并在两个账户仍为初始状态时写入绑定事件。
相同请求复用既有计划、观察、库与绑定；中断后的时间取实际恢复时钟。来源和独立
时间保持未知，结果仅表示受控本机模拟；既有 caller-declared 库不会被事后追认。
verify_controlled_binding 供逐日入口在已持有相同锁及账户 SQLite 写事务时重验
协议、事前计划和实际库的绑定；返回状态区分及时与迟到的初始化，当前模型状态
单独返回，供动作入口在模型不可用时回退到既有 NAV 规则。

状态变更写入项目 Ledger 和 session.root/provisional-paired 下的独立 SQLite；
该入口不取行情、不提交订单、不修改主账户。周期和账本锁协调项目内调用者；
主账户及配对库的 SQLite 写保留锁覆盖最终复核和绑定，绕锁替换及整域回滚不认证。
"""

import os
import re
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from . import paired_portfolio_protocol as directories
from . import paired_store
from . import provisional_comparison_registry as registry
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from .paired_portfolio_protocol import _digest
from .paper import _instant

_PLANS = "provisional_paired_control_plans"
_OBSERVATIONS = "provisional_paired_control_observations"
_BINDINGS = "provisional_paired_control_bindings"
_SCHEMA = "provisional_paired_control_v1"
_HEX = re.compile(r"^[a-f0-9]{64}$")


def _sync(ledger, name, check):
    check()
    with (ledger.root / f"{name}.jsonl").open("rb") as stream:
        os.fsync(stream.fileno())
    directories._sync_ledger_directory(ledger)
    check()


def _records(ledger, now):
    """验证控制计划、写后观察及数据库绑定的唯一性和实际时间。"""
    plans, observations, bindings = {}, {}, {}
    event_ids = set()
    for row in ledger._read(_PLANS):
        try:
            identity = row["identity"]
            uuid.UUID(row["event_id"])
            if (
                set(row) != {"schema", "plan_id", "event_id", "identity", "recorded_at", "sha256"}
                or set(identity)
                != {"protocol_id", "protocol_event_id", "protocol_event_sha256", "relative_path"}
                or row["schema"] != _SCHEMA
                or _HEX.fullmatch(identity["protocol_id"]) is None
                or _HEX.fullmatch(identity["protocol_event_sha256"]) is None
                or identity["relative_path"]
                != f"provisional-paired/{identity['protocol_id']}.sqlite3"
                or row["plan_id"] != _digest(identity)
                or row["sha256"] != _digest({k: v for k, v in row.items() if k != "sha256"})
                or row["plan_id"] in plans
                or row["event_id"] in event_ids
                or _instant(row["recorded_at"]) > now
            ):
                raise ValueError("paired control plan invalid")
            uuid.UUID(identity["protocol_event_id"])
            plans[row["plan_id"]] = row
            event_ids.add(row["event_id"])
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid paired control plan") from exc
    for row in ledger._read(_OBSERVATIONS):
        try:
            plan = plans[row["plan_id"]]
            if (
                set(row) != {"plan_id", "event_id", "plan_sha256", "observed_at", "sha256"}
                or row["event_id"] != plan["event_id"]
                or row["plan_sha256"] != plan["sha256"]
                or row["sha256"] != _digest({k: v for k, v in row.items() if k != "sha256"})
                or row["plan_id"] in observations
                or not _instant(plan["recorded_at"]) <= _instant(row["observed_at"]) <= now
            ):
                raise ValueError("paired control observation invalid")
            observations[row["plan_id"]] = row
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid paired control observation") from exc
    for row in ledger._read(_BINDINGS):
        try:
            plan = plans[row["plan_id"]]
            observation = observations[row["plan_id"]]
            uuid.UUID(row["initialization_id"])
            if (
                set(row)
                != {
                    "plan_id",
                    "event_id",
                    "plan_sha256",
                    "observation_sha256",
                    "initialization_id",
                    "store_identity_sha256",
                    "store_device",
                    "store_inode",
                    "store_started_at",
                    "store_observed_at",
                    "recorded_at",
                    "sha256",
                }
                or row["event_id"] != plan["event_id"]
                or row["plan_sha256"] != plan["sha256"]
                or row["observation_sha256"] != observation["sha256"]
                or row["sha256"] != _digest({k: v for k, v in row.items() if k != "sha256"})
                or _HEX.fullmatch(row["store_identity_sha256"]) is None
                or type(row["store_device"]) is not int
                or type(row["store_inode"]) is not int
                or row["store_device"] < 0
                or row["store_inode"] <= 0
                or row["plan_id"] in bindings
                or not _instant(observation["observed_at"])
                <= _instant(row["store_started_at"])
                <= _instant(row["store_observed_at"])
                <= _instant(row["recorded_at"])
                <= now
            ):
                raise ValueError("paired control binding invalid")
            bindings[row["plan_id"]] = row
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid paired control binding") from exc
    return plans, observations, bindings


def _folder(session):
    """建立专用目录并验证它仍是 session.root 下的普通目录。"""
    root = Path(session.root).resolve(strict=True)
    path = root / "provisional-paired"
    if path.is_symlink():
        raise ValueError("paired control directory cannot be a symlink")
    path.mkdir(exist_ok=True)
    if not path.is_dir() or path.resolve(strict=True).parent != root:
        raise ValueError("paired control directory identity invalid")
    directories._sync_ledger_directory(SimpleNamespace(root=path))
    return path


def _registered(session, protocol_id, reserved, check):
    """在调用方持有账户锁时重验协议及其当前依赖。"""
    now = _instant(session.clock())
    events, observations = registry._records(session.ledger, now)
    event = events.get(protocol_id)
    from . import generic_paired_carrier_registry as generic

    generic_events, _, _ = generic._records(session.ledger, now)
    matching = [row for row in generic_events.values() if row["protocol_id"] == protocol_id]
    if event is not None and matching or len(matching) > 1:
        raise ValueError("paired protocol version identity ambiguous")
    if matching:
        return generic.read_carrier(session, protocol_id)
    if event is None:
        raise ValueError("registered comparison unavailable")
    registry._sync(session.ledger, registry._EVENTS, check)
    registry._verify_bound_records(session, event, now)
    receipt = observations.get(event["event_id"])
    if receipt is not None:
        registry._sync(session.ledger, registry._RECEIPTS, check)
    return registry._with_current_status(
        session, event, registry._result(event, receipt, created=False), reserved
    )


def _ready(protocol):
    generic = protocol["protocol"].get("schema_version") in {
        "generic_paired_carrier_v2",
        "generic_paired_carrier_v3",
    }
    return (
        protocol["timing_status"] == "before_start"
        and protocol["current_configuration_status"] == "matching"
        and protocol["current_source_status"] == "matching"
        and (
            protocol["current_model_status"] == "available"
            if not generic
            else protocol["current_model_status"] == "not_applicable"
            and protocol.get("preplan_status") == "verified"
            and protocol.get("current_method_status") == "matching"
            and protocol.get("status") == "ready"
        )
    )


def _binding_ready(protocol):
    """检查已建立账户的协议与配置；模型可用性由信号消费方单独处理。"""
    return (
        protocol["timing_status"] == "before_start"
        and protocol["current_configuration_status"] == "matching"
        and protocol["current_source_status"] == "matching"
        and (
            protocol["protocol"].get("schema_version")
            not in {"generic_paired_carrier_v2", "generic_paired_carrier_v3"}
            or protocol.get("preplan_status") == "verified"
            and protocol.get("current_method_status") == "matching"
            and protocol.get("status") == "ready"
        )
    )


def _protocol_observed(protocol):
    """v2 使用真实完成观察，旧协议保留原回执时序。"""
    if protocol["protocol"].get("schema_version") in {
        "generic_paired_carrier_v2",
        "generic_paired_carrier_v3",
    }:
        return _instant(
            protocol["completion"]["completion_observation"]["post_sync_observation"]["observed_at"]
        )
    return _instant(protocol["durability_receipt"]["observed_at"])


def verify_controlled_binding(session, paired_path, protocol_id, *, reserved_account, db):
    """在调用方持有周期、账本、主账户和配对库写锁时复核绑定。"""
    if not db.in_transaction:
        raise ValueError("active paired write transaction required")
    if not isinstance(protocol_id, str) or _HEX.fullmatch(protocol_id) is None:
        raise ValueError("invalid comparison protocol identity")
    path = Path(paired_path)
    expected_path = (
        Path(session.root).resolve(strict=True) / "provisional-paired" / f"{protocol_id}.sqlite3"
    )
    if path.is_symlink() or path.resolve(strict=True) != expected_path:
        raise ValueError("paired store is outside its controlled path")
    if Path(reserved_account).resolve(strict=True) != Path(session.paper.path).resolve(strict=True):
        raise ValueError("reserved main account identity mismatch")
    database_path = db.execute("PRAGMA database_list").fetchone()[2]
    if not database_path or Path(database_path).resolve(strict=True) != expected_path:
        raise ValueError("paired transaction database identity mismatch")
    with directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        plans, observations, bindings = _records(session.ledger, now)
        candidates = [p for p in plans.values() if p["identity"]["protocol_id"] == protocol_id]
        if len(candidates) != 1:
            raise ValueError("paired control plan unavailable or ambiguous")
        plan = candidates[0]
        observation = observations.get(plan["plan_id"])
        binding = bindings.get(plan["plan_id"])
        if observation is None or binding is None:
            raise ValueError("paired control binding unavailable")
        for name in (_PLANS, _OBSERVATIONS, _BINDINGS):
            _sync(session.ledger, name, check)
        protocol = _registered(session, protocol_id, reserved_account, check)
        identity = plan["identity"]
        if (
            identity["protocol_event_id"] != protocol["event_id"]
            or identity["protocol_event_sha256"] != protocol["event_sha256"]
        ):
            raise ValueError("paired control protocol changed")
        expected = paired._identity(
            protocol["protocol"], protocol["event_id"], protocol["event_sha256"]
        )
        stored = paired._inspect_db(db, expected=expected, now=_instant(session.clock()))
        if stored["observation"] is None or any(
            binding[key] != value
            for key, value in {
                "initialization_id": stored["initialization_id"],
                "store_identity_sha256": stored["identity_sha256"],
                "store_started_at": stored["started_at"],
                "store_observed_at": stored["observation"]["observed_at"],
            }.items()
        ):
            raise ValueError("paired control binding does not match store")
        if protocol["durability_receipt"] is None:
            raise ValueError("comparison protocol observation unavailable")
        current_file = path.stat()
        if (current_file.st_dev, current_file.st_ino) != (
            binding["store_device"],
            binding["store_inode"],
        ):
            raise ValueError("paired control file identity changed")
        protocol_observed = _protocol_observed(protocol)
        started_at = _instant(stored["started_at"])
        control_observed = _instant(observation["observed_at"])
        if started_at < protocol_observed:
            raise ValueError("paired store predates protocol observation")
        order_known = protocol_observed < started_at and control_observed < started_at
        start = _instant(protocol["protocol"]["start_at"])
        timely = (
            order_known
            and _instant(observation["observed_at"]) < start
            and stored["timing_status"] == "before_start"
            and _instant(binding["recorded_at"]) < start
        )
        return {
            "status": "ready" if timely and _binding_ready(protocol) else "unavailable",
            "timing_status": "unknown"
            if not order_known
            else "before_start"
            if timely
            else "after_start",
            "current_model_status": protocol["current_model_status"],
            "protocol": protocol,
            "plan": plan,
            "plan_observation": observation,
            "binding": binding,
            "store": stored,
            "identity_authentication": "local_controlled_records",
            "independent_time_authentication": "unknown",
            "formal_model_authorization": False,
        }


def initialize_comparison(session, protocol, *, preplan_id=None):
    """固定真实协议与双账户身份，返回实际写后状态及可恢复路径。"""
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        version = (
            protocol.get("schema_version")
            if isinstance(protocol, dict)
            else getattr(protocol, "schema_version", None)
        )
        if version in {"generic_paired_carrier_v2", "generic_paired_carrier_v3"}:
            from . import generic_paired_carrier_registry as generic

            if preplan_id is None:
                raise ValueError("generic carrier preplan identity required")
            created = generic.register_carrier(session, protocol, preplan_id=preplan_id)
            if created.get("status") != "ready":
                raise ValueError("generic carrier registration is unavailable")
            registered = generic.read_carrier(session, created["protocol_id"])
        else:
            if preplan_id is not None:
                raise ValueError("legacy carrier cannot use generic preplan identity")
            registered = registry.register(session, protocol)
        if not _ready(registered):
            raise ValueError("comparison protocol is not ready for local simulation")
        folder = _folder(session)
        path = folder / f"{registered['protocol_id']}.sqlite3"
        identity = {
            "protocol_id": registered["protocol_id"],
            "protocol_event_id": registered["event_id"],
            "protocol_event_sha256": registered["event_sha256"],
            "relative_path": str(path.relative_to(Path(session.root).resolve(strict=True))),
        }
        plan_id = _digest(identity)
        now = _instant(session.clock())
        plans, observations, bindings = _records(session.ledger, now)
        plan = plans.get(plan_id)
        start = _instant(registered["protocol"]["start_at"])
        protocol_observed = _protocol_observed(registered)
        if now < protocol_observed:
            raise ValueError("paired control clock precedes registered protocol")
        if plan is None:
            if path.exists() or path.is_symlink():
                raise ValueError("existing caller-declared paired store cannot be reauthenticated")
            if now >= start:
                raise ValueError("comparison window already started")
            plan = {
                "schema": _SCHEMA,
                "plan_id": plan_id,
                "event_id": uuid.uuid4().hex,
                "identity": identity,
                "recorded_at": now.isoformat(),
            }
            plan["sha256"] = _digest(plan)
            session.ledger._append(_PLANS, plan)
        if _instant(plan["recorded_at"]) < protocol_observed:
            raise ValueError("paired control plan predates registered protocol")
        _sync(session.ledger, _PLANS, check)
        observation = observations.get(plan_id)
        if observation is None:
            if path.exists() or path.is_symlink():
                raise ValueError("paired store exists before control observation")
            observed = _instant(session.clock())
            if observed < _instant(plan["recorded_at"]):
                raise ValueError("paired control clock moved backwards")
            observation = {
                "plan_id": plan_id,
                "event_id": plan["event_id"],
                "plan_sha256": plan["sha256"],
                "observed_at": observed.isoformat(),
            }
            observation["sha256"] = _digest(observation)
            session.ledger._append(_OBSERVATIONS, observation)
        _sync(session.ledger, _OBSERVATIONS, check)
        binding = bindings.get(plan_id)
        if binding is None and not path.exists() and _instant(session.clock()) >= start:
            raise ValueError("comparison window already started before account creation")

        def store_clock():
            instant = _instant(session.clock())
            if instant <= protocol_observed or instant <= _instant(observation["observed_at"]):
                raise ValueError("paired initialization clock has not passed protocol observation")
            return instant

        initialized = paired.initialize(
            path,
            protocol=registered["protocol"],
            protocol_event_id=registered["event_id"],
            protocol_event_sha256=registered["event_sha256"],
            clock=store_clock,
        )
        if _instant(initialized["started_at"]) <= protocol_observed or _instant(
            initialized["started_at"]
        ) <= _instant(observation["observed_at"]):
            raise ValueError("paired store predates control or protocol observation")

        # 与前向审计一致，先持主账户保留锁，再持配对库事务直到绑定完成。
        with cases._reserve_account(session) as reserved:
            current = _registered(session, registered["protocol_id"], reserved, check)
            if current["event_id"] != registered["event_id"] or not _ready(current):
                raise ValueError("comparison dependencies changed during initialization")
            before = path.stat()
            with closing(
                sqlite3.connect(
                    path.resolve(strict=True).as_uri() + "?mode=rw", uri=True, isolation_level=None
                )
            ) as db:
                db.execute("BEGIN IMMEDIATE")
                if path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != (
                    before.st_dev,
                    before.st_ino,
                ):
                    raise ValueError("paired store identity changed")
                stored = paired._inspect_db(
                    db, expected=initialized["identity"], now=_instant(session.clock())
                )
                if stored["initialization_id"] != initialized["initialization_id"]:
                    raise ValueError("paired initialization identity changed")
                if binding is None:
                    expected = {
                        s["account_id"]: s for s in paired_store._states(stored["identity"])
                    }
                    daily_exists = db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='paired_daily_results'"
                    ).fetchone()
                    if (
                        stored["accounts"] != expected
                        or db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
                        or db.execute("SELECT COUNT(*) FROM paired_valuation_batches").fetchone()[0]
                        or (
                            daily_exists
                            and db.execute("SELECT COUNT(*) FROM paired_daily_results").fetchone()[
                                0
                            ]
                        )
                    ):
                        raise ValueError("paired accounts changed before control binding")
                    recorded = _instant(session.clock())
                    if recorded < _instant(stored["observation"]["observed_at"]):
                        raise ValueError("paired control clock moved backwards")
                    binding = {
                        "plan_id": plan_id,
                        "event_id": plan["event_id"],
                        "plan_sha256": plan["sha256"],
                        "observation_sha256": observation["sha256"],
                        "initialization_id": stored["initialization_id"],
                        "store_identity_sha256": stored["identity_sha256"],
                        "store_device": before.st_dev,
                        "store_inode": before.st_ino,
                        "store_started_at": stored["started_at"],
                        "store_observed_at": stored["observation"]["observed_at"],
                        "recorded_at": recorded.isoformat(),
                    }
                    binding["sha256"] = _digest(binding)
                    session.ledger._append(_BINDINGS, binding)
                else:
                    if any(
                        binding[key] != value
                        for key, value in {
                            "initialization_id": stored["initialization_id"],
                            "store_identity_sha256": stored["identity_sha256"],
                            "store_device": before.st_dev,
                            "store_inode": before.st_ino,
                            "store_started_at": stored["started_at"],
                            "store_observed_at": stored["observation"]["observed_at"],
                        }.items()
                    ):
                        raise ValueError("paired control binding does not match store")
                _sync(session.ledger, _BINDINGS, check)
                if path.is_symlink() or (path.stat().st_dev, path.stat().st_ino) != (
                    before.st_dev,
                    before.st_ino,
                ):
                    raise ValueError("paired store identity changed")
                db.rollback()

        timely = (
            _instant(observation["observed_at"]) < start
            and stored["timing_status"] == "before_start"
            and _instant(binding["recorded_at"]) < start
        )
        return {
            "status": "ready" if timely else "after_start",
            "protocol": current,
            "paired_path": str(path),
            "plan": plan,
            "plan_observation": observation,
            "binding": binding,
            "store": stored,
            "identity_authentication": "local_controlled_records",
            "order_authentication": "recorded_before"
            if protocol_observed < _instant(plan["recorded_at"])
            and _instant(observation["observed_at"]) < _instant(stored["started_at"])
            else "unknown",
            "independent_time_authentication": "unknown",
            "formal_model_authorization": False,
        }
