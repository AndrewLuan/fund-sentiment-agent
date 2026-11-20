# 功能概述：用已持久化的逐基金净值批次同步推进暂定双账户。
# 主要职责：核对批次、版本事件、回执和协议身份，在单一 SQLite 写事务中
# 推进两臂并保存共同估值输入；缺价时暂停共同权益记录，成功基金仍可结算。
# 代码库关系：复用 partial_nav_capture 的清单、versioned_nav_store 的版本链、
# PaperStore 的事务结算、provisional_paired_store 的专库身份校验，及
# provisional_paired_control 的事前计划、协议和实际数据库绑定校验。
# 协议写后观察须严格先于配对账户初始化，时点相等无法建立本机先后关系。
# 旧协议按冻结身份和事前时序推进结算；v2 还须核验当前注册源码身份。
# 配置停用后，来源及绑定可信的已有订单继续按照冻结规则结算。
# 通用 v2 载体使用其独立注册事件与完成观察；旧协议继续使用原有事件与回执。
# 输入是已有批次与受控本地路径；来源真实性属于采集时的声明，不在本模块认证。

import json
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_paired_control as control
from . import provisional_paired_evaluation as evaluation
from . import provisional_paired_store as paired
from . import provisional_trade_cases as cases
from . import trusted_model_bytes
from . import versioned_nav_store as versions
from .ledger import validate_history
from .live import LiveSession
from .paper import PaperStore, _instant

_SCHEMA = "provisional_paired_refresh_v1"
_ZONE = ZoneInfo("Asia/Shanghai")


@contextmanager
def _database(path, clock):
    """固定现有专库文件身份，持有写事务直至调用方提交。"""
    original = Path(path)
    if original.is_symlink():
        raise ValueError("symlink paired database rejected")
    target = original.resolve(strict=True)
    descriptor = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        initial = os.fstat(descriptor)

        def check():
            current = target.stat()
            if (
                original.is_symlink()
                or original.resolve(strict=True) != target
                or (current.st_dev, current.st_ino) != (initial.st_dev, initial.st_ino)
            ):
                raise ValueError("paired database identity changed")

        check()
        with closing(
            sqlite3.connect(target.as_uri() + "?mode=rw", uri=True, isolation_level=None)
        ) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                view = paired._inspect_db(db, now=_instant(clock()))
                yield db, view, check
            finally:
                if db.in_transaction:
                    db.rollback()
    finally:
        os.close(descriptor)


def _batch_rows(db, identity):
    columns = db.execute("PRAGMA table_info(paired_valuation_batches)").fetchall()
    if [(r[1], r[2], r[5]) for r in columns] != [("batch_id", "TEXT", 1), ("payload", "TEXT", 0)]:
        raise ValueError("paired valuation batch schema invalid")
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name='paired_valuation_batches'"
    ).fetchone():
        raise ValueError("paired valuation batch triggers rejected")
    result = {}
    for batch_id, raw in db.execute("SELECT batch_id, payload FROM paired_valuation_batches"):
        item = paired._read_json(raw)
        if (
            not isinstance(item, dict)
            or item.get("schema") != _SCHEMA
            or item.get("batch_id") != batch_id
            or item.get("identity_sha256") != identity
            or item.get("record_sha256")
            != directories._digest(
                {key: value for key, value in item.items() if key != "record_sha256"}
            )
        ):
            raise ValueError("paired valuation batch invalid")
        result[batch_id] = item
    return result


def _protocol(session, view, now):
    identity = view["identity"]
    if identity["protocol"].get("schema_version") in {
        "generic_paired_carrier_v2",
        "generic_paired_carrier_v3",
    }:
        from . import generic_paired_carrier_registry as generic

        try:
            events, receipts, completions = generic._records(session.ledger, now)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("generic paired carrier protocol proof invalid") from exc
        matches = [
            event for event in events.values() if event["event_id"] == identity["protocol_event_id"]
        ]
        if len(matches) != 1:
            raise ValueError("generic paired carrier protocol unavailable")
        event = matches[0]
        done = [
            completions[key]
            for key, observation in receipts.items()
            if observation["event_id"] == event["event_id"] and key in completions
        ]
        if (
            event["event_sha256"] != identity["protocol_event_sha256"]
            or event["identity"]["policy"] != identity["protocol"]
            or len(done) != 1
            or _instant(done[0]["completion_observation"]["post_sync_observation"]["observed_at"])
            >= _instant(view["started_at"])
            or view["timing_status"] != "before_start"
        ):
            raise ValueError("generic paired carrier protocol proof invalid")
        return event["protocol_id"]
    events, receipts = registry._records(session.ledger, now)
    matches = [e for e in events.values() if e["event_id"] == identity["protocol_event_id"]]
    if len(matches) != 1:
        raise ValueError("paired comparison protocol unavailable")
    event = matches[0]
    receipt = receipts.get(event["event_id"])
    if (
        event["event_sha256"] != identity["protocol_event_sha256"]
        or event["identity"]["policy"] != identity["protocol"]
        or receipt is None
        or _instant(receipt["observed_at"]) >= _instant(view["started_at"])
        or view["timing_status"] != "before_start"
    ):
        raise ValueError("paired comparison protocol proof invalid")
    return event["protocol_id"]


def _require_historical_binding(binding):
    """校验 v2 载体来源；配置停用可继续推进可信的已有订单。"""
    protocol = binding["protocol"]
    if protocol["protocol"].get("schema_version") in {
        "generic_paired_carrier_v2",
        "generic_paired_carrier_v3",
    } and (
        protocol.get("status") != "ready"
        or protocol.get("preplan_status") != "verified"
        or protocol.get("current_method_status") != "matching"
        or protocol.get("current_source_status") != "matching"
    ):
        raise ValueError("generic paired carrier historical proof unavailable")


def _read_batch(session, batch, funds, now):
    """从原清单构建可复核的共同历史与逐基金来源证明。"""
    if not isinstance(batch, dict) or not re.fullmatch(r"[0-9a-f]{32}", batch.get("batch_id", "")):
        raise ValueError("invalid NAV batch identity")
    batch_id = batch["batch_id"]
    manifest = batch.get("manifest")
    if not isinstance(manifest, dict) or set(manifest) != {"path", "sha256"}:
        raise ValueError("invalid NAV batch manifest")
    root = session.root / "nav-captures"
    directory = root / batch_id
    expected = directory / (str(manifest["sha256"]) + ".bin")
    if Path(manifest["path"]).absolute() != expected.absolute():
        raise ValueError("NAV batch path mismatch")
    saved = paired._read_json(trusted_model_bytes.read_bytes(directory, manifest["sha256"]))
    if (
        saved.get("schema") != "partial_nav_capture_v1"
        or saved.get("kind") != "batch_result"
        or saved.get("batch_id") != batch_id
        or saved.get("results") != batch.get("results")
        or _instant(saved["assembled_at"]) > now
    ):
        raise ValueError("NAV batch manifest mismatch")
    results = saved["results"]
    if not isinstance(results, list) or len(results) != len(funds):
        raise ValueError("NAV batch fund scope mismatch")
    by_fund = {item["fund_code"]: item for item in results}
    if len(by_fund) != len(results) or set(by_fund) != set(funds):
        raise ValueError("NAV batch fund scope mismatch")
    handoff = saved["handoff"]["results"]
    handoffs = {item["fund_code"]: item for item in handoff}
    if len(handoffs) != len(handoff) or set(handoffs) != set(funds):
        raise ValueError("NAV batch handoff scope mismatch")
    committed, _, _ = versions._validate_chain(session.ledger)
    events = {event["event_id"]: event for event in committed}
    receipts = {item["event_id"]: item for item in session.ledger._read(versions._RECEIPTS)}
    frames, coverage, provenance = [], {}, {}
    for code, item in sorted(by_fund.items()):
        outcome = item["handoff"]
        if outcome != handoffs[code] or type(item.get("usable_for_settlement")) is not bool:
            raise ValueError("NAV batch handoff mismatch")
        usable = item["status"] == "captured" and outcome["status"] == "recorded"
        if usable != item["usable_for_settlement"]:
            raise ValueError("NAV batch usability mismatch")
        if not usable:
            coverage[code] = {"status": "unavailable"}
            continue
        snapshot = item["snapshot"]
        digest = snapshot["sha256"]
        expected_path = root / "snapshots" / (digest + ".bin")
        if Path(snapshot["path"]).absolute() != expected_path.absolute():
            raise ValueError("NAV snapshot path mismatch")
        raw = trusted_model_bytes.read_bytes(root / "snapshots", digest)
        frame = validate_history(
            pd.read_csv(
                BytesIO(raw),
                dtype={"fund_code": str},
                float_precision="round_trip",
                keep_default_na=False,
            ),
            now,
        )
        if (
            frame.empty
            or set(frame.fund_code) != {code}
            or snapshot["fund_code"] != code
            or {_instant(value) for value in frame.observed_at}
            != {_instant(snapshot["observed_at"])}
        ):
            raise ValueError("NAV snapshot identity mismatch")
        event = events.get(outcome["event_id"])
        receipt = receipts.get(outcome["event_id"])
        if (
            event is None
            or receipt is None
            or receipt["receipt_id"] != outcome["receipt_id"]
            or event["snapshot_sha256"] != digest
            or outcome["snapshot_sha256"] != digest
            or event["snapshot_path"] != snapshot["path"]
            or outcome["snapshot_path"] != snapshot["path"]
            or event["source"] != snapshot["source"]
            or outcome["source"] != snapshot["source"]
            or _instant(event["observed_at"]) != _instant(snapshot["observed_at"])
            or _instant(outcome["observed_at"]) != _instant(snapshot["observed_at"])
            or _instant(receipt["observed_at"]) > _instant(saved["assembled_at"])
        ):
            raise ValueError("NAV version proof mismatch")
        event_rows = {(row["fund_code"], row["nav_date"]): row for row in event["rows"]}
        keys = {(code, str(row.nav_date)) for row in frame.itertuples()}
        if len(keys) != len(frame) or set(event_rows) != keys:
            raise ValueError("NAV version rows mismatch")
        exact_rows = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
        if any(
            row.source != snapshot["source"]
            or Decimal(row.unit_nav) != Decimal(event_rows[(code, row.nav_date)]["unit_nav"])
            for row in exact_rows.itertuples()
        ):
            raise ValueError("NAV version values mismatch")
        last = frame.sort_values("nav_date").iloc[-1]
        nav_date = str(last.nav_date)
        version = event_rows[(code, nav_date)]
        coverage[code] = {
            "status": "available",
            "nav_date": nav_date,
            "nav": str(last.unit_nav),
            "observed_at": _instant(snapshot["observed_at"]).isoformat(),
            "source_sha256": digest,
        }
        provenance[code] = {
            "version_id": version["version_id"],
            "event_id": event["event_id"],
            "event_sha256": event["event_sha256"],
            "receipt_id": receipt["receipt_id"],
            "receipt_sha256": receipt["receipt_sha256"],
            "snapshot_path": snapshot["path"],
        }
        frames.append(frame)
    history = LiveSession._paper_history(pd.concat(frames, ignore_index=True)) if frames else []
    return saved, history, coverage, provenance


def _verified_binding(session, path, protocol_id, reserved_account, db, view, adoption_binding):
    if adoption_binding is None:
        binding = control.verify_controlled_binding(
            session, path, protocol_id, reserved_account=reserved_account, db=db
        )
        if binding["timing_status"] != "before_start":
            raise ValueError("paired control binding was not established before start")
        _require_historical_binding(binding)
        return
    from . import paid_shadow_adoption_carrier as adoption

    binding = adoption.read_carrier_for_settlement(session, adoption_binding)
    if (
        binding.get("status") != "locally_recorded"
        or Path(binding["account_path"]).resolve(strict=True) != Path(path).resolve(strict=True)
        or binding["carrier_identity_sha256"] != view["identity_sha256"]
    ):
        raise ValueError("adoption paired binding unavailable")
    if binding["carrier_protocol_id"] != protocol_id:
        raise ValueError("adoption paired protocol unavailable")


def _refresh_paired(session, path, batch, *, adoption_binding=None):
    """消费一次已完成的采集批次；重试返回原批次，不重复推进账户。"""
    path = Path(path)
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check_ledger,
    ):
        versions._sync_ledgers(session.ledger, check_ledger)
        for name in (registry._EVENTS, registry._RECEIPTS):
            if (session.ledger.root / f"{name}.jsonl").exists():
                registry._sync(session.ledger, name, check_ledger)
        with (
            cases._reserve_account(session) as reserved_account,
            _database(path, session.clock) as (db, view, check_database),
        ):
            now = _instant(session.clock())
            protocol_id = _protocol(session, view, now)
            if view["identity"]["protocol"].get("schema_version") in {
                "generic_paired_carrier_v2",
                "generic_paired_carrier_v3",
            }:
                from . import generic_paired_carrier_registry as generic

                for name in (
                    generic._EVENTS,
                    generic._OBSERVATIONS,
                    generic._COMPLETIONS,
                    generic._ACKS,
                    generic._ACK_CONFIRMATIONS,
                    generic._UNCERTAINTIES,
                ):
                    if (session.ledger.root / f"{name}.jsonl").exists():
                        registry._sync(session.ledger, name, check_ledger)
                if _protocol(session, view, _instant(session.clock())) != protocol_id:
                    raise ValueError("generic paired carrier changed during refresh")
            _verified_binding(
                session, path, protocol_id, reserved_account, db, view, adoption_binding
            )
            rows = _batch_rows(db, view["identity_sha256"])
            saved, history, coverage, provenance = _read_batch(
                session, batch, view["identity"]["protocol"]["funds"], now
            )
            if _instant(saved["assembled_at"]) < _instant(view["identity"]["protocol"]["start_at"]):
                raise ValueError("NAV batch predates comparison start")
            previous = rows.get(batch["batch_id"])
            if previous:
                if previous["manifest"] != batch["manifest"]:
                    raise ValueError("paired NAV batch identity conflict")
                check_database()
                paired._sync_file_and_directory(path)
                return {**previous, "created": False}
            for prior in rows.values():
                for code, item in coverage.items():
                    old = prior["coverage"].get(code, {})
                    if item["status"] == old.get("status") == "available" and (
                        item["nav_date"] < old["nav_date"]
                        or (
                            item["nav_date"] == old["nav_date"]
                            and _instant(item["observed_at"]) < _instant(old["observed_at"])
                        )
                    ):
                        raise ValueError("NAV batch is older than prior observation")
            _, _, coverage_reasons = evaluation._history(
                coverage, view["identity"]["protocol"]["funds"], now.astimezone(_ZONE).date(), now
            )
            complete = not coverage_reasons
            # 已验证专库，借用实例方法且避免在锁内打开另一写连接。
            store = object.__new__(PaperStore)
            store.path, store.clock = str(path), session.clock
            store._advance_tx(db, history, record_equity=complete)
            updated = paired._inspect_db(db, now=_instant(session.clock()))
            states = {state["policy"]["arm"]: state for state in updated["accounts"].values()}
            observed = _instant(session.clock())
            item = {
                "schema": _SCHEMA,
                "batch_id": batch["batch_id"],
                "manifest": batch["manifest"],
                "identity_sha256": view["identity_sha256"],
                "protocol_id": protocol_id,
                "assembled_at": saved["assembled_at"],
                "observed_at": observed.isoformat(),
                "valuation_date": observed.astimezone(_ZONE).date().isoformat(),
                "coverage": coverage,
                "provenance": provenance,
                "accounts": states,
                "coverage_complete": complete,
                "coverage_reasons": coverage_reasons,
            }
            item["record_sha256"] = directories._digest(item)
            db.execute(
                "INSERT INTO paired_valuation_batches VALUES (?, ?)",
                (
                    batch["batch_id"],
                    json.dumps(item, sort_keys=True, ensure_ascii=False, allow_nan=False),
                ),
            )
            # 同一批次在事务提交前再次核验，输入变化时整体回滚。
            if _read_batch(
                session, batch, view["identity"]["protocol"]["funds"], _instant(session.clock())
            )[:1] != (saved,):
                raise ValueError("NAV batch changed during refresh")
            _verified_binding(
                session, path, protocol_id, reserved_account, db, view, adoption_binding
            )
            check_ledger()
            check_database()
            db.commit()
            check_database()
            paired._sync_file_and_directory(path)
            return {**item, "created": True}


def refresh_paired(session, path, batch):
    """推进既有受控配对账户。"""
    return _refresh_paired(session, path, batch)


def refresh_adoption_paired(session, binding_id, batch):
    """以采用账户绑定推进既有模拟订单及共同估值。"""
    from . import paid_shadow_adoption_carrier as adoption

    with session.lock, session.ledger.lock:
        binding = adoption.read_carrier_for_settlement(session, binding_id)
        if binding.get("status") != "locally_recorded":
            raise ValueError("adoption paired binding unavailable")
        result = _refresh_paired(
            session, binding["account_path"], batch, adoption_binding=binding_id
        )
        return {
            **result,
            "settlement_binding": {
                "binding_id": binding_id,
                "current_source_status": "not_revalidated_for_settlement",
                "research_archive_proofs": "not_revalidated_for_settlement",
            },
        }
