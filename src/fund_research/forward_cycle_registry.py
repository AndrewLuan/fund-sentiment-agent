"""在预测和模拟建议前登记不可变的前向周期上下文。

CycleContext 固定基础日、目标日、截止、行情快照、方法、基金规则和阈值；
freeze_cycle 复用 Ledger 锁、PaperStore 写事务及内容寻址文件，持久化登记事件、
事件同步后的观察回执和回执同步后的完成时点证明。未获完整证明的中断记录只能在
截止前且对应预测、建议和订单均不存在时恢复；read_cycle 和 read_cycle_for_target
只验证已完成登记，cycle_registration_status 区分不存在、未完成及已完成；旧周期不补造。
v2 另固定同一 SQLite 账户视图的本金与完整政策；只证明登记时数据库内容，开户历史未知。
v2 proof 后追加受控本机时钟观察；缺观察不得补造，已记录过期水位不因时钟回拨解除。
该观察自身最终写入的独立时点及本地域整体回滚保持未知，不能称为独立时间认证。
prepare_cycle_v2 与 freeze_cycle 各持独立事务，调用方先持久保存 prepare 返回的 context；
重试直接使用相同 context 调用 freeze_cycle，不得在已有 SQLite 写事务内调用两者。
依赖 paired_portfolio_protocol 的受控目录身份与目录同步、trusted_model_bytes 的
内容寻址、Ledger 的同步追加和 FundRules 的领域校验。行情来源真实性与时间来自
调用方声明；本模块只核验快照字节、声明时间、基金范围及登记先后，不执行模拟交易。
并发边界覆盖同一 Ledger 和显式传入的 PaperStore；其他数据库及绕过锁的写入须由
后续编排提供共同锁。所有目录和祖先须由调用方控制，旧事件和快照不会被覆盖。
v2 的准备及冻结事务分别核验请求与订单；两事务之间的修改后还原不能被本协议识别。
"""

import hashlib
import json
import os
import re
import sqlite3
import stat
import uuid
from contextlib import closing
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictFloat, model_validator

from . import paired_portfolio_protocol as directories
from . import trusted_model_bytes
from .models import Forecast, Method, method_content_id
from .nav_snapshot_csv import parse_nav_snapshot_csv
from .paired_action_rules import nav_intent
from .paper import AdviceIntent, FundRules, PaperStore, _instant, _offset, policy_sha256

_EVENTS = "forward_cycle_contexts"
_RECEIPTS = "forward_cycle_context_receipts"
_PROOFS = "forward_cycle_context_proofs"
_V2_OBSERVATIONS = "forward_cycle_v2_proof_observations"
_V2_EXPIRIES = "forward_cycle_v2_expiry_observations"
_V2_EXPIRY_ANCHORS = "forward_cycle_v2_expiry_anchors"
_ARTIFACTS = "forward-cycle-contexts"


def _file_identity(item):
    return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns


class CycleThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    buy_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)
    sell_threshold: StrictFloat = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_order(self):
        nav_intent(0.5, buy_threshold=self.buy_threshold, sell_threshold=self.sell_threshold)
        return self


class CycleContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    base_nav_date: date
    target_nav_date: date
    deadline: AwareDatetime
    information_cutoff: AwareDatetime
    snapshot_path: str
    snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    method_id: str = Field(min_length=1)
    funds: dict[str, FundRules]
    thresholds: CycleThresholds

    @model_validator(mode="after")
    def valid_cycle(self):
        if not self.funds or any(re.fullmatch(r"[0-9]{6}", code) is None for code in self.funds):
            raise ValueError("unique six-digit funds required")
        if not self.method_id.strip() or self.method_id != self.method_id.strip():
            raise ValueError("canonical method identity required")
        path = Path(self.snapshot_path)
        if not path.is_absolute() or str(path) != self.snapshot_path:
            raise ValueError("absolute canonical snapshot path required")
        if self.base_nav_date >= self.target_nav_date:
            raise ValueError("target date must follow base date")
        local_deadline = self.deadline.astimezone(ZoneInfo("Asia/Shanghai")).date()
        if not self.base_nav_date <= local_deadline < self.target_nav_date:
            raise ValueError("deadline must follow base date and precede target date")
        if _instant(self.information_cutoff) > _instant(self.deadline):
            raise ValueError("information cutoff exceeds deadline")
        if any(
            _offset(self.base_nav_date, 1, rules) != self.target_nav_date
            for rules in self.funds.values()
        ):
            raise ValueError("target date must be the next configured open session")
        return self


class CycleContextV2(CycleContext):
    schema_version: Literal[2] = 2
    account_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _cycle_context(value):
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if not isinstance(value, dict):
        raise ValueError("invalid cycle context")
    version = value.get("schema_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("invalid cycle schema version")
    return (CycleContext if version == 1 else CycleContextV2).model_validate(value)


def _sync_registry(ledger, check_root, *, include_v2=False):
    """同步已有完整账本文件与目录；半截行或文件替换保持失败。"""
    names = (_EVENTS, _RECEIPTS, _PROOFS)
    if include_v2:
        names += (_V2_OBSERVATIONS, _V2_EXPIRIES, _V2_EXPIRY_ANCHORS)
    for name in names:
        path = ledger.root / f"{name}.jsonl"
        try:
            original = os.lstat(path)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(original.st_mode):
            raise ValueError("regular cycle registry file required")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            before = os.fstat(fd)
            os.fsync(fd)
            if before.st_size:
                os.lseek(fd, -1, os.SEEK_END)
                if os.read(fd, 1) != b"\n":
                    raise ValueError("incomplete cycle registry line")
            after, current = os.fstat(fd), os.lstat(path)
            if (
                _file_identity(original) != _file_identity(before)
                or _file_identity(before) != _file_identity(after)
                or _file_identity(after) != _file_identity(current)
            ):
                raise ValueError("cycle registry file changed")
        finally:
            os.close(fd)
    directories._sync_ledger_directory(ledger)
    check_root()


def _validated_events(ledger, now):
    events = ledger._read(_EVENTS)
    receipts = ledger._read(_RECEIPTS)
    by_id, targets, last_event_at = {}, set(), None
    for event in events:
        try:
            content = _cycle_context(event["context"]).model_dump(mode="json")
            event_id = event["event_id"]
            uuid.UUID(event_id)
            if (
                set(event)
                != {"event_id", "cycle_id", "context", "guard", "recorded_at", "event_sha256"}
                or event_id in by_id
                or event["cycle_id"] != directories._digest(content)
                or event["event_sha256"]
                != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
                or content != event["context"]
                or content["target_nav_date"] in targets
                or _instant(event["recorded_at"]) > now
                or not isinstance(event["guard"], dict)
                or set(event["guard"]) != {"paper_path", "account_ids", "paper_dev", "paper_ino"}
                or not isinstance(event["guard"]["paper_path"], str)
                or not Path(event["guard"]["paper_path"]).is_absolute()
                or type(event["guard"]["paper_dev"]) is not int
                or type(event["guard"]["paper_ino"]) is not int
                or not isinstance(event["guard"]["account_ids"], list)
                or not event["guard"]["account_ids"]
                or any(not isinstance(x, str) or not x for x in event["guard"]["account_ids"])
                or sorted(set(event["guard"]["account_ids"])) != event["guard"]["account_ids"]
            ):
                raise ValueError("invalid cycle event")
            recorded = _instant(event["recorded_at"])
            if not _instant(content["information_cutoff"]) <= recorded <= _instant(
                content["deadline"]
            ) or (last_event_at is not None and recorded < last_event_at):
                raise ValueError("cycle event time invalid or clock moved backwards")
            by_id[event_id] = event
            targets.add(content["target_nav_date"])
            last_event_at = recorded
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid cycle event") from exc
    received, receipt_ids, last_receipt_at = {}, set(), None
    for receipt in receipts:
        try:
            event = by_id[receipt["event_id"]]
            uuid.UUID(receipt["receipt_id"])
            observed = _instant(receipt["observed_at"])
            if (
                set(receipt)
                != {
                    "receipt_id",
                    "event_id",
                    "event_sha256",
                    "observed_at",
                    "durability",
                    "receipt_sha256",
                }
                or receipt["receipt_id"] in receipt_ids
                or receipt["event_id"] in received
                or receipt["event_sha256"] != event["event_sha256"]
                or receipt["receipt_sha256"]
                != directories._digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                or receipt["durability"] != "event_file_and_ancestor_fsync_pinned_v1"
                or not _instant(event["recorded_at"]) <= observed <= now
                or observed > _instant(event["context"]["deadline"])
                or (last_receipt_at is not None and observed < last_receipt_at)
            ):
                raise ValueError("invalid cycle receipt")
            receipt_ids.add(receipt["receipt_id"])
            received[receipt["event_id"]] = receipt
            last_receipt_at = observed
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid cycle receipt") from exc
    proofs, proof_ids, last_completed_at = {}, set(), None
    for proof in ledger._read(_PROOFS):
        try:
            receipt = received[proof["event_id"]]
            event = by_id[proof["event_id"]]
            uuid.UUID(proof["proof_id"])
            completed = _instant(proof["completed_at"])
            if (
                set(proof)
                != {
                    "proof_id",
                    "event_id",
                    "receipt_id",
                    "receipt_sha256",
                    "completed_at",
                    "durability",
                    "proof_sha256",
                }
                or proof["proof_id"] in proof_ids
                or proof["event_id"] in proofs
                or proof["receipt_id"] != receipt["receipt_id"]
                or proof["receipt_sha256"] != receipt["receipt_sha256"]
                or proof["proof_sha256"]
                != directories._digest({k: v for k, v in proof.items() if k != "proof_sha256"})
                or proof["durability"] != "receipt_file_and_ancestor_fsync_pinned_v1"
                or not _instant(receipt["observed_at"]) <= completed <= now
                or completed > _instant(event["context"]["deadline"])
                or (last_completed_at is not None and completed < last_completed_at)
            ):
                raise ValueError("invalid cycle completion proof")
            proof_ids.add(proof["proof_id"])
            proofs[proof["event_id"]] = proof
            last_completed_at = completed
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid cycle completion proof") from exc
    return events, received, proofs


def _v2_expiries(ledger):
    """核对本地双副本过期水位；回拨不会使既有水位消失。"""
    records = ledger._read(_V2_EXPIRIES)
    anchors = ledger._read(_V2_EXPIRY_ANCHORS)
    if records != anchors:
        raise ValueError("cycle expiry observation and anchor mismatch")
    by_target = {}
    for row in records:
        try:
            target = row["target_nav_date"]
            deadline = _instant(row["deadline"])
            observed = _instant(row["observed_at"])
            basis = {"target_nav_date": target, "deadline": row["deadline"]}
            if (
                set(row)
                != {"expiry_id", "target_nav_date", "deadline", "observed_at", "event_sha256"}
                or date.fromisoformat(target).isoformat() != target
                or row["expiry_id"] != directories._digest(basis)
                or row["event_sha256"]
                != directories._digest({k: v for k, v in row.items() if k != "event_sha256"})
                or observed <= deadline
                or target in by_target
            ):
                raise ValueError("invalid cycle expiry observation")
            by_target[target] = row
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid cycle expiry observation") from exc
    # 过期水位可以早于周期事件存在；一旦同目标事件存在，两者必须引用相同截止时点。
    if by_target:
        for event in ledger._read(_EVENTS):
            try:
                context = event["context"]
                expiry = by_target.get(context["target_nav_date"])
                if expiry and _instant(expiry["deadline"]) != _instant(context["deadline"]):
                    raise ValueError("cycle expiry deadline mismatch")
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("invalid cycle event for expiry observation") from exc
    return by_target


def _v2_mark_expired(ledger, context, observed, check_root):
    deadline = _instant(context.deadline)
    if observed <= deadline:
        return False
    target = context.target_nav_date.isoformat()
    prior = _v2_expiries(ledger).get(target)
    if prior:
        if _instant(prior["deadline"]) != deadline:
            raise ValueError("cycle expiry deadline mismatch")
        return True
    basis = {"target_nav_date": target, "deadline": deadline.isoformat()}
    event = dict(expiry_id=directories._digest(basis), **basis, observed_at=observed.isoformat())
    event["event_sha256"] = directories._digest(event)
    ledger._append(_V2_EXPIRY_ANCHORS, event)
    _sync_registry(ledger, check_root, include_v2=True)
    ledger._append(_V2_EXPIRIES, event)
    _sync_registry(ledger, check_root, include_v2=True)
    if _v2_expiries(ledger).get(target) != event:
        raise ValueError("cycle expiry observation changed")
    return True


def _v2_is_expired(ledger, context, now, check_root):
    prior = _v2_expiries(ledger).get(context.target_nav_date.isoformat())
    if prior:
        if _instant(prior["deadline"]) != _instant(context.deadline):
            raise ValueError("cycle expiry deadline mismatch")
        return True
    return _v2_mark_expired(ledger, context, now, check_root)


def _v2_observations(ledger, events, proofs, now):
    """核验 v2 proof 同步后的本机时钟观察。"""
    by_event = {event["event_id"]: event for event in events}
    result = {}
    for row in ledger._read(_V2_OBSERVATIONS):
        try:
            event_id = row["event_id"]
            event, proof = by_event[event_id], proofs[event_id]
            observed = _instant(row["observed_at"])
            if (
                set(row) != {"event_id", "proof_sha256", "observed_at", "observation_sha256"}
                or event["context"]["schema_version"] != 2
                or event_id in result
                or row["proof_sha256"] != proof["proof_sha256"]
                or row["observation_sha256"]
                != directories._digest({k: v for k, v in row.items() if k != "observation_sha256"})
                or not _instant(proof["completed_at"]) <= observed <= now
                or observed > _instant(event["context"]["deadline"])
            ):
                raise ValueError("invalid cycle proof observation")
            result[event_id] = row
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid cycle proof observation") from exc
    return result


def validate_v2_registry(ledger):
    """同步并校验全部周期行及 v2 观察和双过期水位；不登记新事件。"""
    with ledger.lock, directories._pinned_root(ledger) as check_root:
        _sync_registry(ledger, check_root, include_v2=True)
        started = _instant(ledger.clock())
        events, _, proofs = _validated_events(ledger, started)
        _v2_expiries(ledger)
        _v2_observations(ledger, events, proofs, started)
        if _instant(ledger.clock()) < started:
            raise ValueError("cycle registry validation clock moved backwards")
        check_root()


def _snapshot(context, now):
    """核对原快照字节、目标基金和可用时点，返回文件身份检查器。"""
    path = Path(context.snapshot_path)
    parent = SimpleNamespace(root=path.parent)
    if path.resolve(strict=True) != path:
        raise ValueError("snapshot path must not contain symlinks")
    with directories._pinned_root(parent) as check_parent:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("regular snapshot required")
            with os.fdopen(os.dup(fd), "rb") as handle:
                payload = handle.read()
            if hashlib.sha256(payload).hexdigest() != context.snapshot_sha256:
                raise ValueError("snapshot sha256 mismatch")
            parsed = parse_nav_snapshot_csv(payload, now=now)
            if parsed["snapshot_sha256"] != context.snapshot_sha256:
                raise ValueError("snapshot parser hash mismatch")
            frame = parsed["history"]
            if (
                frame.empty
                or set(frame.fund_code) != set(context.funds)
                or not frame.groupby("fund_code").nav_date.max().eq(context.base_nav_date).all()
                or (frame.nav_date > context.base_nav_date).any()
                or any(
                    _instant(value) > _instant(context.information_cutoff)
                    for value in frame.observed_at
                )
            ):
                raise ValueError("snapshot fund, date or cutoff mismatch")
            after, current = os.fstat(fd), os.stat(path, follow_symlinks=False)
            if _file_identity(before) != _file_identity(after) or _file_identity(
                after
            ) != _file_identity(current):
                raise ValueError("snapshot changed during verification")
            check_parent()
            return hashlib.sha256(payload).hexdigest()
        finally:
            os.close(fd)


def _method(ledger, context):
    methods = [
        Method.model_validate(row)
        for row in ledger._read("methods")
        if row.get("method_id") == context.method_id
    ]
    if len(methods) != 1:
        raise ValueError("unique registered method required")
    method = methods[0]
    identity = method.model_dump(include={"name", "hypothesis", "files", "parent_method_id"})
    if method_content_id(**identity) != method.method_id or _instant(method.recorded_at) > _instant(
        context.information_cutoff
    ):
        raise ValueError("method identity or information cutoff mismatch")


def _validate_request_schema(db):
    """核对 PaperStore 标准表、主键和不增加约束的唯一索引。"""
    table = db.execute("SELECT type,sql FROM main.sqlite_master WHERE name='requests'").fetchone()
    expected_ddl = (
        "CREATETABLEREQUESTS(ACCOUNTTEXT,REQUESTTEXT,PAYLOADTEXT,"
        "ORDER_IDTEXT,PRIMARYKEY(ACCOUNT,REQUEST))"
    )
    columns = db.execute("PRAGMA main.table_xinfo('requests')").fetchall()
    expected = [
        (0, "account", "TEXT", 0, None, 1, 0),
        (1, "request", "TEXT", 0, None, 2, 0),
        (2, "payload", "TEXT", 0, None, 0, 0),
        (3, "order_id", "TEXT", 0, None, 0, 0),
    ]
    indexes = db.execute("PRAGMA main.index_list('requests')").fetchall()
    primary = [row for row in indexes if len(row) >= 5 and row[3] == "pk"]
    if (
        table is None
        or table[0] != "table"
        or not isinstance(table[1], str)
        or "".join(table[1].split()).upper() != expected_ddl
        or db.execute(
            "SELECT 1 FROM main.sqlite_master WHERE type='trigger' "
            "AND tbl_name='requests' COLLATE NOCASE LIMIT 1"
        ).fetchone()
        or db.execute("PRAGMA main.foreign_key_list('requests')").fetchall()
        or columns != expected
        or len(primary) != 1
        or primary[0][2] != 1
        or primary[0][4] != 0
    ):
        raise ValueError("paper requests schema or primary key mismatch")
    parts = db.execute("SELECT * FROM pragma_index_xinfo(?)", (primary[0][1],)).fetchall()
    keys = [(row[2], row[3], row[4]) for row in parts if row[5] == 1]
    if keys != [("account", 0, "BINARY"), ("request", 0, "BINARY")]:
        raise ValueError("paper requests schema or primary key mismatch")
    for index in indexes:
        if len(index) < 5:
            raise ValueError("paper requests schema or primary key mismatch")
        if not index[2] or index[3] == "pk":
            continue
        parts = db.execute("SELECT * FROM pragma_index_xinfo(?)", (index[1],)).fetchall()
        key_parts = [row for row in parts if row[5] == 1]
        if (
            index[4] != 0
            or not key_parts
            or any(
                row[1] < 0 or row[2] not in {"account", "request", "payload", "order_id"}
                for row in key_parts
            )
            or not {("account", "BINARY"), ("request", "BINARY")}
            <= {(row[2], row[4]) for row in key_parts}
        ):
            raise ValueError("paper requests schema or primary key mismatch")


def _validate_request_rows(db, paper, account_ids):
    """按 PaperStore 请求载荷契约验证全部账户的双向关联。"""
    fields = ("fund_code", "side", "execution_date", "rules", "prediction_id")
    keys = set(fields) | {"amount", "units"}
    if db.execute(
        "SELECT 1 FROM requests r LEFT JOIN accounts a ON r.account=a.id WHERE a.id IS NULL LIMIT 1"
    ).fetchone():
        raise ValueError("paper request and order identity mismatch")
    for account in account_ids:
        state = paper._load(db, account)
        orders = state.get("orders")
        if not isinstance(orders, list):
            raise ValueError("paper order identity unavailable")
        by_id = {}
        for order in orders:
            if (
                not isinstance(order, dict)
                or not keys <= set(order)
                or not isinstance(order.get("order_id"), str)
                or not order["order_id"]
                or order["order_id"] in by_id
            ):
                raise ValueError("paper request and order identity mismatch")
            by_id[order["order_id"]] = order
        linked, seen_requests = set(), set()
        for request_id, raw, order_id in db.execute(
            "SELECT request, payload, order_id FROM requests WHERE account=?", (account,)
        ):
            if (
                not isinstance(request_id, str)
                or not request_id
                or request_id in seen_requests
                or not isinstance(order_id, str)
                or order_id not in by_id
                or order_id in linked
                or not isinstance(raw, str)
            ):
                raise ValueError("paper request and order identity mismatch")
            seen_requests.add(request_id)
            try:
                payload = json.loads(raw)
                if (
                    not isinstance(payload, dict)
                    or set(payload) != keys
                    or json.dumps(payload, sort_keys=True, allow_nan=False) != raw
                ):
                    raise ValueError("invalid request payload")
                quantity = payload["amount"] if payload["side"] == "buy" else payload["units"]
                if (
                    not isinstance(payload["fund_code"], str)
                    or re.fullmatch(r"[0-9]{6}", payload["fund_code"]) is None
                    or not isinstance(payload["execution_date"], str)
                    or date.fromisoformat(payload["execution_date"]).isoformat()
                    != payload["execution_date"]
                    or not isinstance(quantity, str)
                    or not Decimal(quantity).is_finite()
                    or Decimal(quantity) <= 0
                    or FundRules.model_validate(payload["rules"]).model_dump(mode="json")
                    != payload["rules"]
                    or (
                        payload["prediction_id"] is not None
                        and (
                            not isinstance(payload["prediction_id"], str)
                            or not payload["prediction_id"]
                        )
                    )
                ):
                    raise ValueError("invalid request payload")
                order = by_id[order_id]
                if (
                    any(
                        json.dumps(payload[key], sort_keys=True, allow_nan=False)
                        != json.dumps(order[key], sort_keys=True, allow_nan=False)
                        for key in fields
                    )
                    or (
                        order["side"] == "buy"
                        and (payload["amount"] != order["amount"] or payload["units"] is not None)
                    )
                    or (
                        order["side"] == "sell"
                        and (payload["units"] != order["units"] or payload["amount"] is not None)
                    )
                    or order["side"] not in ("buy", "sell")
                ):
                    raise ValueError("invalid request payload")
            except (TypeError, ValueError, KeyError, InvalidOperation) as exc:
                raise ValueError("paper request and order payload mismatch") from exc
            linked.add(order_id)
        if linked != set(by_id):
            raise ValueError("paper request and order identity mismatch")


def _validate_requests_orders(db, paper, account_ids):
    _validate_request_schema(db)
    _validate_request_rows(db, paper, account_ids)


def _before_actions(ledger, db, paper, context, *, verify_requests=False):
    """持有 Ledger 锁与 SQLite 写事务时检查目标基金的既有行为。"""
    target, funds = context.target_nav_date.isoformat(), set(context.funds)
    for row in ledger._read("predictions"):
        prediction = Forecast.model_validate(row).model_dump(mode="json")
        if (
            prediction.get("mode") == "forward"
            and prediction.get("fund_code") in funds
            and prediction.get("target_nav_date") == target
        ):
            raise ValueError("forward prediction already exists for cycle")
    account_ids = sorted(row[0] for row in db.execute("SELECT id FROM accounts"))
    if not account_ids:
        raise ValueError("initialized paper accounts required")
    if verify_requests:
        _validate_requests_orders(db, paper, account_ids)
    for account in account_ids:
        state = paper._load(db, account)
        if state.get("account_id") != account:
            raise ValueError("paper account identity mismatch")
        for advice in state.get("advices", []):
            intent = AdviceIntent.model_validate(advice["intent"]).model_dump(mode="json")
            if intent.get("fund_code") in funds and intent.get("execution_date") == target:
                raise ValueError("paper advice already exists for cycle")
        for order in state["orders"]:
            if (
                not isinstance(order, dict)
                or not isinstance(order.get("fund_code"), str)
                or re.fullmatch(r"[0-9]{6}", order["fund_code"]) is None
                or not isinstance(order.get("execution_date"), str)
            ):
                raise ValueError("paper order identity unavailable")
            date.fromisoformat(order["execution_date"])
            if order.get("fund_code") in funds and order.get("execution_date") == target:
                raise ValueError("paper order already exists for cycle")
    return account_ids


def _paper_path(paper):
    path = Path(paper.path).absolute()
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode) or path.resolve(strict=True) != path:
        raise ValueError("regular canonical paper database required")
    return path, info


def _paper_guard(paper, db):
    from .sentiment_timing_score import _account_state, _validate_accounts_schema

    path, info = _paper_path(paper)
    _validate_accounts_schema(db)
    rows = db.execute("SELECT id,state FROM accounts ORDER BY id").fetchall()
    accounts, seen = [], set()
    for account, raw in rows:
        if (
            not isinstance(account, str)
            or not account.strip()
            or account != account.strip()
            or account in seen
            or _account_state(raw).get("account_id") != account
        ):
            raise ValueError("paper account identity unavailable or ambiguous")
        seen.add(account)
        accounts.append(account)
    if not accounts:
        raise ValueError("initialized paper accounts required")
    return dict(
        paper_path=str(path), account_ids=accounts, paper_dev=info.st_dev, paper_ino=info.st_ino
    )


def _account_snapshot(db, paper, context, guard):
    """在调用者持有的同一 SQLite 快照中提取账户静态身份。"""
    current = _paper_guard(paper, db)
    if current != guard:
        raise ValueError("cycle paper guard changed")
    data = context.model_dump(mode="json")
    accounts = []
    for key in guard["account_ids"]:
        state = paper._load(db, key)
        try:
            name, cash, policy = state["name"], state["initial_cash"], state["policy"]
            if (
                state["account_id"] != key
                or not isinstance(name, str)
                or not name.strip()
                or name != name.strip()
                or not isinstance(cash, str)
                or not cash.strip()
                or cash != cash.strip()
                or not isinstance(policy, dict)
            ):
                raise ValueError("invalid cycle account identity")
            amount = Decimal(cash)
            if not amount.is_finite() or amount <= 0:
                raise ValueError("invalid cycle account initial cash")
            if (
                policy.get("funds") != sorted(data["funds"])
                or policy.get("rules") != data["funds"]
                or {k: policy.get(k) for k in ("buy_threshold", "sell_threshold")}
                != data["thresholds"]
            ):
                raise ValueError("account policy and cycle context mismatch")
            accounts.append(
                dict(
                    account_id=key,
                    name=name,
                    initial_cash_exact=cash,
                    policy=policy,
                    policy_sha256=policy_sha256(policy),
                )
            )
        except (KeyError, TypeError, InvalidOperation) as exc:
            raise ValueError("invalid cycle account identity") from exc
    snapshot = dict(schema="cycle_account_snapshot_v2", guard=guard, accounts=accounts)
    return json.dumps(
        snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def prepare_cycle_v2(ledger, paper, context):
    """获取可保存的 v2 context；调用者须在单独的后续事务内冻结完全相同的 context。"""
    base = CycleContext.model_validate(context)
    with ledger.lock, directories._pinned_root(ledger) as check_root:
        _sync_registry(ledger, check_root, include_v2=True)
        started = _instant(ledger.clock())
        events, _, proofs = _validated_events(ledger, started)
        _v2_expiries(ledger)
        _v2_observations(ledger, events, proofs, started)
        if any(e["context"]["target_nav_date"] == str(base.target_nav_date) for e in events):
            raise ValueError("cycle target already registered; reuse saved context")
        if _v2_is_expired(ledger, base, started, check_root):
            raise ValueError("cycle preparation deadline expired")
        if not _instant(base.information_cutoff) <= started <= _instant(base.deadline):
            raise ValueError("cycle preparation outside deadline or information cutoff")
        _method(ledger, base)
        _snapshot(base, started)
        paper_path, paper_info = _paper_path(paper)
        with closing(paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            guarded = _instant(ledger.clock())
            if _v2_is_expired(ledger, base, guarded, check_root):
                raise ValueError("cycle preparation deadline expired")
            if not started <= guarded <= _instant(base.deadline):
                raise ValueError("cycle preparation outside deadline or clock moved backwards")
            _before_actions(ledger, db, paper, base, verify_requests=True)
            guard = _paper_guard(paper, db)
            if guard["paper_path"] != str(paper_path) or (
                guard["paper_dev"],
                guard["paper_ino"],
            ) != (paper_info.st_dev, paper_info.st_ino):
                raise ValueError("cycle paper guard changed during preparation")
            raw = _account_snapshot(db, paper, base, guard)
            digest = trusted_model_bytes.put_bytes(_artifact_dir(ledger), raw)
            if digest != hashlib.sha256(raw).hexdigest():
                raise ValueError("account snapshot identity mismatch")
            prepared = CycleContextV2.model_validate(
                {
                    **base.model_dump(mode="json"),
                    "schema_version": 2,
                    "account_snapshot_sha256": digest,
                }
            ).model_dump(mode="json")
            _before_actions(ledger, db, paper, base, verify_requests=True)
            if _account_snapshot(db, paper, base, guard) != raw:
                raise ValueError("cycle account snapshot changed")
            finished = _instant(ledger.clock())
            if _v2_is_expired(ledger, base, finished, check_root):
                raise ValueError("cycle preparation deadline expired")
            if not guarded <= finished <= _instant(base.deadline):
                raise ValueError("cycle preparation outside deadline or clock moved backwards")
            check_root()
            db.commit()
            return dict(
                context=prepared,
                account_snapshot_sha256=digest,
                account_snapshot_status="prepared_not_registered",
                initial_account_creation_authentication="unknown",
            )


def _verify_v2_accounts(ledger, paper, db, context, guard):
    raw = trusted_model_bytes.read_bytes(ledger.root / _ARTIFACTS, context.account_snapshot_sha256)
    if _account_snapshot(db, paper, context, guard) != raw:
        raise ValueError("cycle account snapshot mismatch")
    return json.loads(raw)


def _read_v2_accounts(ledger, context, guard):
    paper = SimpleNamespace(path=guard["paper_path"], _load=PaperStore._load)
    path, info = _paper_path(paper)
    if (info.st_dev, info.st_ino) != (guard["paper_dev"], guard["paper_ino"]):
        raise ValueError("cycle paper guard changed")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)) as db:
        version = db.execute("PRAGMA data_version").fetchone()[0]
        db.execute("BEGIN")
        snapshot = _verify_v2_accounts(ledger, paper, db, context, guard)
        _validate_requests_orders(db, paper, guard["account_ids"])
        if _paper_guard(paper, db) != guard:
            raise ValueError("cycle paper guard changed")
        db.rollback()
        path2, info2 = _paper_path(paper)
        if (
            path2 != path
            or (info2.st_dev, info2.st_ino) != (info.st_dev, info.st_ino)
            or db.execute("PRAGMA data_version").fetchone()[0] != version
        ):
            raise ValueError("cycle paper database changed during read")
        return snapshot


def _artifact_dir(ledger):
    path = ledger.root / _ARTIFACTS
    path.mkdir(exist_ok=True)
    return path


def read_cycle(ledger, cycle_id):
    """读取并核验已完成周期；缺失回执、文件或登记身份时拒绝。"""
    if not isinstance(cycle_id, str) or not re.fullmatch(r"[0-9a-f]{64}", cycle_id):
        raise ValueError("invalid cycle identity")
    with ledger.lock, directories._pinned_root(ledger) as check_root:
        _sync_registry(ledger, check_root, include_v2=True)
        now = _instant(ledger.clock())
        events, receipts, proofs = _validated_events(ledger, now)
        expiries = _v2_expiries(ledger)
        matches = [event for event in events if event["cycle_id"] == cycle_id]
        if len(matches) != 1:
            raise ValueError("registered cycle unavailable")
        event = matches[0]
        receipt = receipts.get(event["event_id"])
        proof = proofs.get(event["event_id"])
        if receipt is None or proof is None:
            raise ValueError("cycle registration incomplete")
        content = _cycle_context(event["context"])
        if isinstance(content, CycleContextV2):
            if content.target_nav_date.isoformat() in expiries:
                raise ValueError("cycle registration deadline expired")
            observation = _v2_observations(ledger, events, proofs, now).get(event["event_id"])
            if observation is None:
                raise ValueError("cycle proof persistence observation unavailable")
        raw = trusted_model_bytes.read_bytes(ledger.root / _ARTIFACTS, cycle_id)
        if json.loads(raw) != event["context"]:
            raise ValueError("cycle context artifact mismatch")
        _method(ledger, content)
        _snapshot(content, now)
        if isinstance(content, CycleContextV2):
            account_snapshot = _read_v2_accounts(ledger, content, event["guard"])
        if _instant(ledger.clock()) < now:
            raise ValueError("cycle read clock moved backwards")
        check_root()
        result = dict(
            cycle_id=cycle_id, context=event["context"], event=event, receipt=receipt, proof=proof
        )
        if isinstance(content, CycleContextV2):
            result.update(
                account_snapshot=account_snapshot,
                account_snapshot_authentication="database_contents_at_cycle_registration",
                initial_account_creation_authentication="unknown",
                proof_observation=observation,
                proof_observation_order=(
                    "recorded_after"
                    if _instant(proof["completed_at"]) < _instant(observation["observed_at"])
                    else "unknown"
                ),
                clock_assumption="controlled_local_clock",
                independent_time_authentication="unknown",
                final_observation_persistence_time_authentication="unknown",
            )
        return result


def cycle_proof_lower_bound(cycle):
    """读取已核验周期的本机写后观察下界；v1 的时序认证保持未知。

    调用方须提供 read_cycle 的返回值。该下界依赖受控本机时钟，独立时钟认证未知。
    """
    if cycle["context"].get("schema_version", 1) == 1:
        return None
    context = _cycle_context(cycle["context"])
    if not isinstance(context, CycleContextV2):
        raise ValueError("unsupported cycle proof version")
    observation = cycle["proof_observation"]
    proof = cycle["proof"]
    if (
        observation["event_id"] != cycle["event"]["event_id"]
        or observation["proof_sha256"] != proof["proof_sha256"]
        or _instant(observation["observed_at"]) < _instant(proof["completed_at"])
        or _instant(observation["observed_at"]) > _instant(context.deadline)
    ):
        raise ValueError("cycle proof observation mismatch")
    return _instant(observation["observed_at"])


def cycle_order_authentication(cycle, later_at):
    """判断周期写后观察与后续事件的严格顺序，v1 和同刻均为 unknown。"""
    lower = cycle_proof_lower_bound(cycle)
    if lower is None:
        return "unknown"
    later = _instant(later_at)
    if later < lower:
        raise ValueError("event predates cycle proof observation")
    return "recorded_before" if lower < later else "unknown"


def read_cycle_for_target(ledger, target_nav_date):
    """按唯一目标日查找已完成周期，读取过程不登记历史周期。"""
    target = date.fromisoformat(str(target_nav_date)).isoformat()
    with ledger.lock, directories._pinned_root(ledger) as check_root:
        _sync_registry(ledger, check_root)
        now = _instant(ledger.clock())
        events, _, _ = _validated_events(ledger, now)
        matches = [event for event in events if event["context"]["target_nav_date"] == target]
        if len(matches) != 1:
            raise ValueError("registered cycle target unavailable")
        return read_cycle(ledger, matches[0]["cycle_id"])


def cycle_registration_status(ledger, target_nav_date):
    """不登记周期，区分未出现、未完成和已完成的唯一目标日记录。"""
    target = date.fromisoformat(str(target_nav_date)).isoformat()
    with ledger.lock, directories._pinned_root(ledger) as check_root:
        _sync_registry(ledger, check_root, include_v2=True)
        now = _instant(ledger.clock())
        events, _, proofs = _validated_events(ledger, now)
        expiries = _v2_expiries(ledger)
        matches = [event for event in events if event["context"]["target_nav_date"] == target]
        if not matches:
            if target in expiries:
                return {"status": "expired", "cycle_id": None}
            return {"status": "absent", "cycle_id": None}
        if len(matches) != 1:
            raise ValueError("cycle target identity ambiguous")
        event = matches[0]
        if event["context"].get("schema_version") == 2:
            if target in expiries:
                return {"status": "expired", "cycle_id": event["cycle_id"]}
            if event["event_id"] in proofs:
                observations = _v2_observations(ledger, events, proofs, now)
                if event["event_id"] not in observations:
                    return {"status": "unknown", "cycle_id": event["cycle_id"]}
        return {
            "status": "complete" if event["event_id"] in proofs else "incomplete",
            "cycle_id": event["cycle_id"],
        }


def freeze_cycle(ledger, paper, context):
    """在截止前冻结完整周期；未完成登记仅在仍无预测和订单时恢复。"""
    content = _cycle_context(context)
    payload = content.model_dump(mode="json")
    raw = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    cycle_id = hashlib.sha256(raw).hexdigest()
    is_v2 = isinstance(content, CycleContextV2)
    with ledger.lock, directories._pinned_root(ledger) as check_root:
        _sync_registry(ledger, check_root, include_v2=True)
        started = _instant(ledger.clock())
        events, receipts, proofs = _validated_events(ledger, started)
        expiries = _v2_expiries(ledger)
        if is_v2:
            _v2_observations(ledger, events, proofs, started)
        same_target = [
            event
            for event in events
            if event["context"]["target_nav_date"] == payload["target_nav_date"]
        ]
        if same_target and same_target[0]["cycle_id"] != cycle_id:
            raise ValueError("cycle target already has different frozen context")
        prior = same_target[0] if same_target else None
        if not is_v2 and not prior and payload["target_nav_date"] in expiries:
            raise ValueError("cycle target has existing expiry observation")
        if is_v2:
            expired = _v2_expiries(ledger).get(content.target_nav_date.isoformat())
            if expired:
                if _instant(expired["deadline"]) != _instant(content.deadline):
                    raise ValueError("cycle expiry deadline mismatch")
                raise ValueError("cycle registration deadline expired")
            if prior and prior["event_id"] in proofs:
                observations = _v2_observations(ledger, events, proofs, started)
                if prior["event_id"] not in observations:
                    _v2_is_expired(ledger, content, started, check_root)
                    raise ValueError("cycle proof persistence observation unavailable")
            elif _v2_is_expired(ledger, content, started, check_root):
                raise ValueError("cycle registration deadline expired")
        if prior and prior["event_id"] in proofs:
            paper_path = Path(paper.path).absolute()
            paper_info = os.lstat(paper_path)
            if (
                not stat.S_ISREG(paper_info.st_mode)
                or str(paper_path) != prior["guard"]["paper_path"]
                or (paper_info.st_dev, paper_info.st_ino)
                != (prior["guard"]["paper_dev"], prior["guard"]["paper_ino"])
            ):
                raise ValueError("cycle paper guard changed")
            stored = read_cycle(ledger, cycle_id)
            return dict(stored, created=False)
        if started > _instant(content.deadline) or started < _instant(content.information_cutoff):
            raise ValueError("cycle registration outside deadline or information cutoff")
        _method(ledger, content)
        _snapshot(content, started)
        paper_path = Path(paper.path).absolute()
        paper_info = os.lstat(paper_path)
        if not stat.S_ISREG(paper_info.st_mode) or paper_path.resolve(strict=True) != paper_path:
            raise ValueError("regular canonical paper database required")
        with closing(paper._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            guarded = _instant(ledger.clock())
            if is_v2 and _v2_is_expired(ledger, content, guarded, check_root):
                raise ValueError("cycle registration deadline expired")
            if guarded < started or guarded > _instant(content.deadline):
                raise ValueError("cycle clock moved backwards or exceeded deadline")
            account_ids = _before_actions(
                ledger, db, paper, content, verify_requests=isinstance(content, CycleContextV2)
            )
            current_info = os.lstat(paper_path)
            if (current_info.st_dev, current_info.st_ino) != (paper_info.st_dev, paper_info.st_ino):
                raise ValueError("paper database identity changed")
            guard = dict(
                paper_path=str(paper_path),
                account_ids=account_ids,
                paper_dev=paper_info.st_dev,
                paper_ino=paper_info.st_ino,
            )
            if prior and prior["guard"] != guard:
                raise ValueError("cycle paper guard changed")
            if isinstance(content, CycleContextV2):
                _verify_v2_accounts(ledger, paper, db, content, guard)
            artifact = _artifact_dir(ledger)
            if trusted_model_bytes.put_bytes(artifact, raw) != cycle_id:
                raise ValueError("cycle artifact identity mismatch")
            check_root()
            if prior is None:
                recorded = _instant(ledger.clock())
                if recorded < guarded or recorded > _instant(content.deadline):
                    raise ValueError("cycle clock moved backwards or exceeded deadline")
                event = dict(
                    event_id=uuid.uuid4().hex,
                    cycle_id=cycle_id,
                    context=payload,
                    guard=guard,
                    recorded_at=recorded.isoformat(),
                )
                event["event_sha256"] = directories._digest(event)
                ledger._append(_EVENTS, event)
            else:
                event = prior
            _sync_registry(ledger, check_root)
            observed = _instant(ledger.clock())
            if is_v2 and _v2_is_expired(ledger, content, observed, check_root):
                raise ValueError("cycle registration deadline expired")
            if (
                observed < guarded
                or observed < _instant(event["recorded_at"])
                or observed > _instant(content.deadline)
            ):
                raise ValueError("cycle persistence outside valid time window")
            _before_actions(
                ledger, db, paper, content, verify_requests=isinstance(content, CycleContextV2)
            )
            _snapshot(content, observed)
            receipt = receipts.get(event["event_id"])
            if receipt is None:
                receipt = dict(
                    receipt_id=uuid.uuid4().hex,
                    event_id=event["event_id"],
                    event_sha256=event["event_sha256"],
                    observed_at=observed.isoformat(),
                    durability="event_file_and_ancestor_fsync_pinned_v1",
                )
                receipt["receipt_sha256"] = directories._digest(receipt)
                ledger._append(_RECEIPTS, receipt)
                _sync_registry(ledger, check_root)
            finished = _instant(ledger.clock())
            if is_v2 and _v2_is_expired(ledger, content, finished, check_root):
                raise ValueError("cycle registration deadline expired")
            if (
                finished < observed
                or finished < _instant(receipt["observed_at"])
                or finished > _instant(content.deadline)
            ):
                raise ValueError("cycle receipt completion outside valid time window")
            proof = dict(
                proof_id=uuid.uuid4().hex,
                event_id=event["event_id"],
                receipt_id=receipt["receipt_id"],
                receipt_sha256=receipt["receipt_sha256"],
                completed_at=finished.isoformat(),
                durability="receipt_file_and_ancestor_fsync_pinned_v1",
            )
            proof["proof_sha256"] = directories._digest(proof)
            observation = None
            try:
                ledger._append(_PROOFS, proof)
                if is_v2:
                    _sync_registry(ledger, check_root, include_v2=True)
                else:
                    _sync_registry(ledger, check_root)
                if is_v2:
                    proof_observed = _instant(ledger.clock())
                    if _v2_is_expired(ledger, content, proof_observed, check_root):
                        raise ValueError("cycle proof observation deadline expired")
                    if proof_observed < finished:
                        raise ValueError("cycle proof observation clock moved backwards")
                    observation = dict(
                        event_id=event["event_id"],
                        proof_sha256=proof["proof_sha256"],
                        observed_at=proof_observed.isoformat(),
                    )
                    observation["observation_sha256"] = directories._digest(observation)
                    ledger._append(_V2_OBSERVATIONS, observation)
                    _sync_registry(ledger, check_root, include_v2=True)
                    after_observation = _instant(ledger.clock())
                    if _v2_is_expired(ledger, content, after_observation, check_root):
                        raise ValueError("cycle proof observation deadline expired")
                    if after_observation < proof_observed:
                        raise ValueError("cycle proof observation clock moved backwards")
            except Exception:
                if is_v2:
                    try:
                        _v2_is_expired(ledger, content, _instant(ledger.clock()), check_root)
                    except Exception:
                        pass
                raise
            verified = read_cycle(ledger, cycle_id)
            if (
                verified["event"] != event
                or verified["receipt"] != receipt
                or verified["proof"] != proof
                or (is_v2 and verified["proof_observation"] != observation)
            ):
                raise ValueError("cycle changed during registration")
            checked_at = _instant(ledger.clock())
            if is_v2 and _v2_is_expired(ledger, content, checked_at, check_root):
                raise ValueError("cycle verification deadline expired")
            if checked_at < finished or checked_at > _instant(content.deadline):
                raise ValueError("cycle verification outside valid time window")
            current_info = os.lstat(paper_path)
            if (current_info.st_dev, current_info.st_ino) != (paper_info.st_dev, paper_info.st_ino):
                raise ValueError("paper database identity changed")
            if isinstance(content, CycleContextV2):
                _verify_v2_accounts(ledger, paper, db, content, guard)
            db.commit()
            return dict(verified, created=prior is None)
