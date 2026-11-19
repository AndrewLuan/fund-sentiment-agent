"""在预测和模拟建议前登记不可变的前向周期上下文。

CycleContext 固定基础日、目标日、截止、行情快照、方法、基金规则和阈值；
freeze_cycle 复用 Ledger 锁、PaperStore 写事务及内容寻址文件，持久化登记事件、
事件同步后的观察回执和回执同步后的完成时点证明。未获完整证明的中断记录只能在
截止前且对应预测、建议和订单均不存在时恢复；read_cycle 和 read_cycle_for_target
只验证已完成登记，cycle_registration_status 区分不存在、未完成及已完成；旧周期不补造。
依赖 paired_portfolio_protocol 的受控目录身份与目录同步、trusted_model_bytes 的
内容寻址、Ledger 的同步追加和 FundRules 的领域校验。行情来源真实性与时间来自
调用方声明；本模块只核验快照字节、声明时间、基金范围及登记先后，不执行模拟交易。
并发边界覆盖同一 Ledger 和显式传入的 PaperStore；其他数据库及绕过锁的写入须由
后续编排提供共同锁。所有目录和祖先须由调用方控制，旧事件和快照不会被覆盖。
"""

import hashlib
import json
import os
import re
import stat
import uuid
from contextlib import closing
from datetime import date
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
from .paper import AdviceIntent, FundRules, _instant, _offset

_EVENTS = "forward_cycle_contexts"
_RECEIPTS = "forward_cycle_context_receipts"
_PROOFS = "forward_cycle_context_proofs"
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


def _sync_registry(ledger, check_root):
    """同步已有完整账本文件与目录；半截行或文件替换保持失败。"""
    for name in (_EVENTS, _RECEIPTS, _PROOFS):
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
            content = CycleContext.model_validate(event["context"]).model_dump(mode="json")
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


def _before_actions(ledger, db, paper, context):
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


def _artifact_dir(ledger):
    path = ledger.root / _ARTIFACTS
    path.mkdir(exist_ok=True)
    return path


def read_cycle(ledger, cycle_id):
    """读取并核验已完成周期；缺失回执、文件或登记身份时拒绝。"""
    if not isinstance(cycle_id, str) or not re.fullmatch(r"[0-9a-f]{64}", cycle_id):
        raise ValueError("invalid cycle identity")
    with ledger.lock, directories._pinned_root(ledger) as check_root:
        _sync_registry(ledger, check_root)
        now = _instant(ledger.clock())
        events, receipts, proofs = _validated_events(ledger, now)
        matches = [event for event in events if event["cycle_id"] == cycle_id]
        if len(matches) != 1:
            raise ValueError("registered cycle unavailable")
        event = matches[0]
        receipt = receipts.get(event["event_id"])
        proof = proofs.get(event["event_id"])
        if receipt is None or proof is None:
            raise ValueError("cycle registration incomplete")
        content = CycleContext.model_validate(event["context"])
        raw = trusted_model_bytes.read_bytes(ledger.root / _ARTIFACTS, cycle_id)
        if json.loads(raw) != event["context"]:
            raise ValueError("cycle context artifact mismatch")
        _method(ledger, content)
        _snapshot(content, now)
        if _instant(ledger.clock()) < now:
            raise ValueError("cycle read clock moved backwards")
        check_root()
        return dict(
            cycle_id=cycle_id, context=event["context"], event=event, receipt=receipt, proof=proof
        )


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
        _sync_registry(ledger, check_root)
        now = _instant(ledger.clock())
        events, _, proofs = _validated_events(ledger, now)
        matches = [event for event in events if event["context"]["target_nav_date"] == target]
        if not matches:
            return {"status": "absent", "cycle_id": None}
        if len(matches) != 1:
            raise ValueError("cycle target identity ambiguous")
        event = matches[0]
        return {
            "status": "complete" if event["event_id"] in proofs else "incomplete",
            "cycle_id": event["cycle_id"],
        }


def freeze_cycle(ledger, paper, context):
    """在截止前冻结完整周期；未完成登记仅在仍无预测和订单时恢复。"""
    content = CycleContext.model_validate(context)
    payload = content.model_dump(mode="json")
    raw = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    cycle_id = hashlib.sha256(raw).hexdigest()
    with ledger.lock, directories._pinned_root(ledger) as check_root:
        _sync_registry(ledger, check_root)
        started = _instant(ledger.clock())
        events, receipts, proofs = _validated_events(ledger, started)
        same_target = [
            event
            for event in events
            if event["context"]["target_nav_date"] == payload["target_nav_date"]
        ]
        if same_target and same_target[0]["cycle_id"] != cycle_id:
            raise ValueError("cycle target already has different frozen context")
        prior = same_target[0] if same_target else None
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
            if guarded < started or guarded > _instant(content.deadline):
                raise ValueError("cycle clock moved backwards or exceeded deadline")
            account_ids = _before_actions(ledger, db, paper, content)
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
            if (
                observed < guarded
                or observed < _instant(event["recorded_at"])
                or observed > _instant(content.deadline)
            ):
                raise ValueError("cycle persistence outside valid time window")
            _before_actions(ledger, db, paper, content)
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
            ledger._append(_PROOFS, proof)
            _sync_registry(ledger, check_root)
            verified = read_cycle(ledger, cycle_id)
            if (
                verified["event"] != event
                or verified["receipt"] != receipt
                or verified["proof"] != proof
            ):
                raise ValueError("cycle changed during registration")
            checked_at = _instant(ledger.clock())
            if checked_at < finished or checked_at > _instant(content.deadline):
                raise ValueError("cycle verification outside valid time window")
            current_info = os.lstat(paper_path)
            if (current_info.st_dev, current_info.st_ino) != (paper_info.st_dev, paper_info.st_ino):
                raise ValueError("paper database identity changed")
            db.commit()
            return dict(verified, created=prior is None)
