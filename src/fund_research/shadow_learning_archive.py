"""固定前向影子建议的日度研究观察及其版本。

archive_shadow_daily_cases 依次取得周期、Ledger、主账户和影子账户的锁，读取
LiveSession._advice_daily_report 复算视图与账本预测，再调用 shadow_learning_cases
生成买入与卖出分别定义的暂定价格观察。主账户和影子数据库的 SQLite 写保留锁一直
持有至写后回执完成，其他遵守 SQLite 锁的账户写入无法改变正在归档的输入。

每个场景及估值日期独立保存内容版本；正文哈希排除本次读取时钟。事件追加并同步后
保存回执，回执同步时间是本机受控时钟下本次案例版本的标签可用上界。同一正文复用
原回执，结果或证据发生变化时追加版本；缺失的历史观察转为未知并保留原记录。
事件和回执写入前后复核所有已观察案例的本地来源文件哈希；不一致时拒绝交接。
无估值日的待处理建议保留在返回的 pending_cases，未参与版本链。

本模块只读取已有本地数据及写入独立研究账本，不获取行情、不产生订单或训练模型。
影子假设、公司行为覆盖、来源真实性和独立时间仍标为未知；所有案例均排除在主账户
完成交易胜率之外。目录绕锁替换、同域整体回滚及回执本身的独立写后时序仍待认证。
"""

import hashlib
import os
import re
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import date
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from . import paired_portfolio_protocol as directories
from .daily_supervision import verify_source
from .paper import _instant
from .shadow_learning_cases import _BUY_METRIC, _SELL_METRIC, build_shadow_daily_cases
from .trade_case_archive import _content_hash

_EVENTS = "shadow_learning_case_events"
_RECEIPTS = "shadow_learning_case_receipts"
_QUALITY = "provisional_shadow_price"
_METHOD_FILES = (
    "shadow_learning_archive.py",
    "shadow_learning_cases.py",
    "advice_daily_view.py",
    "daily_supervision.py",
    "lot_feedback.py",
    "shadow_sell_supervision.py",
    "shadow_sell_feedback.py",
    "shadow_advice.py",
    "shadow.py",
    "paper.py",
    "live.py",
    "models.py",
    "ledger.py",
    "sentiment.py",
    "context_adjustment.py",
    "trade_case_archive.py",
    "paired_portfolio_protocol.py",
)


def _method_hash():
    digest = hashlib.sha256()
    for name in _METHOD_FILES:
        raw = Path(__file__).with_name(name).read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_LOADED_METHOD_SHA256 = _method_hash()


@contextmanager
def _reserve_accounts(session):
    """保持两份既有数据库的 SQLite 写保留锁，不创建账户或影子库。"""
    paper_path = Path(session.paper.path)
    shadow_path = session.root / "shadow.sqlite3"
    paper = paper_path.resolve(strict=True)
    shadow = shadow_path.resolve(strict=True)
    if not paper.is_file() or not shadow.is_file() or paper == shadow:
        raise ValueError("existing distinct account and shadow databases required")
    paper_identity = (paper.stat().st_dev, paper.stat().st_ino)
    shadow_identity = (shadow.stat().st_dev, shadow.stat().st_ino)
    with (
        closing(sqlite3.connect(paper.as_uri() + "?mode=rw", uri=True, isolation_level=None)) as p,
        closing(sqlite3.connect(shadow.as_uri() + "?mode=rw", uri=True, isolation_level=None)) as s,
    ):
        p.execute("BEGIN IMMEDIATE")
        s.execute("BEGIN IMMEDIATE")
        try:
            if s.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone() != (
                "shadow-v1",
            ):
                raise ValueError("existing shadow database marker required")

            def check():
                for source, path, identity in (
                    (paper_path, paper, paper_identity),
                    (shadow_path, shadow, shadow_identity),
                ):
                    stat = path.stat()
                    if (
                        not path.is_file()
                        or source.resolve(strict=True) != path
                        or (stat.st_dev, stat.st_ino) != identity
                    ):
                        raise ValueError("account database identity changed")

            check()
            yield check
            check()
        finally:
            s.rollback()
            p.rollback()


def _read_view(session):
    """复算已有日度视图；观测时钟取完整读取之后。"""
    view = session._advice_daily_report([])
    if view.get("status") != "available" or view.get("supervision_enabled") is not True:
        raise ValueError("verified shadow daily view unavailable")
    predictions = session.ledger.records("predictions")
    return build_shadow_daily_cases(view, predictions, observed_at=_instant(session.clock()))


def _case_key(case):
    scenario, valuation = case["scenario_id"], case["valuation_date"]
    if (
        not isinstance(scenario, str)
        or not scenario.strip()
        or scenario != scenario.strip()
        or not isinstance(valuation, str)
        or date.fromisoformat(valuation).isoformat() != valuation
    ):
        raise ValueError("invalid shadow observation identity")
    return scenario, valuation


def _canonical_case(case):
    body = dict(case)
    body["label_available_at"] = None
    body["label_quality"] = _QUALITY
    if (
        body.get("sample_type") != "shadow_hypothesis"
        or body.get("included_in_account_win_rate") is not False
        or not isinstance(body.get("method_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", body["method_sha256"])
        or body.get("action") not in ("buy", "sell")
        or body.get("status") not in ("observed", "unknown")
        or (
            body["status"] == "observed"
            and body.get("label") not in ("positive", "negative", "zero")
        )
        or (body["status"] == "unknown" and body.get("label") != "unknown")
    ):
        raise ValueError("invalid shadow case quality or status")
    if body["status"] == "observed":
        if not isinstance(body.get("metric_exact"), str):
            raise ValueError("invalid shadow exact amount")
        amount = Decimal(body["metric_exact"])
        if (
            not amount.is_finite()
            or body.get("metric") != (_BUY_METRIC if body["action"] == "buy" else _SELL_METRIC)
            or body["label"] != ("positive" if amount > 0 else "negative" if amount < 0 else "zero")
            or _instant(body["snapshot_captured_at"]) < _instant(body["information_cutoff"])
            or type(body["observation_version"]) is not int
            or body["observation_version"] < 1
        ):
            raise ValueError("invalid shadow observed label or timing")
    return body


def _read_archive(ledger, now):
    latest, by_id, receipts = {}, {}, {}
    for event in ledger._read(_EVENTS):
        try:
            if set(event) != {
                "event_id",
                "previous_event_id",
                "content_sha256",
                "generated_at",
                "recorded_at",
                "case",
            }:
                raise ValueError("invalid event fields")
            case = event["case"]
            key = _case_key(case)
            generated, recorded = _instant(event["generated_at"]), _instant(event["recorded_at"])
            uuid.UUID(event["event_id"])
            if (
                case != _canonical_case(case)
                or (
                    case["status"] == "observed"
                    and (
                        _instant(case["snapshot_captured_at"]) > generated
                        or date.fromisoformat(case["valuation_date"])
                        > _instant(case["snapshot_captured_at"])
                        .astimezone(ZoneInfo("Asia/Shanghai"))
                        .date()
                    )
                )
                or event["event_id"] in by_id
                or event["previous_event_id"]
                != (latest[key]["event_id"] if key in latest else None)
                or event["content_sha256"] != _content_hash(case)
                or not generated <= recorded <= now
                or (key in latest and recorded < _instant(latest[key]["recorded_at"]))
            ):
                raise ValueError("invalid event identity or time")
        except (KeyError, TypeError, AttributeError, ArithmeticError, ValueError) as exc:
            raise ValueError("invalid shadow case version chain") from exc
        by_id[event["event_id"]] = event
        latest[key] = event
    for receipt in ledger._read(_RECEIPTS):
        try:
            if set(receipt) != {"event_id", "content_sha256", "observed_at"}:
                raise ValueError("invalid receipt fields")
            event = by_id[receipt["event_id"]]
            observed = _instant(receipt["observed_at"])
            if (
                receipt["event_id"] in receipts
                or receipt["content_sha256"] != event["content_sha256"]
                or not _instant(event["recorded_at"]) <= observed <= now
            ):
                raise ValueError("invalid receipt identity or time")
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("invalid shadow case receipt") from exc
        receipts[receipt["event_id"]] = receipt
    return latest, receipts


def _sync_file(ledger, name, check_root):
    check_root()
    with (ledger.root / f"{name}.jsonl").open("rb") as handle:
        os.fsync(handle.fileno())
    directories._sync_ledger_directory(ledger)
    check_root()


def _check_sources(cases):
    """复核已观察案例引用的本地来源字节，保留来源真实性未知。"""
    for case in cases:
        if case["status"] == "observed" and verify_source(case.get("source")) != "verified":
            raise ValueError("shadow daily source changed during archive")


def _missing_case(previous, method):
    """已归档估值日暂不可复算时保留身份，并将本次标签置为未知。"""
    case = previous["case"]
    return {
        "scenario_id": case["scenario_id"],
        "strategy_account": case.get("strategy_account"),
        "request_id": case.get("request_id"),
        "fund_code": case.get("fund_code"),
        "prediction_id": case.get("prediction_id"),
        "action": case["action"],
        "valuation_date": case["valuation_date"],
        "status": "unknown",
        "label": "unknown",
        "label_available_at": None,
        "label_quality": _QUALITY,
        "method_sha256": method,
        "reasons": ["current_observation_unavailable"],
        "sample_type": "shadow_hypothesis",
        "included_in_account_win_rate": False,
    }


def archive_shadow_daily_cases(session):
    """读取当前影子日度观察，追加不可变版本并返回写后时间。"""
    with (
        session.lock,
        session.ledger.lock,
        directories._pinned_root(session.ledger) as check_root,
        _reserve_accounts(session) as check_accounts,
    ):
        method = _method_hash()
        if method != _LOADED_METHOD_SHA256:
            raise RuntimeError("shadow calculation source changed; reload modules")
        result = _read_view(session)
        generated = _instant(result["generated_at"])
        latest, receipts = _read_archive(session.ledger, _instant(session.clock()))
        if receipts:
            _sync_file(session.ledger, _RECEIPTS, check_root)
        present, pending = {}, []
        for case in result["cases"]:
            if case.get("valuation_date") is None:
                pending.append(case)
                continue
            body = _canonical_case({**case, "method_sha256": method})
            key = _case_key(body)
            if key in present:
                raise ValueError("duplicate shadow observation identity")
            present[key] = body
        for key, previous in latest.items():
            if key not in present:
                present[key] = _missing_case(previous, method)
        _check_sources(present.values())
        archived = []
        for key, body in sorted(present.items()):
            digest = _content_hash(body)
            prior = latest.get(key)
            event = prior if prior and prior["content_sha256"] == digest else None
            if event is None:
                recorded = _instant(session.clock())
                if recorded < generated or (prior and recorded < _instant(prior["recorded_at"])):
                    raise ValueError("shadow case archive clock moved backwards")
                event = {
                    "event_id": uuid.uuid4().hex,
                    "previous_event_id": prior["event_id"] if prior else None,
                    "content_sha256": digest,
                    "generated_at": generated.isoformat(),
                    "recorded_at": recorded.isoformat(),
                    "case": body,
                }
                check_accounts()
                _check_sources((body,))
                session.ledger._append(_EVENTS, event)
                _check_sources((body,))
                _sync_file(session.ledger, _EVENTS, check_root)
                _check_sources((body,))
                latest[key] = event
            receipt = receipts.get(event["event_id"])
            if receipt is None:
                _sync_file(session.ledger, _EVENTS, check_root)
                observed = _instant(session.clock())
                if observed < _instant(event["recorded_at"]):
                    raise ValueError("shadow case receipt clock moved backwards")
                receipt = {
                    "event_id": event["event_id"],
                    "content_sha256": digest,
                    "observed_at": observed.isoformat(),
                }
                check_accounts()
                _check_sources((body,))
                session.ledger._append(_RECEIPTS, receipt)
                _check_sources((body,))
                _sync_file(session.ledger, _RECEIPTS, check_root)
                _check_sources((body,))
                receipts[event["event_id"]] = receipt
            archived.append(
                {
                    **body,
                    "label_available_at": receipt["observed_at"]
                    if body["status"] == "observed"
                    else None,
                    "archive_event_id": event["event_id"],
                    "archive_content_sha256": digest,
                    "archive_receipt_observed_at": receipt["observed_at"],
                }
            )
        now = _instant(session.clock())
        if now < generated or any(
            _instant(receipt["observed_at"]) > now for receipt in receipts.values()
        ):
            raise ValueError("shadow case archive clock moved backwards")
        if _method_hash() != method:
            raise RuntimeError("shadow calculation source changed during archive")
        _check_sources(present.values())
        check_accounts()
        check_root()
        return {
            "generated_at": now.isoformat(),
            "cases": archived,
            "pending_cases": pending,
            "errors": result["errors"],
            "label_quality": _QUALITY,
            "account_win_rate_scope": False,
            "source_authentication": "unknown",
            "independent_time_authentication": "unknown",
        }
