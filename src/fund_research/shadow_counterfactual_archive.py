"""归档固定期限影子标签，并按训练截止读取可复核版本。

archive_scenario 调用只读资金审计，将本机观察结果追加为按场景串联的不可变
版本；事件同步后记录实际写后观察，再同步回执并记录确认。相同内容复用原版，
后续 unknown、延迟或证据修订产生新版本并保留旧版。未确认回执不会被追认为
训练样本；缺失回执可在重新验证当前输入后以恢复时刻写入。

training_cases 只返回当前仍可复核、正负非零且确认时间严格早于训练截止的
最新版本。两入口均在周期和 Ledger 锁内复核影子数据库绑定、状态哈希和原始
净值文件；训练读取在账户保留锁内固定全部纳入样本。样本为本机暂定模拟账本，
公司行为覆盖、来源真实性和独立时钟保持 unknown；回执最终持久化时序独立
认证仍未知。本模块不训练、不调用模型或行情接口、不改变账户和历史版本。
"""

import hashlib
import importlib.metadata
import json
import re
import sys
import uuid
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path

from . import ledger_net_audit, paper, trusted_model_bytes
from . import paired_portfolio_protocol as directories
from . import provisional_comparison_registry as registry
from . import provisional_paired_refresh as nav_batches
from . import provisional_trade_cases as cases
from . import sentiment_forecast_intent as forecasts
from . import shadow_counterfactual_audit as audit
from . import shadow_counterfactual_exit as exits
from . import shadow_counterfactual_protocol as plans
from . import shadow_counterfactual_scenario as scenarios
from . import versioned_nav_store as versions
from .paper import _instant

_EVENTS = "shadow_counterfactual_case_events"
_RECEIPTS = "shadow_counterfactual_case_receipts"
_CONFIRMATIONS = "shadow_counterfactual_case_confirmations"
_QUALITY = "provisional_shadow_registered_ledger"
_CASE_SCHEMA = "shadow_counterfactual_case_v1"
# 已发表的版本只用固定目标文字校验；新增目标应增加版本，保留既有映射。
_CASE_TARGETS = {
    "legacy_v0": "positive_final_net_profit_fixed_holding_sessions_among_completed_nonzero_cases",
    "shadow_counterfactual_case_v1": "positive_final_net_profit_fixed_holding_sessions_among_completed_nonzero_cases",
}
_CASE_QUALITIES = {
    "legacy_v0": "provisional_shadow_registered_ledger",
    "shadow_counterfactual_case_v1": "provisional_shadow_registered_ledger",
}


def _source_hash():
    digest = hashlib.sha256()
    raw = Path(__file__).read_bytes()
    digest.update(len(raw).to_bytes(8, "big"))
    digest.update(raw)
    for module in (
        audit,
        ledger_net_audit,
        exits,
        scenarios,
        plans,
        nav_batches,
        versions,
        paper,
        forecasts,
        trusted_model_bytes,
        registry,
        directories,
        cases,
    ):
        raw = Path(module.__file__).read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    environment = {
        name: importlib.metadata.version(name)
        for name in ("pydantic", "numpy", "pandas", "exchange-calendars")
    }
    environment["python"] = sys.version
    digest.update(json.dumps(environment, sort_keys=True).encode())
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def _canonical(result, method, *, case_schema=_CASE_SCHEMA):
    """移除观察时间，保留影响目标、收益及证明的完整内容。"""
    if result.get("status") not in {"observed", "unknown", "excluded_delayed"}:
        raise ValueError("invalid counterfactual audit status")
    if case_schema not in _CASE_TARGETS:
        raise ValueError("unknown counterfactual case schema")
    if not isinstance(method, str) or re.fullmatch(r"[a-f0-9]{64}", method) is None:
        raise ValueError("invalid counterfactual archive method")
    body = {key: value for key, value in result.items() if key != "observed_at"}
    body["archive_method_sha256"] = method
    if case_schema != "legacy_v0":
        body["case_schema_version"] = case_schema
    if body["status"] == "observed":
        net = Decimal(str(body["accounting"]["net_profit"]))
        if not net.is_finite():
            raise ValueError("invalid counterfactual net profit")
        expected_label = "positive" if net > 0 else "negative" if net < 0 else "zero"
        if (
            body.get("label_quality") != _CASE_QUALITIES[case_schema]
            or body.get("label") != expected_label
            or body.get("binary_label")
            != {"positive": 1, "negative": 0, "zero": None}[body["label"]]
            or (body["binary_label"] is not None and type(body["binary_label"]) is not int)
            or body.get("label_target") != _CASE_TARGETS[case_schema]
            or body.get("archive_required_for_training") is not True
            or body.get("reason") is not None
            or body.get("label_available_at") is not None
            or body.get("included_in_account_win_rate") is not False
            or body.get("corporate_action_coverage") != "unknown"
            or body.get("independent_time_authentication") != "unknown"
        ):
            raise ValueError("invalid counterfactual observed case")
    elif body.get("label") is not None or body.get("binary_label") is not None:
        raise ValueError("unobserved case cannot have label")
    return body


def _records(ledger, now):
    latest, by_id, receipts, confirmations = {}, {}, {}, {}
    for event in ledger._read(_EVENTS):
        try:
            uuid.UUID(event["event_id"])
            case = event["case"]
            key = case["scenario_key"]
            if (
                set(event)
                != {
                    "event_id",
                    "previous_event_id",
                    "case",
                    "case_sha256",
                    "generated_at",
                    "recorded_at",
                    "event_sha256",
                }
                or not isinstance(key, str)
                or re.fullmatch(r"[a-f0-9]{64}", key) is None
                or event["event_id"] in by_id
                or event["previous_event_id"]
                != (latest[key]["event_id"] if key in latest else None)
                or event["case_sha256"] != directories._digest(case)
                or event["event_sha256"]
                != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
                or case
                != _canonical(
                    {
                        k: v
                        for k, v in case.items()
                        if k not in {"archive_method_sha256", "case_schema_version"}
                    },
                    case["archive_method_sha256"],
                    case_schema=case.get("case_schema_version", "legacy_v0"),
                )
                or not _instant(event["generated_at"]) <= _instant(event["recorded_at"]) <= now
                or (
                    key in latest
                    and _instant(event["recorded_at"]) < _instant(latest[key]["recorded_at"])
                )
                or (
                    key in latest
                    and _instant(event["generated_at"]) < _instant(latest[key]["recorded_at"])
                )
            ):
                raise ValueError("invalid case version")
            latest[key] = event
            by_id[event["event_id"]] = event
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
            raise ValueError("invalid counterfactual case version chain") from exc
    for receipt in ledger._read(_RECEIPTS):
        try:
            event = by_id[receipt["event_id"]]
            if (
                set(receipt)
                != {"event_id", "event_sha256", "case_sha256", "observed_at", "receipt_sha256"}
                or receipt["event_id"] in receipts
                or receipt["event_sha256"] != event["event_sha256"]
                or receipt["case_sha256"] != event["case_sha256"]
                or receipt["receipt_sha256"]
                != directories._digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                or not _instant(event["recorded_at"]) <= _instant(receipt["observed_at"]) <= now
            ):
                raise ValueError("invalid case observation")
            receipts[receipt["event_id"]] = receipt
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid counterfactual case receipt") from exc
    for confirmation in ledger._read(_CONFIRMATIONS):
        try:
            event = by_id[confirmation["event_id"]]
            receipt = receipts[event["event_id"]]
            if (
                set(confirmation)
                != {
                    "event_id",
                    "event_sha256",
                    "receipt_sha256",
                    "confirmed_at",
                    "confirmation_sha256",
                }
                or event["event_id"] in confirmations
                or confirmation["event_sha256"] != event["event_sha256"]
                or confirmation["receipt_sha256"] != receipt["receipt_sha256"]
                or confirmation["confirmation_sha256"]
                != directories._digest(
                    {k: v for k, v in confirmation.items() if k != "confirmation_sha256"}
                )
                or not _instant(receipt["observed_at"])
                <= _instant(confirmation["confirmed_at"])
                <= now
            ):
                raise ValueError("invalid case confirmation")
            confirmations[event["event_id"]] = confirmation
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid counterfactual case confirmation") from exc
    return latest, receipts, confirmations


def _sync_existing(ledger, maps, check):
    for name, records in zip((_EVENTS, _RECEIPTS, _CONFIRMATIONS), maps, strict=True):
        if records:
            registry._sync(ledger, name, check)


def _verify_sources(session, body):
    """复核目标净值原文件与已登记版本，不声称外部来源认证。"""
    if body["status"] != "observed":
        return
    _, latest, _ = versions._validate_chain(session.ledger)
    for kind, day in (("buy", body["target_nav_date"]), ("sell", body["sell_execution_date"])):
        proof = body["nav_proofs"][kind]
        trusted_model_bytes.read_bytes(
            session.root / "nav-captures" / "snapshots", proof["snapshot_sha256"]
        )
        trusted_model_bytes.read_bytes(
            session.root / "nav-captures" / proof["batch_id"], proof["manifest_sha256"]
        )
        version = latest.get((body["fund_code"], day))
        if version is None or version["version_id"] != proof["version_id"]:
            raise ValueError("counterfactual NAV version changed")


def _bound_state(session, event, stack):
    """固定当前场景库及账户状态，供写入或训练快照期间重核。"""
    now = _instant(session.clock())
    scene_events, _, bindings, _, _ = scenarios._read(session.ledger, now)
    scene = scene_events.get(event["case"]["scenario_key"])
    binding = bindings.get(event["case"]["scenario_key"])
    if (
        scene is None
        or binding is None
        or scene["event_sha256"] != event["case"]["scenario_event_sha256"]
    ):
        raise ValueError("counterfactual scenario binding changed")
    path = session.root / "shadow-counterfactual" / f"{scene['scenario_id']}.sqlite3"
    db, check_db = stack.enter_context(scenarios._bound_database(path, binding, write=True))
    row = db.execute("SELECT state FROM accounts WHERE id=?", (scene["scenario_id"],)).fetchone()
    if row is None or directories._digest(json.loads(row[0])) != event["case"]["state_sha256"]:
        raise ValueError("counterfactual account state changed")
    if audit._store_fingerprint(db, scene["scenario_id"]) != event["case"]["store_sha256"]:
        raise ValueError("counterfactual store snapshot changed")
    check_db()
    return check_db


def archive_scenario(session, *, scenario_key, fresh_review=False):
    """保存当前版本；显式 fresh_review 可重审有回执但无确认的旧版。"""
    if type(fresh_review) is not bool:
        raise ValueError("fresh_review must be boolean")
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        if _source_hash() != _LOADED_SOURCE:
            raise RuntimeError("counterfactual archive source changed; reload modules")
        result = audit.audit_scenario(session, scenario_key=scenario_key)
        generated = _instant(result.get("observed_at") or session.clock())
        body = _canonical(result, _LOADED_SOURCE)
        latest, receipts, confirmations = _records(session.ledger, _instant(session.clock()))
        _sync_existing(session.ledger, (latest, receipts, confirmations), check)
        prior = latest.get(scenario_key)
        with ExitStack() as stack:
            if body["status"] == "observed":
                stack.enter_context(cases._reserve_account(session))
                checker = _bound_state(session, {"case": body}, stack)
                _verify_sources(session, body)
            else:

                def checker():
                    return None

            event = prior if prior and prior["case_sha256"] == directories._digest(body) else None
            if (
                event is not None
                and event["event_id"] in receipts
                and event["event_id"] not in confirmations
            ):
                if not fresh_review:
                    raise ValueError(
                        "unconfirmed counterfactual case receipt requires fresh_review"
                    )
                if generated <= _instant(receipts[event["event_id"]]["observed_at"]):
                    raise ValueError("fresh review must be observed after prior receipt")
                event = None
            if event is None:
                recorded = _instant(session.clock())
                if recorded < generated or (prior and generated < _instant(prior["recorded_at"])):
                    raise ValueError("counterfactual case clock moved backwards")
                event = {
                    "event_id": uuid.uuid4().hex,
                    "previous_event_id": prior["event_id"] if prior else None,
                    "case": body,
                    "case_sha256": directories._digest(body),
                    "generated_at": generated.isoformat(),
                    "recorded_at": recorded.isoformat(),
                }
                event["event_sha256"] = directories._digest(event)
                checker()
                _verify_sources(session, body)
                session.ledger._append(_EVENTS, event)
                registry._sync(session.ledger, _EVENTS, check)
                checker()
                _verify_sources(session, body)
            receipt = receipts.get(event["event_id"])
            confirmation = confirmations.get(event["event_id"])
            if receipt is not None and confirmation is None:
                raise ValueError("unconfirmed counterfactual case receipt cannot be recovered")
            if receipt is None:
                observed = _instant(session.clock())
                if observed < _instant(event["recorded_at"]):
                    raise ValueError("counterfactual case observation moved backwards")
                receipt = {
                    "event_id": event["event_id"],
                    "event_sha256": event["event_sha256"],
                    "case_sha256": event["case_sha256"],
                    "observed_at": observed.isoformat(),
                }
                receipt["receipt_sha256"] = directories._digest(receipt)
                checker()
                _verify_sources(session, body)
                session.ledger._append(_RECEIPTS, receipt)
                registry._sync(session.ledger, _RECEIPTS, check)
                checker()
                _verify_sources(session, body)
                confirmed = _instant(session.clock())
                if confirmed < observed:
                    raise ValueError("counterfactual case confirmation moved backwards")
                confirmation = {
                    "event_id": event["event_id"],
                    "event_sha256": event["event_sha256"],
                    "receipt_sha256": receipt["receipt_sha256"],
                    "confirmed_at": confirmed.isoformat(),
                }
                confirmation["confirmation_sha256"] = directories._digest(confirmation)
                session.ledger._append(_CONFIRMATIONS, confirmation)
                registry._sync(session.ledger, _CONFIRMATIONS, check)
            checker()
            _verify_sources(session, body)
            if _source_hash() != _LOADED_SOURCE:
                raise RuntimeError("counterfactual archive source changed during write")
            check()
            return {
                "event": event,
                "receipt": receipt,
                "confirmation": confirmation,
                "label_available_at": confirmation["confirmed_at"]
                if body["status"] == "observed" and body["binary_label"] is not None
                else None,
                "created": event is not prior,
                "independent_time_authentication": "unknown",
            }


def training_cases(session, *, training_cutoff):
    """只返回当前仍可复核且确认时刻严格早于训练截止的最新正负版本。"""
    cutoff = _instant(training_cutoff)
    with session.lock, session.ledger.lock, directories._pinned_root(session.ledger) as check:
        now = _instant(session.clock())
        if cutoff > now:
            raise ValueError("training cutoff is in the future")
        if _source_hash() != _LOADED_SOURCE:
            raise RuntimeError("counterfactual archive source changed; reload modules")
        latest, receipts, confirmations = _records(session.ledger, now)
        _sync_existing(session.ledger, (latest, receipts, confirmations), check)
        candidates, excluded = [], []
        for key, event in sorted(latest.items()):
            body = event["case"]
            receipt, confirmation = (
                receipts.get(event["event_id"]),
                confirmations.get(event["event_id"]),
            )
            if body["status"] != "observed" or body["binary_label"] is None:
                excluded.append({"scenario_key": key, "reason": "not_binary_observed"})
            elif receipt is None or confirmation is None:
                excluded.append({"scenario_key": key, "reason": "receipt_or_confirmation_missing"})
            elif _instant(confirmation["confirmed_at"]) >= cutoff:
                excluded.append(
                    {"scenario_key": key, "reason": "label_not_available_before_cutoff"}
                )
            elif body.get("case_schema_version", "legacy_v0") != _CASE_SCHEMA:
                excluded.append({"scenario_key": key, "reason": "archive_schema_changed"})
            elif body["archive_method_sha256"] != _LOADED_SOURCE:
                excluded.append({"scenario_key": key, "reason": "archive_method_changed"})
            else:
                current = audit.audit_scenario(session, scenario_key=key)
                if directories._digest(_canonical(current, _LOADED_SOURCE)) != event["case_sha256"]:
                    excluded.append(
                        {"scenario_key": key, "reason": "current_audit_changed_or_unknown"}
                    )
                else:
                    candidates.append((event, receipt, confirmation))
        samples = []
        with ExitStack() as stack:
            if candidates:
                stack.enter_context(cases._reserve_account(session))
            checkers = []
            for event, receipt, confirmation in candidates:
                try:
                    checker = _bound_state(session, event, stack)
                    _verify_sources(session, event["case"])
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    excluded.append(
                        {
                            "scenario_key": event["case"]["scenario_key"],
                            "reason": f"current_proof_unavailable: {exc}",
                        }
                    )
                    continue
                checkers.append(checker)
                samples.append(
                    {
                        "case": event["case"],
                        "label": event["case"]["binary_label"],
                        "label_available_at": confirmation["confirmed_at"],
                        "event_id": event["event_id"],
                        "case_sha256": event["case_sha256"],
                        "receipt_sha256": receipt["receipt_sha256"],
                        "confirmation_sha256": confirmation["confirmation_sha256"],
                    }
                )
            for checker in checkers:
                checker()
            for event, _, _ in candidates:
                if any(row["event_id"] == event["event_id"] for row in samples):
                    _verify_sources(session, event["case"])
            check()
            return {
                "training_cutoff": cutoff.isoformat(),
                "samples": samples,
                "excluded": excluded,
                "archive_scope": "latest_locally_archived_scenarios",
                "label_quality": _QUALITY,
                "corporate_action_coverage": "unknown",
                "source_authentication": "unknown",
                "independent_time_authentication": "unknown",
                "formal_model_authorization": False,
            }
