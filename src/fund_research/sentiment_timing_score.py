# 功能概述：只读计算具有事前输入和写后持久化时间证据的舆情预测评分。
# 主要职责：复用原账本报告与真实意图核验；分别展示原始评分、时间身份和合格子集。
# 代码库关系：项目锁、账本锁和 PaperStore 只读 SQLite 事务内取一致视图，结束前重验；
# 验证意图、预测快照解析环境和结算绑定，历史或直接登记预测保持未知。
# 输入输出与副作用：接收包含 lock、ledger、paper、clock 的前向会话；仅读取，不回填预测、
# 不发出交易提醒。来源真实性未知，推理为调用者声明；本地数据同步回滚与绕锁修改不认证。
# observed_at 位于只读事务内全部依赖复验之后，结果描述该受检快照；释放后的改变不计入。

import json
import math
import sqlite3
import stat
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, mean_absolute_error

from . import forward_cycle_registry as cycles
from . import sentiment_forecast_intent as intents
from .ledger import _forecast_snapshot_history
from .models import Forecast, ForecastInput
from .paper import _instant
from .settlement_input_registry import _source_material


def _paper_identity(paper):
    path = Path(paper.path).absolute()
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.resolve(strict=True) != path:
        raise ValueError("paper database identity unavailable")
    return path, (info.st_dev, info.st_ino)


def _validate_accounts_schema(db):
    """核对 PaperStore 账户表及主键；传入连接需处于调用者的 SQLite 快照中。"""
    table = db.execute("SELECT type,sql FROM main.sqlite_master WHERE name='accounts'").fetchone()
    expected_ddl = "CREATETABLEACCOUNTS(IDTEXTPRIMARYKEY,STATETEXTNOTNULL)"
    columns = db.execute("PRAGMA main.table_xinfo('accounts')").fetchall()
    indexes = db.execute("PRAGMA main.index_list('accounts')").fetchall()
    primary = [row for row in indexes if len(row) >= 5 and row[3] == "pk"]
    if (
        table is None
        or table[0] != "table"
        or not isinstance(table[1], str)
        or "".join(table[1].split()).upper() != expected_ddl
        or columns != [(0, "id", "TEXT", 0, None, 1, 0), (1, "state", "TEXT", 1, None, 0, 0)]
        or db.execute(
            "SELECT 1 FROM main.sqlite_master WHERE type='trigger' "
            "AND tbl_name='accounts' COLLATE NOCASE LIMIT 1"
        ).fetchone()
        or db.execute("PRAGMA main.foreign_key_list('accounts')").fetchall()
        or len(primary) != 1
        or primary[0][2] != 1
        or primary[0][4] != 0
    ):
        raise ValueError("paper accounts schema or primary key mismatch")
    parts = db.execute("SELECT * FROM pragma_index_xinfo(?)", (primary[0][1],)).fetchall()
    if [(r[2], r[3], r[4]) for r in parts if r[5] == 1] != [("id", 0, "BINARY")]:
        raise ValueError("paper accounts schema or primary key mismatch")
    for index in indexes:
        if len(index) < 5:
            raise ValueError("paper accounts schema or primary key mismatch")
        if not index[2] or index[3] == "pk":
            continue
        parts = db.execute("SELECT * FROM pragma_index_xinfo(?)", (index[1],)).fetchall()
        keys = [row for row in parts if row[5] == 1]
        if (
            index[4] != 0
            or not keys
            or any(row[1] < 0 or row[2] not in {"id", "state"} for row in keys)
            or ("id", "BINARY") not in {(row[2], row[4]) for row in keys}
        ):
            raise ValueError("paper accounts schema or primary key mismatch")


def _account_state(raw):
    """只接受无重复键、无非有限数字的账户状态 JSON。"""
    if not isinstance(raw, str):
        raise ValueError("paper account state unavailable")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate paper account JSON key")
            result[key] = value
        return result

    def invalid_constant(_value):
        raise ValueError("nonfinite paper account JSON value")

    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("nonfinite paper account JSON value")
        return result

    state = json.loads(
        raw, object_pairs_hook=pairs, parse_constant=invalid_constant, parse_float=finite_float
    )
    if not isinstance(state, dict):
        raise ValueError("paper account state unavailable")
    return state


def _account_view(db):
    _validate_accounts_schema(db)
    accounts = db.execute("SELECT id, state FROM accounts ORDER BY id").fetchall()
    requests = db.execute(
        "SELECT account, request, payload, order_id FROM requests ORDER BY account, request"
    ).fetchall()
    seen = set()
    for account_id, raw in accounts:
        if (
            not isinstance(account_id, str)
            or not account_id.strip()
            or account_id != account_id.strip()
            or account_id in seen
            or _account_state(raw).get("account_id") != account_id
        ):
            raise ValueError("paper account identity unavailable or ambiguous")
        seen.add(account_id)
    if "sentiment" not in seen:
        raise ValueError("sentiment account unavailable")
    return accounts, requests


def _logical_key(request):
    return (request.fund_code, str(request.target_nav_date), request.method_id, request.mode)


def _check_account_cycle(view, cycle):
    accounts, _ = view
    states = dict(accounts)
    try:
        state = _account_state(states["sentiment"])
        policy = state["policy"]
        context = cycle["context"]
        guard = cycle["event"]["guard"]
        guard_accounts_valid = all(
            _account_state(states[key]).get("account_id") == key for key in guard["account_ids"]
        )
        if (
            not isinstance(state, dict)
            or state.get("account_id") != "sentiment"
            or not isinstance(policy, dict)
            or policy.get("funds") != sorted(context["funds"])
            or policy.get("rules") != context["funds"]
            or {k: policy.get(k) for k in ("buy_threshold", "sell_threshold")}
            != context["thresholds"]
            or not set(guard["account_ids"]) <= set(states)
            or not guard_accounts_valid
        ):
            raise ValueError("sentiment account identity or cycle policy mismatch")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("sentiment account identity or cycle policy mismatch") from exc


def _groups(cases):
    groups = {}
    for method_id in sorted({case["forecast"]["method_id"] for case in cases}):
        members = [case for case in cases if case["forecast"]["method_id"] == method_id]
        paired = [case for case in members if case["feedback_status"] in ("correct", "incorrect")]
        group = dict(
            issued=len(members),
            settled=len(paired),
            pending=len(members) - len(paired),
            settlement_coverage=len(paired) / len(members),
            brier_score=None,
            direction_accuracy=None,
            return_mae=None,
        )
        if paired:
            days = pd.Series([case["forecast"]["target_nav_date"] for case in paired])
            weights = 1 / days.map(days.value_counts()).to_numpy()
            actual = [case["y_up"] for case in paired]
            probability = [case["forecast"]["p_up"] for case in paired]
            group.update(
                brier_score=float(brier_score_loss(actual, probability, sample_weight=weights)),
                direction_accuracy=float(
                    accuracy_score(actual, np.asarray(probability) >= 0.5, sample_weight=weights)
                ),
                target_dates=int(days.nunique()),
            )
            magnitude = [c for c in paired if c["forecast"]["predicted_return"] is not None]
            if magnitude:
                dates = pd.Series([c["forecast"]["target_nav_date"] for c in magnitude])
                group["return_mae"] = float(
                    mean_absolute_error(
                        [c["latest_outcome"]["actual_return"] for c in magnitude],
                        [c["forecast"]["predicted_return"] for c in magnitude],
                        sample_weight=1 / dates.map(dates.value_counts()).to_numpy(),
                    )
                )
        groups[method_id] = group
    return groups


def score_sentiment_timing(session):
    """复核同一账户和账本视图，返回原始评分及具备严格时序证明的评分。"""
    with session.lock, session.ledger.lock:
        ledger, paper = session.ledger, session.paper
        started = _instant(session.clock())
        path, identity = _paper_identity(paper)
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        ) as db:
            version = db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            try:
                before = _account_view(db)
                account_error = None
            except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
                before = None
                account_error = str(exc) or type(exc).__name__
            raw = ledger.forecast_report()
            methods = ledger.records("methods")
            method_counts = Counter(row["method_id"] for row in methods)
            method_names = {row["method_id"]: row["name"] for row in methods}
            raw_events = ledger._read(intents._EVENTS)
            event_keys = {}
            try:
                for event in raw_events:
                    request = ForecastInput.model_validate(event["request"])
                    event_keys.setdefault(_logical_key(request), []).append(event["intent_id"])
            except (KeyError, TypeError, ValueError):
                event_keys = None
            statuses, verified_cases, checks = [], [], []
            for case in raw["cases"]:
                prediction = Forecast.model_validate(case["forecast"])
                if (
                    prediction.mode != "forward"
                    or method_names.get(prediction.method_id) == "pooled_recent_up_frequency"
                ):
                    continue
                ids = [] if event_keys is None else event_keys.get(_logical_key(prediction), [])
                status, reason = (
                    "unknown",
                    account_error or "forecast intent unavailable or ambiguous",
                )
                proof = None
                if (
                    before is not None
                    and method_counts[prediction.method_id] == 1
                    and len(ids) == 1
                ):
                    try:
                        if prediction.snapshot_parser is None:
                            raise ValueError("forecast parser identity unavailable")
                        _forecast_snapshot_history(ledger, prediction, session.clock())
                        proof = intents.verify_forecast_prediction(
                            ledger, paper, intent_id=ids[0], prediction_id=prediction.prediction_id
                        )
                        cycle = cycles.read_cycle(ledger, proof["intent"]["event"]["cycle_id"])
                        _check_account_cycle(before, cycle)
                        verdict = proof["authenticated_timing_score_eligibility"]
                        if verdict == "late":
                            status, reason = "late", "forecast persistence after deadline"
                        elif verdict == "eligible_if_other_checks_pass":
                            if _instant(
                                proof["persistence_observation"]["observed_at"]
                            ) <= _instant(prediction.issued_at):
                                raise ValueError(
                                    "forecast and persistence strict order unavailable"
                                )
                            input_started = proof["intent"]["input_bundle"]["event"]["recorded_at"]
                            if (
                                cycles.cycle_order_authentication(cycle, input_started)
                                != "recorded_before"
                            ):
                                raise ValueError("cycle and input strict order unavailable")
                            outcome = case["latest_outcome"]
                            if (
                                outcome
                                and case["settlement_verification"]["status"]
                                != "recomputed_current_environment"
                            ):
                                raise ValueError("settlement verification unavailable")
                            status, reason = "eligible", None
                            verified_cases.append(case)
                        else:
                            reason = "cycle and input strict order or persistence unavailable"
                        checks.append((ids[0], prediction.prediction_id, proof))
                    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                        reason = str(exc) or type(exc).__name__
                statuses.append(
                    dict(prediction_id=prediction.prediction_id, status=status, reason=reason)
                )
            for intent_id, prediction_id, proof in checks:
                if (
                    intents.verify_forecast_prediction(
                        ledger, paper, intent_id=intent_id, prediction_id=prediction_id
                    )
                    != proof
                ):
                    raise ValueError("forecast proof changed during scoring")
            ending_report = ledger.forecast_report()
            if raw["score"] != ending_report["score"] or raw["cases"] != ending_report["cases"]:
                raise ValueError("forecast report changed during scoring")
            status_by_id = {row["prediction_id"]: row for row in statuses}
            for case in raw["cases"]:
                prediction = Forecast.model_validate(case["forecast"])
                if status_by_id.get(prediction.prediction_id, {}).get("status") not in {
                    "eligible",
                    "late",
                }:
                    continue
                try:
                    frozen = prediction.snapshot_parser.model_dump(mode="json")
                    if _source_material()[1] != frozen:
                        raise ValueError("forecast parser environment changed during scoring")
                    _forecast_snapshot_history(ledger, prediction, session.clock())
                    if _source_material()[1] != frozen:
                        raise ValueError("forecast parser environment changed during scoring")
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    status_by_id[prediction.prediction_id].update(
                        status="unknown", reason=str(exc) or type(exc).__name__
                    )
                    if case in verified_cases:
                        verified_cases.remove(case)
            try:
                final_environment = _source_material()[1]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                final_environment = None
            for case in raw["cases"]:
                prediction = Forecast.model_validate(case["forecast"])
                status = status_by_id.get(prediction.prediction_id)
                if (
                    status
                    and status["status"] in {"eligible", "late"}
                    and final_environment != prediction.snapshot_parser.model_dump(mode="json")
                ):
                    status.update(
                        status="unknown",
                        reason="forecast parser environment changed during scoring",
                    )
                    if case in verified_cases:
                        verified_cases.remove(case)
            try:
                account_unchanged = before is not None and _account_view(db) == before
            except (sqlite3.Error, ValueError, TypeError, KeyError):
                account_unchanged = False
            try:
                account_unchanged = account_unchanged and _paper_identity(paper) == (path, identity)
            except (OSError, ValueError):
                account_unchanged = False
            account_unchanged = (
                db.execute("PRAGMA data_version").fetchone()[0] == version and account_unchanged
            )
            observed_at = _instant(session.clock())
            if observed_at < started:
                raise ValueError("scoring clock moved backwards")
            db.rollback()
            try:
                account_unchanged = account_unchanged and _paper_identity(paper) == (path, identity)
            except (OSError, ValueError):
                account_unchanged = False
            account_unchanged = (
                db.execute("PRAGMA data_version").fetchone()[0] == version and account_unchanged
            )
            if not account_unchanged:
                for status in statuses:
                    if status["status"] in {"eligible", "late"}:
                        status.update(
                            status="unknown", reason="paper account changed during scoring"
                        )
                verified_cases.clear()
            finished = _instant(session.clock())
            if finished < observed_at:
                raise ValueError("scoring clock moved backwards")
            return dict(
                observed_at=observed_at.isoformat(),
                raw_legacy=raw,
                prediction_timing=statuses,
                timing_verified=dict(groups=_groups(verified_cases), cases=verified_cases),
                source_authentication="unknown",
                inference_authentication="caller_declared",
                account_view_status="stable" if account_unchanged else "unknown",
                account_view_scope="sqlite_snapshot_at_observed_at",
                account_policy_authentication="current_content_only",
                whole_ledger_rollback="unknown",
                alert_authorized=False,
            )
