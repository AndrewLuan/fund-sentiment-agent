"""从暂定交易收益研究的开发折选择待观察候选。

plan_provisional_candidate 读取真实暂定案例事件、写后回执和研究运行，重建原始输入，
复用 trade_learning 的时间隔离折、trade_training 的候选拟合和日期等权频率基线及
experiment 的日期等权 Brier 指标。重跑固定输入并以浮点容差核对逐折候选概率；
候选与基线按同一折、账户、买单、基金和目标日逐例配对；返回
独立的本机暂定选择，目标为已完成非零模拟买入批次的最终净盈利概率。
本模块只读本地账本，在周期锁、账本锁和账户 SQLite 保留锁内核验输入，锁外计算，
返回前重验版本与时钟；缺少证据、样本不足或发生变化时回退频率基线。实际策略、
次日净值涨跌预测、20 笔交易提醒及正式模型授权均由各自入口管理。
"""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from . import (
    experiment,
    trade_candidate_selection,
    trade_learning,
    trade_training,
)
from . import (
    provisional_trade_cases as cases,
)
from . import (
    provisional_trade_research as research,
)
from .paper import _instant

_QUALITY = "provisional_simulated_ledger"
_TARGET = "positive_final_net_profit_among_completed_nonzero_cases"


def _source_hash():
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(trade_candidate_selection.__file__),
        Path(trade_learning.__file__),
        Path(experiment.__file__),
    ):
        raw = path.read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


_LOADED_SOURCE = _source_hash()


def _freeze(session, run_id):
    """在调用方项目锁内重建训练时输入，保留实际事件和回执身份。"""
    if not isinstance(run_id, str) or not run_id.strip() or run_id != run_id.strip():
        raise ValueError("research run identity required")
    now = _instant(session.clock())
    runs = research._read_runs(session.ledger, run_id, now)
    if not runs or runs[-1]["status"] != "completed":
        raise ValueError("completed provisional research unavailable")
    run = runs[-1]
    if (
        _source_hash() != _LOADED_SOURCE
        or research._source_hash() != research._LOADED_SOURCE_HASH
        or run["identity"]["source_sha256"] != research._LOADED_SOURCE_HASH
        or run["identity"]["environment"] != research._environment()
    ):
        raise ValueError("research or selection source changed")
    research._sync_research_archive(session.ledger)
    with cases.verified_provisional_case_snapshot(session) as refs:
        if refs != run["identity"]["case_events"]:
            raise ValueError("provisional case versions changed")
        built = cases._build_reserved(session, Path(session.paper.path).resolve(strict=True))
        latest, receipts = cases._validated_archive(session.ledger, _instant(session.clock()))
        expected = {(r["account_id"], r["buy_order_id"]): r for r in refs}
        result_cases = []
        for case in built["cases"]:
            key = (case["account_id"], case["buy_order_id"])
            ref, event = expected[key], latest[key]
            receipt = receipts[event["event_id"]]
            if (
                event["event_id"] != ref["event_id"]
                or event["content_sha256"] != ref["content_sha256"]
                or receipt["observed_at"] != ref["receipt_observed_at"]
                or research._digest(case) != event["content_sha256"]
                or _instant(receipt["observed_at"]) > _instant(run["generated_at"])
            ):
                raise ValueError("case event or receipt changed")
            result_cases.append(
                {
                    **case,
                    "label_available_at": receipt["observed_at"]
                    if case["status"] == "completed"
                    else None,
                    "archive_event_id": event["event_id"],
                    "archive_content_sha256": event["content_sha256"],
                    "archive_receipt_observed_at": receipt["observed_at"],
                }
            )
        manifest = run["result"]["case_input_manifest"]
        payload = {"generated_at": manifest["generated_at"], "cases": result_cases}
        if (
            len(result_cases) != len(refs)
            or research._digest(payload) != manifest["input_sha256"]
            or research._refs(payload) != refs
        ):
            raise ValueError("research input cannot be reconstructed")
        checked = _instant(session.clock())
        if checked < now or _instant(built["generated_at"]) > checked:
            raise ValueError("selection clock moved backwards")
        return run, payload, checked


def _score(run, payload, policy):
    """重建隔离折和基线，使用配对 OOF 计算日期等权 Brier。"""
    protocol, result = run["identity"]["protocol"], run["result"]
    prepared = trade_learning.prepare_trade_learning(
        payload, n_splits=protocol["n_splits"], min_train_samples=protocol["min_train_samples"]
    )
    if prepared["status"] != "ready" or any(
        prepared[key] != result[key] for key in ("input_sha256", "split_sha256", "folds", "groups")
    ):
        raise ValueError("development folds do not match research")
    samples, folds = prepared["samples"], prepared["folds"]
    if len(folds) != protocol["n_splits"] or any(
        not fold["usable"] or not fold["validation_indices"] for fold in folds
    ):
        raise ValueError("development folds incomplete")
    expected, priors = {}, {}
    for fold in folds:
        train, validation = fold["train_indices"], fold["validation_indices"]
        if (
            type(fold["fold"]) is not int
            or len(set(train + validation)) != len(train) + len(validation)
            or any(type(i) is not int or not 0 <= i < len(samples) for i in train + validation)
        ):
            raise ValueError("invalid fold indices")
        dates = Counter(samples[i]["target_nav_date"] for i in train)
        prior_model = DummyClassifier(strategy="prior")
        prior_model.fit(
            np.zeros((len(train), 1)),
            [samples[i]["label"] for i in train],
            sample_weight=[1 / dates[samples[i]["target_nav_date"]] for i in train],
        )
        if list(prior_model.classes_) != [0, 1]:
            raise ValueError("training fold lacks both classes")
        probability = float(prior_model.predict_proba(np.zeros((1, 1)))[0, 1])
        for i in validation:
            row = samples[i]
            key = (
                fold["fold"],
                row["account_id"],
                row["buy_order_id"],
                row["fund_code"],
                row["target_nav_date"],
            )
            if key in expected:
                raise ValueError("duplicate validation case")
            expected[key], priors[key] = row["label"], probability

    def keyed(entry):
        if entry.get("label_quality") != _QUALITY or entry.get("status") != "ok":
            raise ValueError("candidate status or quality invalid")
        if (
            len(entry["folds"]) != len(folds)
            or {item["fold"] for item in entry["folds"] if item["status"] == "ok"}
            != {item["fold"] for item in folds}
            or any(type(item["fold"]) is not int for item in entry["folds"])
        ):
            raise ValueError("candidate fold status invalid")
        rows = {}
        for row in entry["oof"]:
            key = (
                row["fold"],
                row["account_id"],
                row["buy_order_id"],
                row["fund_code"],
                row["target_nav_date"],
            )
            p, base = row["probability"], row["baseline_probability"]
            if (
                key in rows
                or key not in expected
                or type(row["fold"]) is not int
                or type(row["label"]) is not int
                or row["label"] != expected[key]
                or row.get("label_quality") != _QUALITY
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                    for value in (p, base)
                )
                or not math.isclose(base, priors[key], rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError("invalid paired validation prediction")
            rows[key] = row
        if set(rows) != set(expected):
            raise ValueError("validation case coverage mismatch")
        return rows

    base = keyed(result["baseline"])
    if any(
        not math.isclose(row["probability"], priors[key], rel_tol=1e-12, abs_tol=1e-12)
        for key, row in base.items()
    ):
        raise ValueError("baseline does not match training frequency")
    days = Counter(key[4] for key in expected)
    classes = Counter(expected.values())
    if (
        len(expected) < policy["min_cases"]
        or len(days) < policy["min_dates"]
        or min(classes.get(0, 0), classes.get(1, 0)) < policy["min_per_class"]
    ):
        raise ValueError("sample thresholds not met")

    def brier(rows):
        ordered = sorted(rows)
        return experiment._metrics(
            pd.Series([expected[key] for key in ordered]),
            np.asarray([rows[key]["probability"] for key in ordered]),
            pd.Series([key[4] for key in ordered]),
        )["brier_score"]

    baseline_score = brier(base)
    replayed = research._label_result(
        trade_training.evaluate_trade_candidates(
            payload,
            n_splits=protocol["n_splits"],
            min_train_samples=protocol["min_train_samples"],
        )
    )
    if any(
        replayed[key] != result[key] for key in ("input_sha256", "split_sha256", "folds", "groups")
    ):
        raise ValueError("replayed development folds do not match research")
    metrics, eligible = {}, []
    for name in policy["candidate_order"]:
        try:
            candidate = keyed(result["candidates"][name])
            replay_candidate = keyed(replayed["candidates"][name])
            if set(candidate) != set(replay_candidate) or any(
                not math.isclose(
                    row["probability"],
                    replay_candidate[key]["probability"],
                    rel_tol=1e-10,
                    abs_tol=1e-12,
                )
                for key, row in candidate.items()
            ):
                raise ValueError("candidate predictions do not match replay")
            score = brier(candidate)
            improvement = baseline_score - score
            status = (
                "eligible" if improvement >= policy["min_brier_improvement"] else "below_threshold"
            )
            metrics[name] = dict(
                status=status, brier=score, baseline_brier=baseline_score, improvement=improvement
            )
            if status == "eligible":
                eligible.append((improvement, name))
        except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
            metrics[name] = dict(status="failed", reason=str(exc))
    best = max((gain for gain, _ in eligible), default=None)
    selected = next(
        (name for name in policy["candidate_order"] if (best, name) in eligible), "baseline"
    )
    return selected, metrics


def plan_provisional_candidate(session, run_id, policy):
    """基于冻结的暂定研究返回候选计划；输入改变时返回基线和原因。"""
    policy = json.loads(json.dumps(policy, ensure_ascii=False, allow_nan=False))
    trade_candidate_selection.plan_candidate({}, policy, {}, [])
    output = dict(
        evaluation_mode="development_only",
        status="provisional",
        label_quality=_QUALITY,
        probability_target=_TARGET,
        formal_model_authorization=False,
        selected="baseline",
        policy=policy,
        policy_sha256=research._digest(policy),
        run_id=run_id,
        candidates={},
        reasons=[],
    )
    try:
        with session.lock, session.ledger.lock:
            run, payload, started = _freeze(session, run_id)
        selected, metrics = _score(run, payload, policy)
        with session.lock, session.ledger.lock:
            current, current_payload, checked = _freeze(session, run_id)
            if checked < started or current != run or current_payload != payload:
                raise ValueError("research input changed during selection")
            output.update(
                selected=selected,
                candidates=metrics,
                research_event_id=run["event_id"],
                research_attempt=run["attempt"],
                checked_at=checked.isoformat(),
                selector_sha256=_LOADED_SOURCE,
            )
            if selected == "baseline":
                output["reasons"].append("no eligible candidate")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, ArithmeticError) as exc:
        output["reasons"].append(f"verification_failed: {type(exc).__name__}: {exc}")
    return output
