"""依据冻结的开发折结果和显式策略生成暂定候选选择计划。

plan_candidate 校验 trade_research 运行身份、结果哈希及候选与基线的逐例配对，
按目标日期等权重算 Brier 分数和样本门槛。结果仅为 development_only、provisional
计划；失败回退 baseline。函数不读取账本、不训练或加载模型，也不推广交易策略。
调用方须持锁验证 Ledger 事件链和最新状态；单独输入不能证明研究结果仍然有效。
"""

import math
from collections import Counter
from datetime import date

from .paper import _instant
from .trade_learning import prepare_trade_learning
from .trade_research import _digest


def plan_candidate(run, policy, case_output, case_events):
    """应用明确策略；返回候选/基线、逐项原因和输入身份。"""
    required = {
        "min_cases",
        "min_dates",
        "min_per_class",
        "min_brier_improvement",
        "candidate_order",
        "evaluation_mode",
        "status",
    }
    if not isinstance(policy, dict) or set(policy) != required:
        raise ValueError("explicit complete selection policy required")
    if policy["evaluation_mode"] != "development_only" or policy["status"] != "provisional":
        raise ValueError("policy must be provisional development-only")
    for key in ("min_cases", "min_dates", "min_per_class"):
        if type(policy[key]) is not int or policy[key] < 1:
            raise ValueError("invalid sample threshold")
    delta = policy["min_brier_improvement"]
    if (
        isinstance(delta, bool)
        or not isinstance(delta, (int, float))
        or not math.isfinite(delta)
        or delta < 0
    ):
        raise ValueError("invalid improvement threshold")
    order = policy["candidate_order"]
    if (
        not isinstance(order, list)
        or not order
        or len(order) != len(set(order))
        or any(not isinstance(x, str) or not x for x in order)
    ):
        raise ValueError("invalid candidate order")
    output = dict(
        evaluation_mode="development_only",
        status="provisional",
        selected="baseline",
        policy=policy.copy(),
        policy_sha256=_digest(policy),
        run_id=None,
        candidates={},
        reasons=[],
    )
    try:
        if (
            _digest(run["identity"]) != run["run_id"]
            or _digest(run["result"]) != run["result_sha256"]
        ):
            raise ValueError("run or result hash mismatch")
        output["run_id"] = run["run_id"]
        result = run["result"]
        started = _instant(run["generated_at"])
        if _instant(case_output["generated_at"]) > started or started > _instant(
            run["recorded_at"]
        ):
            raise ValueError("invalid research time sequence")
        if (
            run["status"] != "completed"
            or run["identity"]["protocol"]["evaluation_mode"] != "development_only"
            or result["evaluation_mode"] != "development_only"
            or result["preparation_status"] != "ready"
        ):
            raise ValueError("run is not completed development-only evaluation")
        refs = run["identity"]["case_events"]
        accounts = run["identity"]["protocol"]["account_ids"]
        if (
            not isinstance(accounts, list)
            or not accounts
            or any(x not in ("frequency", "sentiment") for x in accounts)
            or len(accounts) != len(set(accounts))
            or any(ref["account_id"] not in accounts for ref in refs)
        ):
            raise ValueError("invalid protocol accounts")
        if not isinstance(case_events, list) or len(case_events) != len(refs):
            raise ValueError("case event references mismatch")
        events = {event["event_id"]: event for event in case_events}
        if len(events) != len(case_events):
            raise ValueError("duplicate case event")
        for ref in refs:
            event = events[ref["event_id"]]
            if (
                any(
                    event[k] != ref[k]
                    for k in ("event_id", "content_sha256", "account_id", "buy_order_id")
                )
                or _digest(event["case"]) != ref["content_sha256"]
                or event["case"]["account_id"] != event["account_id"]
                or event["case"]["buy_order_id"] != event["buy_order_id"]
                or _instant(event["generated_at"]) > _instant(event["recorded_at"])
                or _instant(event["recorded_at"]) > started
            ):
                raise ValueError("case event content mismatch")
        if [event["case"] for event in case_events] != case_output["cases"]:
            raise ValueError("case output and events mismatch")
        protocol = run["identity"]["protocol"]
        prepared = prepare_trade_learning(
            case_output,
            n_splits=protocol["n_splits"],
            min_train_samples=protocol["min_train_samples"],
        )
        if (
            any(
                result[k] != prepared[k]
                for k in ("input_sha256", "split_sha256", "folds", "groups")
            )
            or prepared["status"] != "ready"
        ):
            raise ValueError("reconstructed development split mismatch")
        folds = result["folds"]
        if (
            not isinstance(folds, list)
            or len(folds) != run["identity"]["protocol"]["n_splits"]
            or not all(f["usable"] for f in folds)
            or any(
                type(f["fold"]) is not int
                or any(
                    type(i) is not int
                    for key in ("train_indices", "validation_indices", "purged_indices")
                    for i in f[key]
                )
                for f in folds
            )
        ):
            raise ValueError("incomplete development folds")
        expected_folds = {f["fold"] for f in folds}
        if len(expected_folds) != len(folds):
            raise ValueError("duplicate fold identity")
        expected_counts = {f["fold"]: len(f["validation_indices"]) for f in folds}
        if any(count < 1 for count in expected_counts.values()):
            raise ValueError("empty validation fold")
        baseline = result["baseline"]
        if (
            baseline["status"] != "ok"
            or any(type(f["fold"]) is not int for f in baseline["folds"])
            or {f["fold"] for f in baseline["folds"] if f["status"] == "ok"} != expected_folds
            or len(baseline["folds"]) != len(folds)
        ):
            raise ValueError("baseline folds incomplete")

        def keyed(rows):
            result_rows = {}
            for row in rows:
                day = row["target_nav_date"]
                if not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
                    raise ValueError("invalid target date")
                key = (row["fold"], row["account_id"], row["buy_order_id"], row["fund_code"], day)
                if (
                    type(row["fold"]) is not int
                    or row["fold"] not in expected_folds
                    or any(not isinstance(x, str) or not x for x in key[1:])
                    or key in result_rows
                ):
                    raise ValueError("invalid or duplicate case identity")
                if type(row["label"]) is not int or row["label"] not in (0, 1):
                    raise ValueError("invalid label")
                for col in ("probability", "baseline_probability"):
                    p = row[col]
                    if (
                        isinstance(p, bool)
                        or not isinstance(p, (int, float))
                        or not math.isfinite(p)
                        or not 0 <= p <= 1
                    ):
                        raise ValueError("invalid probability")
                result_rows[key] = row
            if not result_rows or {k[0] for k in result_rows} != expected_folds:
                raise ValueError("missing fold predictions")
            if Counter(k[0] for k in result_rows) != expected_counts:
                raise ValueError("validation prediction count mismatch")
            return result_rows

        base = keyed(baseline["oof"])
        expected_rows = {}
        baseline_probabilities = {}
        samples = prepared["samples"]
        for fold in prepared["folds"]:
            train, validation = fold["train_indices"], fold["validation_indices"]
            if any(
                type(i) is not int or i < 0 or i >= len(samples) for i in train + validation
            ) or len(set(train + validation)) != len(train) + len(validation):
                raise ValueError("invalid fold indices")
            counts = Counter(samples[i]["target_nav_date"] for i in train)
            denominator = sum(1 / counts[samples[i]["target_nav_date"]] for i in train)
            prior = (
                sum(samples[i]["label"] / counts[samples[i]["target_nav_date"]] for i in train)
                / denominator
            )
            for i in validation:
                sample = samples[i]
                key = (
                    fold["fold"],
                    sample["account_id"],
                    sample["buy_order_id"],
                    sample["fund_code"],
                    sample["target_nav_date"],
                )
                if key in expected_rows:
                    raise ValueError("duplicate validation case")
                expected_rows[key] = sample["label"]
                baseline_probabilities[key] = prior
        if set(base) != set(expected_rows) or any(
            base[k]["label"] != expected_rows[k]
            or not math.isclose(
                base[k]["probability"], baseline_probabilities[k], rel_tol=1e-12, abs_tol=1e-12
            )
            for k in base
        ):
            raise ValueError("baseline labels or probabilities mismatch reconstructed folds")
        refs = run["identity"]["case_events"]
        ref_keys = [(r["account_id"], r["buy_order_id"]) for r in refs]
        base_keys = [(k[1], k[2]) for k in base]
        if (
            len(ref_keys) != len(set(ref_keys))
            or len({r["event_id"] for r in refs}) != len(refs)
            or any(
                not isinstance(r["content_sha256"], str)
                or len(r["content_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in r["content_sha256"])
                for r in refs
            )
            or len(base_keys) != len(set(base_keys))
            or not set(base_keys).issubset(set(ref_keys))
        ):
            raise ValueError("case references missing or duplicated")
        if any(row["probability"] != row["baseline_probability"] for row in base.values()):
            raise ValueError("invalid baseline predictions")
        dates = Counter(k[4] for k in base)
        classes = Counter(row["label"] for row in base.values())
        if (
            len(base) < policy["min_cases"]
            or len(dates) < policy["min_dates"]
            or min(classes.get(0, 0), classes.get(1, 0)) < policy["min_per_class"]
        ):
            raise ValueError("sample thresholds not met")

        def brier(rows, column):
            return sum(
                (row[column] - row["label"]) ** 2 / dates[key[4]] for key, row in rows.items()
            ) / len(dates)

        base_score = brier(base, "probability")
        eligible = []
        for name in order:
            try:
                candidate = result["candidates"][name]
                if (
                    candidate["status"] != "ok"
                    or any(type(f["fold"]) is not int for f in candidate["folds"])
                    or len(candidate["folds"]) != len(folds)
                    or {f["fold"] for f in candidate["folds"] if f["status"] == "ok"}
                    != expected_folds
                ):
                    raise ValueError("candidate folds incomplete")
                rows = keyed(candidate["oof"])
                if set(rows) != set(base) or any(
                    rows[k]["label"] != base[k]["label"]
                    or rows[k]["baseline_probability"] != base[k]["probability"]
                    for k in base
                ):
                    raise ValueError("candidate baseline pairing mismatch")
                score = brier(rows, "probability")
                gain = base_score - score
                accepted = gain >= delta
                output["candidates"][name] = dict(
                    status="eligible" if accepted else "below_threshold",
                    brier=score,
                    baseline_brier=base_score,
                    improvement=gain,
                )
                if accepted:
                    eligible.append((gain, name))
            except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
                output["candidates"][name] = dict(status="failed", reason=str(exc))
        if eligible:
            best = max(gain for gain, _ in eligible)
            output["selected"] = next(name for name in order if (best, name) in eligible)
        else:
            output["reasons"].append("no eligible candidate")
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        output["reasons"].append(str(exc))
    return output
