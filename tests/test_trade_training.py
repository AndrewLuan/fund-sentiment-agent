"""用合成案例验证隔离折、折外对照和候选失败的开发期边界。"""

from copy import deepcopy

from test_trade_learning import case

from fund_research.trade_training import evaluate_trade_candidates


def payload(count=12):
    return {"generated_at": "2027-01-01T00:00:00+00:00", "cases": [case(i) for i in range(count)]}


def test_fold_oof_paired_baseline_and_input_isolation(monkeypatch):
    import fund_research.trade_training as training

    data = payload()
    # 不同证据身份的重复传播均留给文本模型。
    repeated = deepcopy(data["cases"][0]["evidence"][0])
    repeated["evidence_id"] = "duplicate-propagation"
    data["cases"][0]["evidence"].append(repeated)
    data["cases"][0]["prediction"]["evidence_ids"].append(repeated["evidence_id"])
    # 这些结果字段存在于案例，但不能进入任何特征。
    for item in data["cases"]:
        item["final_profit_exact"] = "999999"
        item["fees"] = "sensitive-post-trade"
    original = deepcopy(data)
    numeric = training._pipeline
    text_candidate = training.build_candidate
    seen_numeric, seen_text = [], []

    def tracked_numeric(name):
        estimator = numeric(name)
        fit = estimator.fit

        def wrapper(x, y):
            seen_numeric.append((list(x.columns), len(x)))
            return fit(x, y)

        estimator.fit = wrapper
        return estimator

    def tracked_text(name):
        estimator = text_candidate(name)
        fit = estimator.fit

        def wrapper(x, y):
            seen_text.extend(x)
            return fit(x, y)

        estimator.fit = wrapper
        return estimator

    monkeypatch.setattr(training, "_pipeline", tracked_numeric)
    monkeypatch.setattr(training, "build_candidate", tracked_text)
    output = evaluate_trade_candidates(data, min_train_samples=2)
    assert data == original
    assert output["evaluation_mode"] == "development_only"
    assert len(output["input_sha256"]) == len(output["split_sha256"]) == 64
    assert all(columns == ["p_up"] for columns, _ in seen_numeric)
    assert any(value.count("重复传播原文") == 2 for value in seen_text)
    assert all("sensitive-post-trade" not in value for value in seen_text)
    for fold in output["folds"]:
        assert all(
            not (
                set(group) & set(fold["train_indices"])
                and set(group) & set(fold["validation_indices"])
            )
            for group in output["groups"]
        )
    for fold in output["folds"]:
        if fold["usable"]:
            labels = [data["cases"][i]["label"] == "positive" for i in fold["train_indices"]]
            frequency = sum(labels) / len(labels)
            assert all(
                row["baseline_probability"] == frequency
                for row in output["baseline"]["oof"]
                if row["fold"] == fold["fold"]
            )
    for result in output["candidates"].values():
        assert result["status"] == "ok" and result["oof"]
        assert result["metrics"]["weighting"] == "equal_target_dates"
        assert all(
            0 <= row["probability"] <= 1 and 0 <= row["baseline_probability"] <= 1
            for row in result["oof"]
        )
        assert (
            result["metrics"]["n"] == result["paired_baseline_metrics"]["n"] == len(result["oof"])
        )


def test_shared_source_and_future_label_do_not_leak():
    data = payload()
    data["cases"][1]["evidence"][0]["url"] = data["cases"][0]["evidence"][0]["url"]
    data["cases"][3]["label_available_at"] = "2026-11-01T00:00:00+00:00"
    output = evaluate_trade_candidates(data, min_train_samples=2)
    assert any({0, 1} <= set(group) for group in output["groups"])
    for fold in output["folds"]:
        assert 3 not in fold["train_indices"]


def test_zero_unknown_small_sample_and_empty_vocabulary_are_preserved():
    small = payload(3)
    small["cases"][0]["label"] = "zero"
    small["cases"][1].update(status="holding", label="unknown")
    before = deepcopy(small)
    result = evaluate_trade_candidates(small, min_train_samples=2)
    assert result["preparation_status"] == "insufficient_data"
    assert {row["category"] for row in result["excluded"]} == {"zero", "unknown"}
    assert all(
        x["status"] == "no_result" and x["metrics"] is None for x in result["candidates"].values()
    )
    assert small == before
    empty = payload()
    for item in empty["cases"]:
        item["evidence"][0]["content"] = ""
    result = evaluate_trade_candidates(empty, min_train_samples=2)
    assert result["candidates"]["numeric_logistic"]["status"] == "ok"
    assert result["candidates"]["char_tfidf_logistic"]["status"] == "no_result"
    assert all(
        "empty vocabulary" in row["reason"].lower()
        for row in result["candidates"]["char_tfidf_logistic"]["folds"]
    )


def test_single_class_and_candidate_failure_remain_explicit(monkeypatch):
    import fund_research.trade_training as training

    single = payload()
    for item in single["cases"]:
        item["label"] = "positive"
    result = evaluate_trade_candidates(single, min_train_samples=2)
    assert result["baseline"]["status"] == "no_result"
    assert any("training_classes" in reason for reason in result["preparation_reasons"])

    def fail(_):
        raise RuntimeError("synthetic candidate failure")

    monkeypatch.setattr(training, "_pipeline", fail)
    result = evaluate_trade_candidates(payload(), min_train_samples=2)
    assert result["candidates"]["numeric_logistic"]["status"] == "no_result"
    assert all(
        "synthetic candidate failure" in row["reason"]
        for row in result["candidates"]["numeric_logistic"]["folds"]
    )
    assert result["candidates"]["char_tfidf_logistic"]["status"] == "ok"


def test_baseline_training_weights_equal_dates_not_trades():
    from collections import Counter

    import pytest

    from fund_research.trade_learning import prepare_trade_learning

    data = payload()
    for j in range(3):
        clone = deepcopy(data["cases"][0])
        clone["buy_order_id"] = f"extra-{j}"
        clone["prediction"]["prediction_id"] = f"extra-prediction-{j}"
        clone["label"] = "positive"
        clone["evidence"][0]["evidence_id"] = f"extra-evidence-{j}"
        clone["evidence"][0]["url"] = f"https://example.org/extra-{j}"
        clone["prediction"]["evidence_ids"] = [f"extra-evidence-{j}"]
        data["cases"].append(clone)
    prepared = prepare_trade_learning(data, min_train_samples=2)
    result = evaluate_trade_candidates(data, min_train_samples=2)
    assert result["baseline"]["training_weighting"] == "equal_target_dates"
    unequal_seen = False
    for fold in result["folds"]:
        if not fold["usable"]:
            continue
        train = [prepared["samples"][i] for i in fold["train_indices"]]
        counts = Counter(item["target_nav_date"] for item in train)
        numerator = sum(item["label"] / counts[item["target_nav_date"]] for item in train)
        denominator = sum(1 / counts[item["target_nav_date"]] for item in train)
        expected = numerator / denominator
        unweighted = sum(item["label"] for item in train) / len(train)
        if abs(expected - unweighted) > 1e-9:
            unequal_seen = True
        predicted = [item for item in result["baseline"]["oof"] if item["fold"] == fold["fold"]]
        assert predicted and all(
            item["probability"] == pytest.approx(expected) for item in predicted
        )
        for candidate in result["candidates"].values():
            assert all(
                item["baseline_probability"] == pytest.approx(expected)
                for item in candidate["oof"]
                if item["fold"] == fold["fold"]
            )
    assert unequal_seen
