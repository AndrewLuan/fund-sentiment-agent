"""以合成案例检查时间分组、证据原文与训练输入边界。"""

from copy import deepcopy
from datetime import datetime, timedelta, timezone

from fund_research.trade_learning import prepare_trade_learning


def case(i, label=None):
    day = datetime(2026, 1, 2, 12, tzinfo=timezone.utc) + timedelta(days=10 * i)
    cutoff = day - timedelta(days=1)
    evidence = dict(
        evidence_id=f"e{i}",
        url=f"https://example.org/post/{i}",
        content="重复传播原文",
        observed_at=(cutoff - timedelta(hours=2)).isoformat(),
        recorded_at=(cutoff - timedelta(hours=1)).isoformat(),
    )
    return dict(
        account_id="frequency",
        buy_order_id=f"b{i}",
        status="completed",
        label=label or ("positive" if i % 2 else "negative"),
        label_available_at=(day + timedelta(days=2)).isoformat(),
        grouping=dict(
            fund_code="000001",
            target_nav_date=day.date().isoformat(),
            holding_start=day.date().isoformat(),
            holding_end=(day + timedelta(days=1)).date().isoformat(),
        ),
        prediction=dict(
            prediction_id=f"p{i}",
            fund_code="000001",
            target_nav_date=day.date().isoformat(),
            information_cutoff=cutoff.isoformat(),
            p_up=0.6,
            evidence_ids=[f"e{i}"],
        ),
        evidence=[evidence],
        annotations=[],
    )


def test_isolation_determinism_and_duplicates():
    rows = [case(i) for i in range(10)]
    rows[1]["evidence"] = deepcopy(rows[0]["evidence"])
    rows[1]["prediction"]["evidence_ids"] = ["e0"]
    rows[3]["grouping"]["holding_start"] = rows[2]["grouping"]["holding_end"]
    payload = dict(generated_at="2027-01-01T00:00:00+00:00", cases=rows)
    result = prepare_trade_learning(payload, min_train_samples=2)
    assert result == prepare_trade_learning(payload, min_train_samples=2)
    assert result["status"] == "ready"
    assert any(set(group) >= {0, 1} for group in result["groups"])
    assert any(set(group) >= {2, 3} for group in result["groups"])
    assert all(
        row["features"]["evidence"][0]["content"] == "重复传播原文" for row in result["samples"]
    )
    assert len(result["samples"]) == 10
    for fold in result["folds"]:
        train, valid = fold["train_indices"], fold["validation_indices"]
        assert all(
            result["samples"][i]["label_available_at"] < fold["validation_cutoff"] for i in train
        )
        assert all(
            result["samples"][i]["holding_end"] < fold["validation_holding_start"] for i in train
        )
        assert not any(set(g) & set(train) and set(g) & set(valid) for g in result["groups"])
    changed = deepcopy(payload)
    changed["cases"][0]["evidence"][0]["content"] += "扩散"
    assert (
        prepare_trade_learning(changed, min_train_samples=2)["input_sha256"]
        != result["input_sha256"]
    )


def test_future_evidence_zero_unknown_and_late_labels():
    rows = [case(i) for i in range(10)]
    rows[0]["evidence"][0]["observed_at"] = "2026-12-01T00:00:00+00:00"
    rows[1]["label"] = "zero"
    rows[2].update(status="pending_payment", label="unknown")
    rows[3]["label_available_at"] = "2026-11-01T00:00:00+00:00"
    result = prepare_trade_learning(
        dict(generated_at="2027-01-01T00:00:00+00:00", cases=rows), min_train_samples=2
    )
    assert result["counts"] == {"unknown": 2, "zero": 1}
    assert any("evidence unavailable" in x.get("reason", "") for x in result["excluded"])
    idx = next(i for i, row in enumerate(result["samples"]) if row["buy_order_id"] == "b3")
    assert any(idx in fold["purged_indices"] for fold in result["folds"])
    assert all(idx not in fold["train_indices"] for fold in result["folds"])


def test_single_class_insufficient():
    result = prepare_trade_learning(
        dict(
            generated_at="2027-01-01T00:00:00+00:00", cases=[case(i, "positive") for i in range(10)]
        ),
        min_train_samples=2,
    )
    assert result["status"] == "insufficient_data"
    assert any("training_classes" in reason for reason in result["reasons"])


def test_same_target_date_and_future_annotation():
    rows = [case(i) for i in range(10)]
    rows[1]["grouping"]["target_nav_date"] = rows[0]["grouping"]["target_nav_date"]
    rows[1]["prediction"]["target_nav_date"] = rows[0]["prediction"]["target_nav_date"]
    rows[2]["annotations"] = [
        dict(annotation_id="a2", evidence_id="e2", recorded_at="2026-12-01T00:00:00+00:00")
    ]
    rows[2]["prediction"]["sentiment_snapshot_ids"] = ["s2"]
    rows[2]["sentiment_snapshots"] = [
        dict(snapshot_id="s2", result=dict(manifest=dict(annotation_ids=["a2"])))
    ]
    output = prepare_trade_learning(
        dict(generated_at="2027-01-01T00:00:00+00:00", cases=rows), min_train_samples=2
    )
    assert any("annotation unavailable" in item.get("reason", "") for item in output["excluded"])
    assert any({0, 1}.issubset(group) for group in output["groups"])


def test_label_available_uses_shanghai_calendar():
    row = case(0)
    # 持仓结束日上海 00:30 对应 UTC 前一日 16:30。
    row["label_available_at"] = "2026-01-02T16:30:00+00:00"
    result = prepare_trade_learning(dict(generated_at="2027-01-01T00:00:00+00:00", cases=[row]))
    assert len(result["samples"]) == 1
    assert result["samples"][0]["holding_end"] == "2026-01-03"
    assert result["samples"][0]["label_available_at"] == "2026-01-02T16:30:00+00:00"


def test_url_grouping_unreferenced_and_baseline_scope():
    rows = [case(i) for i in range(10)]
    rows[0]["evidence"][0]["url"] = "https://EXAMPLE.org:443/shared#first"
    rows[1]["evidence"][0]["url"] = "https://example.org/shared#second"
    # 相同网址、不同证据身份及原文仍全部保留，并构成同一分组。
    rows[0]["evidence"][0]["content"] = "第一次传播"
    rows[1]["evidence"][0]["content"] = "第二次传播"
    extra = deepcopy(case(2)["evidence"][0])
    extra["evidence_id"] = "baseline-only"
    extra["url"] = "https://example.org/baseline"
    rows[2]["evidence"].append(extra)
    rows[2]["baseline_predictions"] = [
        dict(
            prediction_id="base",
            fund_code="000001",
            target_nav_date=rows[2]["prediction"]["target_nav_date"],
            information_cutoff=rows[2]["prediction"]["information_cutoff"],
            issued_at=rows[2]["prediction"]["information_cutoff"],
            evidence_ids=["baseline-only"],
        )
    ]
    # 第四例多出既不属于预测也不属于基线的证据，必须排除整例。
    rows[3]["evidence"].append(deepcopy(extra))
    result = prepare_trade_learning(
        dict(generated_at="2027-01-01T00:00:00+00:00", cases=rows), min_train_samples=2
    )
    assert any({0, 1}.issubset(group) for group in result["groups"])
    assert result["samples"][0]["features"]["evidence"][0]["content"] == "第一次传播"
    assert result["samples"][1]["features"]["evidence"][0]["content"] == "第二次传播"
    sample = next(x for x in result["samples"] if x["buy_order_id"] == "b2")
    assert sample["feature_scope"] == "prediction_evidence_only"
    assert [x["evidence_id"] for x in sample["features"]["evidence"]] == ["e2"]
    assert [x["evidence_id"] for x in sample["baseline_evidence"]] == ["baseline-only"]
    assert any(
        x["buy_order_id"] == "b3" and "evidence identity mismatch" in x["reason"]
        for x in result["excluded"]
    )


def test_wrong_fund_evidence_excluded():
    rows = [case(i) for i in range(10)]
    rows[0]["evidence"][0]["related_funds"] = ["999999"]
    result = prepare_trade_learning(
        dict(generated_at="2027-01-01T00:00:00+00:00", cases=rows), min_train_samples=2
    )
    assert any(
        x["buy_order_id"] == "b0" and "unrelated fund" in x["reason"] for x in result["excluded"]
    )


def test_baseline_uses_own_cutoff_for_all_shared_evidence():
    row = case(2)
    cutoff = datetime.fromisoformat(row["prediction"]["information_cutoff"])
    source = row["evidence"][0]
    baseline = dict(
        prediction_id="base1",
        fund_code="000001",
        target_nav_date=row["prediction"]["target_nav_date"],
        information_cutoff=(cutoff - timedelta(hours=3)).isoformat(),
        issued_at=(cutoff - timedelta(hours=2)).isoformat(),
        evidence_ids=[source["evidence_id"]],
    )
    row["baseline_predictions"] = [baseline]
    payload = dict(generated_at="2027-01-01T00:00:00+00:00", cases=[row])
    late = prepare_trade_learning(payload)
    assert not late["samples"] and "evidence unavailable" in late["excluded"][0]["reason"]
    source["observed_at"] = (cutoff - timedelta(hours=5)).isoformat()
    source["recorded_at"] = (cutoff - timedelta(hours=4)).isoformat()
    source["published_at"] = (cutoff - timedelta(hours=4)).isoformat()
    good = prepare_trade_learning(payload)
    assert len(good["samples"]) == 1
    earlier = dict(
        baseline,
        prediction_id="base2",
        information_cutoff=(cutoff - timedelta(hours=6)).isoformat(),
        issued_at=(cutoff - timedelta(hours=5)).isoformat(),
    )
    row["baseline_predictions"].append(earlier)
    assert not prepare_trade_learning(payload)["samples"]
    source["observed_at"] = (cutoff - timedelta(hours=8)).isoformat()
    source["recorded_at"] = (cutoff - timedelta(hours=7)).isoformat()
    source["published_at"] = (cutoff - timedelta(hours=7)).isoformat()
    assert len(prepare_trade_learning(payload)["samples"]) == 1
    earlier["issued_at"] = (cutoff + timedelta(seconds=1)).isoformat()
    assert not prepare_trade_learning(payload)["samples"]


def test_shared_evidence_candidate_annotation_uses_referencing_cutoff():
    row = case(2)
    cutoff = datetime.fromisoformat(row["prediction"]["information_cutoff"])
    source = row["evidence"][0]
    source["observed_at"] = (cutoff - timedelta(hours=6)).isoformat()
    source["recorded_at"] = (cutoff - timedelta(hours=5)).isoformat()
    base = dict(
        prediction_id="base",
        fund_code="000001",
        target_nav_date=row["prediction"]["target_nav_date"],
        information_cutoff=(cutoff - timedelta(hours=4)).isoformat(),
        issued_at=(cutoff - timedelta(hours=3)).isoformat(),
        evidence_ids=[source["evidence_id"]],
        sentiment_snapshot_ids=[],
    )
    row["baseline_predictions"] = [base]
    row["prediction"]["sentiment_snapshot_ids"] = ["candidate-snapshot"]
    row["sentiment_snapshots"] = [
        dict(
            snapshot_id="candidate-snapshot",
            result=dict(manifest=dict(annotation_ids=["candidate-annotation"])),
        )
    ]
    annotation = dict(
        annotation_id="candidate-annotation",
        evidence_id=source["evidence_id"],
        recorded_at=(cutoff - timedelta(hours=1)).isoformat(),
    )
    unused = dict(
        annotation_id="unused",
        evidence_id=source["evidence_id"],
        recorded_at=(cutoff + timedelta(hours=1)).isoformat(),
    )
    row["annotations"] = [annotation, unused]
    payload = dict(generated_at="2027-01-01T00:00:00+00:00", cases=[row])
    result = prepare_trade_learning(payload)
    assert len(result["samples"]) == 1
    sample = result["samples"][0]
    assert sample["features"]["annotations"] == [annotation]
    assert sample["unreferenced_annotations"] == [unused]
    base["sentiment_snapshot_ids"] = ["base-snapshot"]
    row["sentiment_snapshots"].append(
        dict(
            snapshot_id="base-snapshot",
            result=dict(manifest=dict(annotation_ids=["candidate-annotation"])),
        )
    )
    rejected = prepare_trade_learning(payload)
    assert not rejected["samples"] and "annotation unavailable" in rejected["excluded"][0]["reason"]
    annotation["recorded_at"] = (cutoff - timedelta(hours=5)).isoformat()
    assert len(prepare_trade_learning(payload)["samples"]) == 1
    row["annotations"] = [unused]
    assert (
        "referenced annotation missing" in prepare_trade_learning(payload)["excluded"][0]["reason"]
    )


def test_shared_projection_preserves_order_and_repeated_text():
    import pytest

    from fund_research.trade_learning import candidate_feature_values, project_prediction_features

    forecast = {"p_up": 0.7, "evidence_ids": ["b", "a"]}
    evidence = [
        {"evidence_id": "a", "content": "重复"},
        {"evidence_id": "baseline", "content": "不属于预测"},
        {"evidence_id": "b", "content": "重复"},
    ]
    features = project_prediction_features(forecast, evidence)
    assert [e["evidence_id"] for e in features["evidence"]] == ["a", "b"]
    samples = [{"features": features}]
    assert candidate_feature_values(samples, "char_tfidf_logistic") == ["重复\n重复"]
    assert candidate_feature_values(samples, "numeric_logistic") == {"p_up": [0.7]}
    with pytest.raises(ValueError, match="identity"):
        project_prediction_features(forecast, evidence[:1])
