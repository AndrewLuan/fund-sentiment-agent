"""以合成冻结信号及策略批次验证只读日期等权评价。"""

from copy import deepcopy

import pytest

from fund_research.trade_forward_evaluation import evaluate


def row(i, day, label, p):
    pred = f"p{i}"
    sid = f"s{i}"
    order = f"b{i}"
    result = dict(
        prediction_id=pred,
        status="provisional",
        probability_target="positive_final_net_profit_among_completed_nonzero_cases",
        source_independence="candidate_independent",
        target_nav_date=day,
        net_profit_probability=p,
        model_id="m",
        model_event_id="e",
    )
    signal = dict(
        signal_id=sid,
        status="committed",
        identity=dict(mode="local_forward", prediction_id=pred, protocol="development_signal_v3"),
        timing_verification="verified",
        baseline_verification="verified",
        result=result,
        recorded_at="2026-01-01T00:00:00+00:00",
    )
    case = dict(
        account_id="frequency",
        buy_order_id=order,
        status="completed",
        label=label,
        final_profit_exact="1" if label == "positive" else "-1",
        label_available_at="2026-03-01T00:00:00+00:00",
        prediction=dict(
            prediction_id=pred, target_nav_date=day, deadline="2026-01-02T00:00:00+00:00"
        ),
        grouping=dict(target_nav_date=day),
    )
    return signal, case, dict(signal_id=sid, account_id="frequency", buy_order_id=order)


def test_equal_date_metrics_and_training_baseline():
    from fund_research.trade_research import _digest

    triples = [
        row(1, "2026-01-03", "positive", 0.8),
        row(2, "2026-01-03", "negative", 0.6),
        row(3, "2026-01-04", "negative", 0.2),
    ]
    signals, cases, links = map(list, zip(*triples))
    model = dict(
        model_id="m",
        event_id="e",
        recorded_at="2025-12-01T00:00:00+00:00",
        manifest=dict(
            cutoff="2025-12-01T00:00:00+00:00",
            cases=[
                dict(
                    account_id="frequency",
                    buy_order_id=f"t{i}",
                    target_nav_date=day,
                    label=label,
                    label_available_at="2025-11-01T00:00:00+00:00",
                )
                for i, (day, label) in enumerate(
                    [("2025-01-01", 1), ("2025-01-01", 1), ("2025-01-02", 0)]
                )
            ],
        ),
    )
    result = evaluate(signals, cases, links, models=[model])
    assert result["metrics"]["n"] == 3 and result["metrics"]["n_target_dates"] == 2
    assert result["metrics"]["brier_score"] == pytest.approx(0.12)
    assert result["baseline"]["status"] == "unavailable"
    model["manifest_sha256"] = _digest(model["manifest"])
    baseline_identity = dict(
        model_id="m",
        model_event_id="e",
        training_manifest_sha256=model["manifest_sha256"],
        probability=0.5,
    )
    for signal in signals:
        signal["identity"]["protocol"] = "development_signal_v3"
        signal["baseline_verification"] = "verified"
        signal["baseline"] = dict(
            identity=baseline_identity, baseline_id=_digest(baseline_identity)
        )
    result = evaluate(signals, cases, links, models=[model])
    assert result["baseline"]["status"] == "available" and all(
        x["baseline_probability"] == 0.5 for x in result["eligible"]
    )


def test_exclusions_unknown_and_no_mutation():
    triples = [row(i, "2026-01-03", "positive", 0.8) for i in range(5)]
    signals, cases, links = map(list, zip(*triples))
    cases[0]["status"] = "holding"
    signals[1]["result"]["source_independence"] = "overlap"
    signals[2]["result"]["source_independence"] = "unknown"
    cases[3]["label"] = "zero"
    signals[4]["result"]["net_profit_probability"] = float("nan")
    saved = deepcopy(cases)
    result = evaluate(signals, cases, links)
    assert result["exclusions"] == dict(pending=1, overlap=1, unknown=2, zero=1)
    assert (
        result["metrics"] is None
        and result["baseline"]["status"] == "unavailable"
        and cases == saved
    )
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(signals, cases, links + [links[0]])


def test_noncanonical_target_cannot_split_date_weighting():
    triples = [row(1, "2026-01-03", "positive", 0.8), row(2, "20260103", "negative", 0.6)]
    signals, cases, links = map(list, zip(*triples))
    result = evaluate(signals, cases, links)
    assert len(result["eligible"]) == 1 and result["exclusions"]["unknown"] == 1
    assert result["metrics"]["n_target_dates"] == 1
    assert result["metrics"]["brier_score"] == pytest.approx(0.04)


def test_label_cannot_precede_target_shanghai_day():
    signal, case, link = row(1, "2026-01-03", "positive", 0.8)
    case["label_available_at"] = "2026-01-02T15:59:59+00:00"
    result = evaluate([signal], [case], [link])
    assert result["exclusions"]["unknown"] == 1 and not result["eligible"]
    case["label_available_at"] = "2026-01-02T16:00:00+00:00"
    result = evaluate([signal], [case], [link])
    assert result["metrics"]["brier_score"] == pytest.approx(0.04)


def test_training_baseline_rejects_noncanonical_or_early_label():
    signal, case, link = row(1, "2026-01-03", "positive", 0.8)
    model = dict(
        model_id="m",
        event_id="e",
        recorded_at="2025-12-01T00:00:00+00:00",
        manifest=dict(
            cutoff="2025-12-01T00:00:00+00:00",
            cases=[
                dict(
                    account_id="frequency",
                    buy_order_id="t",
                    target_nav_date="2025-01-03",
                    label=1,
                    label_available_at="2025-01-02T15:59:59+00:00",
                )
            ],
        ),
    )
    assert evaluate([signal], [case], [link], models=[model])["baseline"]["status"] == "unavailable"
    model["manifest"]["cases"][0].update(
        target_nav_date="20250103", label_available_at="2025-01-04T00:00:00+00:00"
    )
    assert evaluate([signal], [case], [link], models=[model])["baseline"]["status"] == "unavailable"


def test_unavailable_baseline_excluded_from_paired_metrics(monkeypatch):
    from fund_research import trade_forward_evaluation as evaluation

    signal, case, link = row(1, "2026-01-03", "positive", 0.8)
    signal["identity"]["protocol"] = "development_signal_v2"
    signal["baseline_verification"] = "baseline_method_unavailable"
    model = {"model_id": "m"}

    def forbidden(*args):
        raise AssertionError("unavailable baseline must not be recomputed")

    monkeypatch.setattr(evaluation, "_baseline", forbidden)
    output = evaluate([signal], [case], [link], models=[model])
    assert output["metrics"] is None and output["exclusions"]["unknown"] == 1
    assert output["baseline"]["status"] == "unavailable"
    assert output["eligible"] == []
