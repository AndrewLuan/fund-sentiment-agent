"""使用合成案例验证内存候选拟合及时间边界。"""

from copy import deepcopy

import pytest
from test_trade_learning import case

from fund_research.trade_candidate_fit import fit_candidate


def payload():
    return dict(generated_at="2027-01-01T00:00:00+00:00", cases=[case(i) for i in range(10)])


@pytest.mark.parametrize("candidate", ["numeric_logistic", "char_tfidf_logistic"])
def test_models_and_manifest(candidate):
    data = payload()
    before = deepcopy(data)
    model, manifest = fit_candidate(
        data, candidate=candidate, cutoff="2027-01-02T00:00:00+00:00", min_train_samples=2
    )
    assert data == before and list(model.classes_) == [0, 1]
    assert manifest["candidate"] == candidate and manifest["evaluation_mode"] == "development_only"
    assert (
        len(manifest["cases"]) == 10
        and manifest["target"] == "positive_final_net_profit_among_completed_nonzero_cases"
    )
    assert len(manifest["feature_sha256"]) == 64


def test_future_and_insufficient_rejected():
    data = payload()
    with pytest.raises(ValueError, match="generated after"):
        fit_candidate(
            data,
            candidate="numeric_logistic",
            cutoff="2026-01-01T00:00:00+00:00",
            min_train_samples=2,
        )
    data["cases"][0]["label_available_at"] = "2028-01-01T00:00:00+00:00"
    _, manifest = fit_candidate(
        data,
        candidate="numeric_logistic",
        cutoff="2027-01-02T00:00:00+00:00",
        min_train_samples=2,
    )
    assert all(row["buy_order_id"] != "b0" for row in manifest["cases"])
    assert any(row["buy_order_id"] == "b0" for row in manifest["excluded"])
    data = payload()
    data["cases"] = [case(i, "positive") for i in range(10)]
    with pytest.raises(ValueError, match="insufficient"):
        fit_candidate(
            data,
            candidate="numeric_logistic",
            cutoff="2027-01-02T00:00:00+00:00",
            min_train_samples=2,
        )
    with pytest.raises(ValueError, match="unsupported"):
        fit_candidate(
            data, candidate="other", cutoff="2027-01-02T00:00:00+00:00", min_train_samples=2
        )


def test_zero_and_unknown_stay_excluded():
    data = payload()
    data["cases"][0]["label"] = "zero"
    data["cases"][1].update(status="pending_payment", label="unknown")
    _, manifest = fit_candidate(
        data, candidate="numeric_logistic", cutoff="2027-01-02T00:00:00+00:00", min_train_samples=2
    )
    assert {item["buy_order_id"] for item in manifest["excluded"]} >= {"b0", "b1"}
    assert not {"b0", "b1"} & {item["buy_order_id"] for item in manifest["cases"]}


@pytest.mark.parametrize("candidate", ["numeric_logistic", "char_tfidf_logistic"])
def test_fit_manifest_matches_publication_feature_projection(candidate):
    from fund_research.trade_learning import prepare_trade_learning
    from fund_research.trade_model_publish import _feature_hash

    data = payload()
    _, manifest = fit_candidate(
        data, candidate=candidate, cutoff="2027-01-02T00:00:00+00:00", min_train_samples=2
    )
    prepared = prepare_trade_learning(data, min_train_samples=2)
    assert manifest["feature_sha256"] == _feature_hash(prepared["samples"], candidate)
