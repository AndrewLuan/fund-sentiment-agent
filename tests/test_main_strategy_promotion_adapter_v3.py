"""使用可控本地合成证明检查新版主策略配对评价。"""

import socket
from copy import deepcopy

import pytest
from test_main_strategy_promotion_adapter import completed_run as completed_run
from test_main_strategy_promotion_adapter import configured as configured
from test_main_strategy_promotion_adapter import controlled as controlled
from test_main_strategy_promotion_adapter import fixed as fixed
from test_main_strategy_promotion_adapter import prepared as prepared
from test_main_strategy_promotion_adapter import ticking_prepared as ticking_prepared

from fund_research import main_strategy_promotion_adapter_v3 as adapter


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("synthetic adapter attempted network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)


@pytest.fixture
def v3_case(configured, monkeypatch):
    case = configured
    case["main"]["schema_version"] = "main_strategy_plan_v3"
    case["main"]["minimum_buy_amount"] = "1.00"
    case["main"]["signal_rule"] = {"mode": "disabled_baseline"}
    identity = {"schema": "synthetic_v3", "module_sha256": "a" * 64}
    case["proof"]["event"]["identity"]["adapter_identity"] = deepcopy(identity)
    monkeypatch.setattr(adapter, "implementation_identity", lambda: deepcopy(identity))
    monkeypatch.setattr(
        adapter.plans, "read_main_strategy_plan", lambda *_: deepcopy(case["proof"])
    )
    return case


def evaluate(case):
    return adapter.evaluate_main_strategy(
        case["live"], case["path"], plan_id="1" * 64, binding_id="2" * 64
    )


def test_synthetic_evidence_thresholds_and_read_only_account(v3_case):
    before = v3_case["live"].paper.report("sentiment", [])
    result = evaluate(v3_case)
    assert result["status"] == "eligible", result
    assert result["execution_authorized"] is False
    assert result["candidate_signal_activation"] == "disabled_baseline"
    assert result["input_authentication"] == "local_controlled_records"
    assert result["calculation_input_authentication"] == "caller_supplied"
    assert v3_case["live"].paper.report("sentiment", []) == before
    v3_case["main"]["evaluation"]["min_excess_net_return"] = "0.5"
    assert evaluate(v3_case)["status"] == "threshold_unmet"


@pytest.mark.parametrize("change", ["minimum", "source", "timing", "signal", "unknown"])
def test_missing_or_mismatched_identity_remains_waiting(v3_case, change):
    if change == "minimum":
        v3_case["main"]["minimum_buy_amount"] = "2"
    elif change == "source":
        v3_case["proof"]["event"]["identity"]["adapter_identity"]["module_sha256"] = "b" * 64
    elif change == "timing":
        v3_case["proof"]["final_sync_observation"]["observed_at"] = v3_case["promotion"][
            "fixed_policy"
        ]["start_at"]
    elif change == "signal":
        v3_case["main"]["candidate"]["model_id"] = "different"
    else:
        v3_case["listing"]["carriers"][0]["activity"]["result_verification"] = "unknown"
    result = evaluate(v3_case)
    assert result["status"] == "waiting", result
    assert result["execution_authorized"] is False


def test_real_missing_plan_cannot_become_eligible(configured):
    result = adapter.evaluate_main_strategy(
        configured["live"], configured["path"], plan_id="1" * 64, binding_id="2" * 64
    )
    assert result["status"] == "waiting"
    assert result["execution_authorized"] is False


@pytest.mark.parametrize("shadow", ["missing", "different", "matching"])
def test_rolling_signal_plan_must_match_comparison(v3_case, shadow):
    paired_shadow = v3_case["promotion"]["fixed_policy"]["shadow_plan_id"]
    rule = {"mode": "rolling_exact_model_v1"}
    if shadow == "different":
        rule["shadow_plan_id"] = "f" * 64 if paired_shadow != "f" * 64 else "e" * 64
    elif shadow == "matching":
        rule["shadow_plan_id"] = paired_shadow
    v3_case["main"]["signal_rule"] = rule
    result = evaluate(v3_case)
    assert result["status"] == ("eligible" if shadow == "matching" else "waiting"), result
    assert result["execution_authorized"] is False
