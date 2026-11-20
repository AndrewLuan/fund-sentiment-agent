"""V3 合成链预测时间顺序的短路径回归。"""

from datetime import timedelta
from types import SimpleNamespace

import test_live
from test_main_strategy_v3_paid_win_rate_chain import create_v3_prediction
from test_main_strategy_v3_synthetic_chain import no_network as no_network

from fund_research import sentiment_forecast_intent as forecasts


def test_ticking_clock_freezes_inputs_before_cutoff_and_predicts_after(tmp_path):
    live, clock, _ = test_live.rig.__wrapped__(tmp_path)

    def tick():
        clock[0] += timedelta(microseconds=1)
        return clock[0]

    live.clock = live.ledger.clock = live.paper.clock = tick
    live.cycle()
    method = live.ledger.add_method(name="synthetic V3", hypothesis="fixture", files={"x": "x"})
    spec = SimpleNamespace(candidate=SimpleNamespace(nav_method_id=method.method_id))
    cycle, prediction = create_v3_prediction(live, clock, spec, "000001", 0.8, existing_cycle=True)
    observed = forecasts._persistence_observations(live.ledger, live.clock())[
        prediction.prediction_id
    ]
    linked = forecasts.verify_forecast_prediction(
        live.ledger,
        live.paper,
        intent_id=observed["intent_id"],
        prediction_id=prediction.prediction_id,
    )
    assert linked["authenticated_timing_score_eligibility"] == "eligible_if_other_checks_pass"
    assert prediction.information_cutoff < prediction.issued_at <= prediction.deadline
    assert cycle["target_nav_date"] == prediction.target_nav_date.isoformat()
