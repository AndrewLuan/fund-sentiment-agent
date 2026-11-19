"""为实时编排测试构建完整的合成输入、预测和建议事前冻结链。

add_proven_forecast 接收临时 LiveSession、可控时钟、已冻结周期和完整预测请求，
复用生产输入冻结与预测意图入口，逐阶段推进合成时钟并返回登记的预测。
建议回执写入后推进时钟，使后续模拟提交具有可观察的严格先后；该能力只用于测试，
所有资料来自测试临时目录，不采集真实行情、不修改生产行为。
"""

from datetime import timedelta

from fund_research import sentiment_advice_freeze as advice_freezes
from fund_research import sentiment_forecast_intent as forecasts
from fund_research import sentiment_input_registry as inputs
from fund_research.models import ForecastInput


def add_proven_forecast(live, clock, cycle, request):
    """在合成时钟下依次冻结完整输入、意图及预测。"""
    request = ForecastInput.model_validate(request)
    if not hasattr(live.ledger, "_test_advice_receipt_clock"):
        append = live.ledger._append

        def append_with_receipt_observation(name, row):
            result = append(name, row)
            if name == advice_freezes._RECEIPTS:
                clock[0] += timedelta(seconds=1)
            return result

        live.ledger._append = append_with_receipt_observation
        live.ledger._test_advice_receipt_clock = True
    clock[0] += timedelta(seconds=1)
    request = request.model_copy(update={"information_cutoff": clock[0]})
    bundle = inputs.freeze_sentiment_inputs(
        live.ledger,
        live.paper,
        cycle_id=cycle["registry"]["cycle_id"],
        fund_code=request.fund_code,
        method_id=request.method_id,
        evidence_ids=request.evidence_ids,
        sentiment_snapshot_ids=request.sentiment_snapshot_ids,
        information_cutoff=request.information_cutoff,
    )
    clock[0] += timedelta(seconds=1)
    intent = forecasts.freeze_forecast_intent(
        live.ledger, live.paper, bundle_id=bundle["event"]["bundle_id"], request=request
    )
    clock[0] += timedelta(seconds=1)
    prediction = forecasts.add_sentiment_forecast(
        live.ledger, live.paper, intent_id=intent["event"]["intent_id"]
    )["prediction"]
    clock[0] += timedelta(seconds=1)
    return prediction
