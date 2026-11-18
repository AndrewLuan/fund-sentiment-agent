"""合成账本验证舆情适配时间、重复与未知边界。"""

from datetime import timedelta

import test_sentiment_ledger

from fund_research.sentiment_sample_adapter import adapt_sample

case = test_sentiment_ledger.case


def test_declared_signal_preserves_duplicate_text(case):
    store = case["store"]
    first = store.add_annotation(case["request"])
    case["clock"][0] += timedelta(seconds=1)
    source = store.add_evidence(case["evidence_request"])
    case["clock"][0] += timedelta(seconds=1)
    second = store.add_annotation(
        case["request"].model_copy(update={"evidence_id": source.evidence_id})
    )
    evidence_cutoff = case["clock"][0]
    case["clock"][0] += timedelta(seconds=1)
    snapshot = store.build_sentiment(
        test_sentiment_ledger._snapshot_request(case, [first, second], cutoff=evidence_cutoff)
    )
    case["clock"][0] += timedelta(seconds=1)
    cutoff = case["clock"][0].isoformat()
    result = adapt_sample(
        store,
        sample_id="s",
        fund_code="000001",
        base_nav_date="2026-10-28",
        target_nav_date="2026-10-29",
        prediction_cutoff=cutoff,
        snapshot_id=snapshot["snapshot_id"],
    )
    assert result["signal"] == 1 and result["signal_status"] == "caller_declared"
    assert result["semantic_verification"] == "unknown"
    assert result["evidence_cutoff"] < result["snapshot_recorded_at"] < result["prediction_cutoff"]
    assert len(result["references"]) == 2
    assert len({r["evidence_id"] for r in result["references"]}) == 2
    wrong = adapt_sample(
        store,
        sample_id="s",
        fund_code="000002",
        base_nav_date="2026-10-28",
        target_nav_date="2026-10-29",
        prediction_cutoff=cutoff,
        snapshot_id=snapshot["snapshot_id"],
    )
    assert wrong["signal_status"] == "unknown" and wrong["signal"] is None
    late = adapt_sample(
        store,
        sample_id="s",
        fund_code="000001",
        base_nav_date="2026-10-28",
        target_nav_date="2026-10-29",
        prediction_cutoff=evidence_cutoff.isoformat(),
        snapshot_id=snapshot["snapshot_id"],
    )
    assert late["signal_status"] == "unknown" and late["signal"] is None
