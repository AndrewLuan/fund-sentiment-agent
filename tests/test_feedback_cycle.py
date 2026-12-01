"""用同步合成账本验证反馈候选到共同日期未来决定的完整交接。

rig 固定时钟并生成父方法、证据、行情、预测和结算；测试复用真实 Ledger、
evaluation_plan 与比较器，验证原样本哈希、父版本、预算、样本不足、未来登记、
同日等权指标及结算更正。CLI 测试确认独占回执在重复执行时先于账本写入阻断。
输入全部位于 tmp_path，网络与模拟账户运行由 Dot 交接验收。
"""

import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pandas as pd
import pytest

from fund_research import feedback_cycle as cycle
from fund_research.evaluation_plan import EvaluationPlanInput
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, ForecastInput

BASE = datetime(2026, 1, 5, 10, tzinfo=timezone.utc)


@pytest.fixture
def rig(tmp_path):
    clock = [BASE]
    store = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    parent = store.add_method(
        name="parent",
        hypothesis="合成价格方法",
        files={"prompt.md": "原始判断", "factor.py": "fixed source"},
    )
    evidence = store.add_evidence(
        EvidenceInput(
            url="https://example.org/synthetic",
            content="合成观点",
            query="synthetic",
            observed_at=BASE,
        )
    )

    def predict(method, probability, base_day, target_day):
        history = pd.DataFrame(
            [
                dict(
                    fund_code="003096",
                    nav_date=base_day,
                    unit_nav=1.0,
                    observed_at=clock[0].isoformat(),
                    source="synthetic",
                )
            ]
        )
        snapshot = tmp_path / f"{target_day}-{method.method_id}.csv"
        history.to_csv(snapshot, index=False)
        prediction = store.add_forecast(
            ForecastInput(
                fund_code="003096",
                base_nav_date=base_day,
                target_nav_date=target_day,
                information_cutoff=clock[0],
                deadline=clock[0] + timedelta(hours=1),
                p_up=probability,
                method_id=method.method_id,
                evidence_ids=[evidence.evidence_id],
                data_snapshot_sha256=sha256(snapshot.read_bytes()).hexdigest(),
                rationale="合成预测",
                mode="forward",
            ),
            snapshot=snapshot,
        )
        return prediction

    def settle(prediction, target_nav):
        history = pd.DataFrame(
            [
                dict(
                    fund_code="003096",
                    nav_date=prediction.base_nav_date.isoformat(),
                    unit_nav=1.0,
                    observed_at=clock[0].isoformat(),
                    source="synthetic",
                ),
                dict(
                    fund_code="003096",
                    nav_date=prediction.target_nav_date.isoformat(),
                    unit_nav=target_nav,
                    observed_at=clock[0].isoformat(),
                    source="synthetic",
                ),
            ]
        )
        return store.settle(prediction.prediction_id, history)

    clock[0] += timedelta(hours=1)
    historical = predict(parent, 0.25, "2026-01-05", "2026-01-06")
    clock[0] = BASE + timedelta(days=1, hours=2)
    settle(historical, 1.1)
    inspected = cycle.inspect_feedback(store, parent_method_id=parent.method_id, as_of=clock[0])
    request = cycle.CandidateInput(
        parent_method_id=parent.method_id,
        name="feedback candidate",
        hypothesis="合成概率修订",
        kind="prompt",
        change_reason="已结算上涨案例中原概率偏低，检验判断措辞修订",
        files={"prompt.md": "修订判断"},
        feedback_as_of=clock[0],
        feedback_sha256=inspected["feedback_sha256"],
        basis_prediction_ids=[historical.prediction_id],
        minimum_settled_cases=1,
    )
    return store, clock, parent, historical, request, predict, settle


def bind(rig):
    store, clock, parent, _, request, _, _ = rig
    registered = cycle.register_candidate(store, request)
    candidate = cycle._parent(store, registered["candidate_method_id"])
    plan = EvaluationPlanInput(
        name="新窗口",
        hypothesis=request.hypothesis,
        candidate_method_id=candidate.method_id,
        reference_method_id=parent.method_id,
        starts_at=clock[0] + timedelta(hours=1),
        minimum_brier_improvement=0.1,
        expected_panel=[
            dict(
                fund_code="003096",
                base_nav_date="2026-01-07",
                target_nav_date="2026-01-08",
                deadline="2026-01-07T12:00:00Z",
            )
        ],
    )
    return candidate, cycle.bind_future_plan(store, plan), plan


def test_real_ledger_feedback_identity_parent_budget_and_inherited_source(rig):
    store, _, parent, _, request, _, _ = rig
    before = store.records("predictions")
    registered = cycle.register_candidate(store, request)
    assert registered["status"] == "candidate_registered"
    assert cycle.register_candidate(store, request) == registered
    candidate, manifest = cycle._candidate(store, registered["candidate_method_id"])
    assert candidate.parent_method_id == parent.method_id
    assert candidate.files["factor.py"] == parent.files["factor.py"]
    assert candidate.files["prompt.md"] == "修订判断"
    assert manifest["feedback"]["scores"] == {
        "n_cases": 1,
        "n_dates": 1,
        "win_rate": 0.0,
        "brier_score": 0.5625,
    }
    assert manifest["request"]["change_reason"] == request.change_reason
    assert manifest["budget_verification"] == "caller_declared_usage"
    assert store.records("predictions") == before


@pytest.mark.parametrize(
    "change, match",
    [
        ({"feedback_sha256": "wrong"}, "feedback changed"),
        ({"basis_prediction_ids": ["missing"]}, "settled parent"),
        ({"basis_prediction_ids": ["duplicate", "duplicate"]}, "duplicate feedback"),
        ({"files": {"prompt.md": "原始判断"}}, "concrete content change"),
        ({"declared_usage": {"candidates": 1, "search_calls": 1}}, "budget exceeded"),
        ({"declared_usage": {"candidates": 1, "numeric_runs": 1}}, "saved artifacts"),
    ],
)
def test_invalid_candidate_preserves_ledger(rig, change, match):
    store, _, _, _, request, _, _ = rig
    before = store.records("methods")
    changed = cycle.CandidateInput.model_validate({**request.model_dump(), **change})
    with pytest.raises(ValueError, match=match):
        cycle.register_candidate(store, changed)
    assert store.records("methods") == before


def test_insufficient_feedback_waits_with_exact_continuation(rig):
    store, _, _, _, request, _, _ = rig
    waiting = cycle.register_candidate(
        store, request.model_copy(update={"minimum_settled_cases": 2})
    )
    assert waiting["status"] == "waiting"
    assert waiting["additional_settled_cases_required"] == 1
    assert len(store.records("methods")) == 1


def test_register_omitting_threshold_does_not_promote_single_case(rig):
    store, _, _, _, request, _, _ = rig
    default_request = cycle.CandidateInput.model_validate(
        request.model_dump(exclude={"minimum_settled_cases"})
    )
    assert (
        cycle.register_candidate(store, default_request)["additional_settled_cases_required"] == 3
    )
    assert len(store.records("methods")) == 1


def test_numeric_results_are_frozen_with_fingerprint(rig):
    store, _, _, _, request, _, _ = rig
    modified = cycle.CandidateInput.model_validate(
        {
            **request.model_dump(),
            "declared_usage": {"numeric_runs": 1},
            "research_artifacts": {
                "provisional-trade.json": {"status": "insufficient_data", "run_id": "synthetic"}
            },
        }
    )
    result = cycle.register_candidate(store, modified)
    _, manifest = cycle._candidate(store, result["candidate_method_id"])
    assert manifest["research_artifact_sha256"]["provisional-trade.json"] == cycle._hash(
        modified.research_artifacts["provisional-trade.json"]
    )


def test_future_common_date_decision_and_correction(rig):
    store, clock, parent, _, _, predict, settle = rig
    candidate, plan, _ = bind(rig)
    assert cycle.review_cycle(store, plan["plan_id"])["decision"] == "continue_observing"
    clock[0] = BASE + timedelta(days=2, hours=1)
    left = predict(candidate, 0.75, "2026-01-07", "2026-01-08")
    right = predict(parent, 0.25, "2026-01-07", "2026-01-08")
    assert cycle.review_cycle(store, plan["plan_id"])["review"]["status"] == "incomplete"
    clock[0] = BASE + timedelta(days=3, hours=2)
    settle(left, 1.1)
    settle(right, 1.1)
    first = cycle.review_cycle(store, plan["plan_id"])
    assert first["decision"] == "adopt_candidate"
    assert first["automatic_strategy_change"] is False
    assert first["common_date_scores"]["candidate"] == {
        "n_cases": 1,
        "n_dates": 1,
        "win_rate": 1.0,
        "brier_score": 0.0625,
    }
    assert first["common_date_scores"]["reference"]["win_rate"] == 0.0
    clock[0] += timedelta(minutes=1)
    settle(left, 0.9)
    settle(right, 0.9)
    corrected = cycle.review_cycle(store, plan["plan_id"])
    assert corrected["decision"] == "retain_existing_strategy"
    assert first["decision"] == "adopt_candidate"


def test_future_plan_requires_parent_and_new_window(rig):
    store, _, _, _, _, _, _ = rig
    candidate, _, request = bind(rig)
    with pytest.raises(ValueError, match="reference must match"):
        cycle.bind_future_plan(
            store, request.model_copy(update={"reference_method_id": candidate.method_id})
        )
    with pytest.raises(ValueError, match="follow feedback"):
        cycle.bind_future_plan(store, request.model_copy(update={"starts_at": BASE}))


def test_feedback_snapshot_change_and_common_date_weighting(rig):
    store, clock, parent, historical, request, _, settle = rig
    clock[0] += timedelta(minutes=1)
    # as_of 固定时，后来的更正保留在原截止之后，重放结果保持原版本。
    settle(historical, 0.9)
    assert cycle.register_candidate(store, request)["status"] == "candidate_registered"
    scores = cycle._scores([("a", 1, 0.1), ("a", 0, 0.3), ("b", 1, 0.4)])
    assert scores["win_rate"] == 0.75
    assert scores["brier_score"] == pytest.approx(0.3)
    inspected = cycle.inspect_feedback(store, parent_method_id=parent.method_id, as_of=clock[0])
    assert inspected["feedback_sha256"] != request.feedback_sha256


def test_cli_exclusive_receipt_preserves_existing_file(rig, tmp_path):
    store, clock, parent, _, _, _, _ = rig
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(dict(parent_method_id=parent.method_id, as_of=clock[0].isoformat()))
    )
    output = tmp_path / "receipt.json"
    args = [
        "inspect",
        "--ledger-root",
        str(store.root),
        "--request",
        str(request),
        "--output",
        str(output),
    ]
    cycle.main(args)
    receipt = json.loads(output.read_text())
    assert receipt["status"] == "waiting"
    assert receipt["additional_settled_cases_required"] == 3
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        cycle.main(args)
    assert output.read_bytes() == original
