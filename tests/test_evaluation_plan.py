"""以同步合成账本验证事前计划登记、来源审计和最新结算的规则投影。

fixture只在tmp_path生成方法、证据与净值；可控时钟覆盖登记、开始、截止和更正。
线程Barrier同步两次登记，验证同锁幂等；业务边界由注入时钟检查，使用有界等待。
测试实际Ledger/CLI入口、内容身份、已见位置拒绝、完整面板、迟到回放隔离、
归档/证据损坏与结算更正，保持历史预测和旧评审对象；无网络或真实资金操作。
舆情案例使用现有build_sentiment生成完整依赖，检验事后快照与依赖方法变更拒绝。
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pandas as pd
import pytest
from typer.testing import CliRunner

import fund_research.sentiment as sentiment_module
from fund_research.cli import app
from fund_research.evaluation_plan import EvaluationPlanInput
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, ForecastInput
from fund_research.sentiment import AnnotationInput, SnapshotInput

BASE = datetime(2026, 1, 5, 10, tzinfo=timezone.utc)
CONFIG = Path(__file__).resolve().parents[1] / "config/project.toml"


@pytest.fixture
def setup(tmp_path):
    clock = [BASE]
    store = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    methods = [
        store.add_method(name=name, hypothesis="合成假设", files={"prompt": str(prob)})
        for name, prob in [("candidate", 0.75), ("reference", 0.25)]
    ]
    evidence = store.add_evidence(
        EvidenceInput(
            url="https://example.org/post",
            content="合成观点",
            query="synthetic",
            observed_at=BASE,
        )
    )
    row = {
        "fund_code": "003096",
        "nav_date": "2026-01-05",
        "unit_nav": 1.0,
        "observed_at": BASE.isoformat(),
        "source": "synthetic",
    }
    history = pd.DataFrame([row])
    snapshot = tmp_path / "nav.csv"
    history.to_csv(snapshot, index=False)
    request = EvaluationPlanInput(
        name="合成评估",
        hypothesis="预先固定门槛",
        candidate_method_id=methods[0].method_id,
        reference_method_id=methods[1].method_id,
        starts_at=BASE + timedelta(hours=1),
        minimum_brier_improvement=0.5,
        alignment="same_deadline",
        expected_panel=[
            {
                "fund_code": "003096",
                "base_nav_date": "2026-01-05",
                "target_nav_date": "2026-01-06",
                "deadline": BASE + timedelta(hours=2),
            }
        ],
    )
    return store, clock, methods, evidence, history, snapshot, request


def issue(setup, *, mode="forward", late=False, early=False, sentiment_ids=None):
    store, clock, methods, evidence, _, snapshot, request = setup
    clock[0] = BASE + timedelta(hours=0.5 if early else 2.5 if late else 1)
    return [
        store.add_forecast(
            ForecastInput(
                **request.expected_panel[0].model_dump(),
                information_cutoff=clock[0] if not late else BASE + timedelta(hours=1),
                method_id=method.method_id,
                evidence_ids=[evidence.evidence_id],
                sentiment_snapshot_ids=sentiment_ids or [],
                p_up=prob,
                data_snapshot_sha256=sha256(snapshot.read_bytes()).hexdigest(),
                rationale="合成预测",
                mode=mode,
            ),
            snapshot=snapshot,
        )
        for method, prob in zip(methods, [0.75, 0.25], strict=True)
    ]


def settle(setup, predictions, *, target_nav=1.1):
    store, clock, _, _, history, _, _ = setup
    clock[0] = BASE + timedelta(days=1, hours=2)
    data = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    {
                        "fund_code": "003096",
                        "nav_date": "2026-01-06",
                        "unit_nav": target_nav,
                        "observed_at": (clock[0] - timedelta(minutes=1)).isoformat(),
                        "source": "synthetic",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    return [store.settle(pred.prediction_id, data) for pred in predictions]


def rewrite(store, name, transform):
    rows = store.records(name)
    transform(rows)
    (store.root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_plan_complete_rule_and_latest_correction(setup):
    store, clock, _, _, _, _, request = setup
    plan = store.add_evaluation_plan(request)
    assert store.evaluation_review(plan.plan_id)["status"] == "not_started"
    predictions = issue(setup)
    assert store.evaluation_review(plan.plan_id)["status"] == "incomplete"
    first_outcomes = settle(setup, predictions)
    before = {path.name: path.read_bytes() for path in store.root.glob("*.jsonl")}
    result = store.evaluation_review(plan.plan_id)
    assert result["status"] == "meets_declared_rule"
    assert result["comparison"]["point_estimates"]["brier_improvement"] == 0.5
    assert result["comparison"]["n_dates"] == 1
    assert result["automatic_adoption"] is False
    assert result["audit_scope"] == "local_ledger_consistency"
    assert {path.name: path.read_bytes() for path in store.root.glob("*.jsonl")} == before
    corrected = settle(setup, predictions, target_nav=0.9)
    after = store.evaluation_review(plan.plan_id)
    assert after["status"] == "rule_not_met"
    assert result["status"] == "meets_declared_rule"
    assert [row.previous_outcome_id for row in corrected] == [
        row.outcome_id for row in first_outcomes
    ]
    assert {row["outcome_id"] for row in after["settlement_events"]} == {
        row.outcome_id for row in corrected
    }
    assert store.records("predictions") == [row.model_dump(mode="json") for row in predictions]
    clock[0] += timedelta(days=10)
    assert store.add_evaluation_plan(request) == plan
    assert len(store.records("evaluation_plans")) == 1


def test_concurrent_identical_registration_uses_one_record(setup):
    store, _, _, _, _, _, request = setup
    barrier = Barrier(2, timeout=5)

    def register():
        separate = Ledger(store.root, clock=lambda: BASE)
        barrier.wait()
        return separate.add_evaluation_plan(request)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(register) for _ in range(2)]
        results = [future.result(timeout=10) for future in futures]
    assert results[0] == results[1]
    assert len(store.records("evaluation_plans")) == 1


@pytest.mark.parametrize("final", [BASE + timedelta(hours=1), BASE + timedelta(days=1)])
def test_final_clock_crossing_rejects_registration_without_append(setup, final):
    store, _, _, _, _, _, request = setup
    ticks = iter([BASE, final])
    store.clock = lambda: next(ticks)
    with pytest.raises(ValueError, match="开始前"):
        store.add_evaluation_plan(request)
    assert store.records("evaluation_plans") == []


@pytest.mark.parametrize("mode", ["forward", "replay"])
def test_existing_prediction_position_rejects_new_plan(setup, mode):
    store, clock, _, _, _, _, request = setup
    issue(setup, mode=mode, early=True)
    clock[0] = BASE + timedelta(minutes=40)
    with pytest.raises(ValueError, match="已有预测"):
        store.add_evaluation_plan(request)
    assert store.records("evaluation_plans") == []


@pytest.mark.parametrize("mode,late", [("forward", True), ("replay", False)])
def test_late_and_replay_do_not_fill_timely_panel(setup, mode, late):
    store, _, _, _, _, _, request = setup
    plan = store.add_evaluation_plan(request)
    predictions = issue(setup, mode=mode, late=late)
    settle(setup, predictions)
    result = store.evaluation_review(plan.plan_id)
    assert result["status"] == "incomplete"
    assert result["comparison"]["excluded"][0]["reason"] == "both_missing"


def test_early_forecast_cannot_pass_registered_start(setup):
    store, _, _, _, _, _, request = setup
    plan = store.add_evaluation_plan(request)
    predictions = issue(setup, early=True)
    settle(setup, predictions)
    with pytest.raises(ValueError, match="已开始"):
        store.evaluation_review(plan.plan_id)


def test_overlapping_registered_plans_remain_visible(setup):
    store, _, _, _, _, _, request = setup
    first = store.add_evaluation_plan(request)
    second = store.add_evaluation_plan(
        request.model_copy(update={"minimum_brier_improvement": 0.4})
    )
    result = store.evaluation_review(first.plan_id)
    assert [row["plan_id"] for row in result["overlapping_plans"]] == [second.plan_id]
    assert result["overlapping_plans"][0]["minimum_brier_improvement"] == 0.4


def test_equivalent_timezone_and_panel_order_reuse_plan(setup):
    store, _, _, _, _, _, request = setup
    first = store.add_evaluation_plan(request)
    changed = request.model_dump(mode="json")
    changed["starts_at"] = "2026-01-05T19:00:00+08:00"
    changed["expected_panel"][0]["deadline"] = "2026-01-05T20:00:00+08:00"
    other = EvaluationPlanInput.model_validate(changed)
    assert other == request
    assert store.add_evaluation_plan(other) == first
    assert len(store.records("evaluation_plans")) == 1


@pytest.mark.parametrize(
    "kind", ["valid", "late_snapshot", "annotation_method", "feature_method", "undeclared"]
)
def test_sentiment_dependencies_fixed_and_available_at_forecast_time(setup, kind):
    store, clock, _, evidence, _, _, request = setup
    annotation_method = store.add_method(
        name="annotation", hypothesis="合成标注", files={"rule": "固定标注"}
    )
    feature_method = store.add_method(
        name="features",
        hypothesis="合成特征",
        files={"sentiment.py": Path(sentiment_module.__file__).read_text()},
    )
    annotation = store.add_annotation(
        AnnotationInput(
            evidence_id=evidence.evidence_id,
            fund_code="003096",
            method_id=annotation_method.method_id,
            polarity=1,
            panic_level=0,
            relevance=1,
            rationale="合成正向观点",
        )
    )
    declared = (
        [] if kind == "undeclared" else [annotation_method.method_id, feature_method.method_id]
    )
    request = request.model_copy(update={"dependency_method_ids": declared})
    plan = store.add_evaluation_plan(request)
    clock[0] = BASE + timedelta(hours=1.5 if kind == "late_snapshot" else 1)
    snapshot = store.build_sentiment(
        SnapshotInput(
            annotation_ids=[annotation.annotation_id],
            fund_code="003096",
            base_nav_date="2026-01-05",
            cutoff_at=BASE + timedelta(hours=1),
            annotation_method_id=annotation_method.method_id,
            feature_method_id=feature_method.method_id,
        )
    )
    if kind == "late_snapshot":
        predictions = issue(setup)
        rewrite(
            store,
            "predictions",
            lambda rows: [
                row.update(sentiment_snapshot_ids=[snapshot["snapshot_id"]]) for row in rows
            ],
        )
    else:
        predictions = issue(setup, sentiment_ids=[snapshot["snapshot_id"]])
    settle(setup, predictions)
    if kind in {"annotation_method", "feature_method"}:
        target = annotation_method if kind == "annotation_method" else feature_method
        rewrite(
            store,
            "methods",
            lambda rows: [
                row["files"].update(extra="changed")
                for row in rows
                if row["method_id"] == target.method_id
            ],
        )
    if kind == "valid":
        result = store.evaluation_review(plan.plan_id)
        assert result["status"] == "meets_declared_rule"
        for name in ("annotations", "sentiment_snapshots"):
            assert (
                result["source_ledger_sha256"][name]
                == sha256((store.root / f"{name}.jsonl").read_bytes()).hexdigest()
            )
    else:
        match = (
            "生成或登记"
            if kind == "late_snapshot"
            else "未列入"
            if kind == "undeclared"
            else "身份哈希"
        )
        with pytest.raises(ValueError, match=match):
            store.evaluation_review(plan.plan_id)


@pytest.mark.parametrize(
    "kind", ["plan", "method", "snapshot", "evidence", "outcome_chain", "outcome_time"]
)
def test_local_inconsistency_blocks_rule_review(setup, kind):
    store, _, _, _, _, snapshot, request = setup
    plan = store.add_evaluation_plan(request)
    predictions = issue(setup)
    settle(setup, predictions)
    if kind == "plan":
        rewrite(
            store, "evaluation_plans", lambda rows: rows[0].update(minimum_brier_improvement=0.1)
        )
    elif kind == "method":
        rewrite(store, "methods", lambda rows: rows[0]["files"].update(prompt="changed"))
    elif kind == "snapshot":
        digest = sha256(snapshot.read_bytes()).hexdigest()
        (store.root / "snapshots" / f"{digest}.csv").write_bytes(b"modified")
    elif kind == "evidence":
        rewrite(
            store,
            "evidence",
            lambda rows: rows[0].update(recorded_at=(BASE + timedelta(hours=2)).isoformat()),
        )
    elif kind == "outcome_chain":
        rewrite(store, "outcomes", lambda rows: rows[0].update(previous_outcome_id="missing"))
    else:
        rewrite(store, "outcomes", lambda rows: rows[0].update(recorded_at=BASE.isoformat()))
    with pytest.raises(ValueError):
        store.evaluation_review(plan.plan_id)


@pytest.mark.parametrize("threshold", [0, -0.1, True, float("inf"), float("nan")])
def test_invalid_threshold_is_rejected(setup, threshold):
    request = setup[-1].model_dump()
    request["minimum_brier_improvement"] = threshold
    with pytest.raises(ValueError):
        EvaluationPlanInput.model_validate(request)


def test_invalid_temporal_panel_and_unknown_method(setup):
    store, _, _, _, _, _, request = setup
    for field, value in [
        ("starts_at", BASE + timedelta(hours=3)),
        ("expected_panel", []),
        ("expected_panel", request.expected_panel * 2),
        ("candidate_method_id", request.reference_method_id),
    ]:
        with pytest.raises(ValueError):
            EvaluationPlanInput.model_validate(
                request.model_copy(update={field: value}).model_dump()
            )
    with pytest.raises(ValueError, match="不存在"):
        store.add_evaluation_plan(request.model_copy(update={"candidate_method_id": "unknown"}))
    assert store.records("evaluation_plans") == []


def test_cli_schema_registration_and_review_use_existing_ledger(setup, tmp_path, monkeypatch):
    store, _, _, _, _, _, request = setup
    monkeypatch.setattr("fund_research.cli.ledger", lambda ctx: store)
    path = tmp_path / "plan.json"
    path.write_text(request.model_dump_json())
    runner = CliRunner()
    prefix = ["--config", str(CONFIG)]
    schema = runner.invoke(app, [*prefix, "schema", "evaluation-plan"])
    assert schema.exit_code == 0
    assert "minimum_brier_improvement" in json.loads(schema.stdout)["required"]
    registered = runner.invoke(app, [*prefix, "evaluation-plan", str(path)])
    assert registered.exit_code == 0, registered.output
    plan_id = json.loads(registered.stdout)["plan_id"]
    result = runner.invoke(app, [*prefix, "evaluation-review", plan_id])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "not_started"
    assert store.records("predictions") == []
