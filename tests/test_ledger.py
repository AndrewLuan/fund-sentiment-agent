"""用合成净值验证账本的研究约束，不访问网络或产生真实基金预测。

fixtures 提供可控时钟、方法与 CSV；测试覆盖证据重复保留、未来信息拒绝、
pending/结算/更正的追加语义、回放隔离和按日期等权评分。原始来源时间文字
随证据保存，但不能绕过较晚获取或登记的信息截止检查。
日期回归覆盖前向、回放与结算入口：拒绝日内/时区/空日期且不追加记录或归档快照。
预测直接引用的证据若明确关联其他基金则拒绝；空标签与包含目标基金的标签继续允许。
依赖 Ledger/Pydantic 与 pytest 的临时目录，所有写入限于测试目录。
"""

import json
from datetime import date, datetime, timezone
from hashlib import sha256

import pandas as pd
import pytest

from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, ForecastInput


@pytest.fixture
def setup(tmp_path):
    clock = [datetime(2026, 10, 28, 12, tzinfo=timezone.utc)]
    store = Ledger(tmp_path / "records", clock=lambda: clock[0])
    method = store.add_method(name="test", hypothesis="合成数据验证", files={"method.md": "p=0.8"})
    history = pd.DataFrame(
        [
            {
                "fund_code": "000001",
                "nav_date": "2026-10-27",
                "unit_nav": 1.0,
                "observed_at": "2026-10-28T11:00:00Z",
                "source": "synthetic-test",
            },
            {
                "fund_code": "000001",
                "nav_date": "2026-10-28",
                "unit_nav": 1.1,
                "observed_at": "2026-10-28T11:00:00Z",
                "source": "synthetic-test",
            },
        ]
    )
    snapshot = tmp_path / "nav.csv"
    history.to_csv(snapshot, index=False)
    request = ForecastInput(
        fund_code="000001",
        base_nav_date="2026-10-28",
        target_nav_date="2026-10-29",
        information_cutoff="2026-10-28T12:00:00Z",
        deadline="2026-10-28T12:01:00Z",
        p_up=0.8,
        method_id=method.method_id,
        data_snapshot_sha256=sha256(snapshot.read_bytes()).hexdigest(),
        rationale="合成案例",
    )
    return store, clock, history, snapshot, request


def test_repeated_evidence_and_versioned_methods_are_preserved(setup):
    store, clock, *_ = setup
    evidence = EvidenceInput(
        url="https://example.com/post", content="快跑", query="行业情绪", observed_at=clock[0]
    )
    first, second = store.add_evidence(evidence), store.add_evidence(evidence)
    assert first.evidence_id != second.evidence_id
    assert len(store.records("evidence")) == 2
    old = store.records("methods")[0]
    new = store.add_method(
        name="test",
        hypothesis="新假设",
        files={"method.md": "p=0.2"},
        parent_method_id=old["method_id"],
    )
    assert new.method_id != old["method_id"]
    assert store.records("methods")[0]["files"]["method.md"] == "p=0.8"


@pytest.mark.parametrize("mode", ["forward", "replay"])
@pytest.mark.parametrize(
    "funds,allowed", [([], True), (["000001", "000002"], True), (["000002"], False)]
)
def test_direct_evidence_fund_declaration_checked_before_forecast_write(
    setup, mode, funds, allowed
):
    store, clock, _, snapshot, request = setup
    source = store.add_evidence(
        EvidenceInput(
            url="https://example.com/evidence",
            content="合成表达",
            query="合成",
            observed_at=clock[0],
            related_funds=funds,
        )
    )
    request = request.model_copy(update={"evidence_ids": [source.evidence_id], "mode": mode})
    if allowed:
        saved = store.add_forecast(request, snapshot=snapshot)
        assert store.add_forecast(request, snapshot=snapshot) == saved
    else:
        with pytest.raises(ValueError, match="证据相关基金列表不包含预测基金"):
            store.add_forecast(request, snapshot=snapshot)
        assert store.records("predictions") == []
        assert not (store.root / "snapshots").exists()


def test_existing_forecast_retry_preserves_historical_conflicting_evidence(setup):
    store, clock, _, snapshot, request = setup
    source = store.add_evidence(
        EvidenceInput(
            url="https://example.com/legacy",
            content="旧证据",
            query="合成",
            observed_at=clock[0],
            related_funds=["000001"],
        )
    )
    request = request.model_copy(update={"evidence_ids": [source.evidence_id]})
    saved = store.add_forecast(request, snapshot=snapshot)
    path = store.root / "evidence.jsonl"
    legacy = json.loads(path.read_text())
    legacy["related_funds"] = ["000002"]
    path.write_text(json.dumps(legacy) + "\n")
    original = (store.root / "predictions.jsonl").read_bytes()
    assert store.add_forecast(request, snapshot=snapshot) == saved
    assert (store.root / "predictions.jsonl").read_bytes() == original


def test_future_information_rejected(setup):
    store, clock, history, snapshot, request = setup
    history["observed_at"] = "2026-10-28T12:00:30Z"
    history.to_csv(snapshot, index=False)
    request = request.model_copy(
        update={"data_snapshot_sha256": sha256(snapshot.read_bytes()).hexdigest()}
    )
    clock[0] = datetime(2026, 10, 28, 12, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="截止时间之后"):
        store.add_forecast(request, snapshot=snapshot)
    assert store.records("predictions") == []


@pytest.mark.parametrize(
    "provenance",
    [None, {"source_times": [{"role": "publication", "text": "1999-01-01"}]}],
)
def test_late_evidence_cannot_be_backdated_by_old_publication(setup, provenance):
    store, clock, _, snapshot, request = setup
    clock[0] = datetime(2026, 10, 28, 12, 1, tzinfo=timezone.utc)
    evidence = store.add_evidence(
        EvidenceInput(
            url="https://example.com/post",
            content="历史帖子",
            query="情绪",
            observed_at=clock[0],
            published_at="2026-10-01T00:00:00Z",
            provenance=provenance,
        )
    )
    with pytest.raises(ValueError, match="之后登记或取得"):
        store.add_forecast(
            request.model_copy(update={"evidence_ids": [evidence.evidence_id]}), snapshot=snapshot
        )


def test_pending_settled_and_correction_append_without_rewriting(setup):
    store, clock, history, snapshot, request = setup
    prediction = store.add_forecast(request, snapshot=snapshot)
    original = store.records("predictions")
    assert store.settle(prediction.prediction_id, history).status == "pending"
    clock[0] = datetime(2026, 10, 30, 12, tzinfo=timezone.utc)
    result = pd.concat(
        [
            history,
            pd.DataFrame(
                [
                    {
                        "fund_code": "000001",
                        "nav_date": "2026-10-29",
                        "unit_nav": 1.21,
                        "observed_at": "2026-10-30T11:00:00Z",
                        "source": "synthetic-test",
                    }
                ]
            ),
        ]
    )
    settled = store.settle(prediction.prediction_id, result)
    assert settled.actual_return == pytest.approx(0.1)
    assert store.settle(prediction.prediction_id, result).outcome_id == settled.outcome_id
    result.loc[result.nav_date == "2026-10-29", "unit_nav"] = 0.99
    corrected = store.settle(
        prediction.prediction_id, result, event_flags=["dividend"], events_checked=True
    )
    assert corrected.previous_outcome_id == settled.outcome_id
    assert corrected.actual_return == pytest.approx(-0.1)
    assert len(store.records("outcomes")) == 3
    assert store.records("predictions") == original
    assert store.settle(prediction.prediction_id, history).outcome_id == corrected.outcome_id
    assert store.settle(prediction.prediction_id, result).outcome_id == corrected.outcome_id
    score = store.score()["groups"][f"forward_on_time/{request.method_id}"]
    assert score["brier_score"] == pytest.approx(0.64)
    assert score["event_flagged"] == 1
    assert store.score()["forecast_coverage"] is None


def test_hash_mismatch_and_nonadjacent_dates_rejected(setup):
    store, _, history, snapshot, request = setup
    with pytest.raises(ValueError, match="哈希"):
        store.add_forecast(
            request.model_copy(update={"data_snapshot_sha256": "0" * 64}), snapshot=snapshot
        )
    with pytest.raises(ValueError, match="不是下一估值日"):
        store.add_forecast(
            request.model_copy(update={"base_nav_date": date(2026, 10, 27)}), snapshot=snapshot
        )


@pytest.mark.parametrize("mode", ["forward", "replay"])
@pytest.mark.parametrize("value", ["2026-10-28T23:30:00", "2026-10-28T00:00:00+08:00", "NaT"])
def test_invalid_nav_dates_do_not_create_forecasts_or_snapshots(setup, mode, value):
    store, _, history, snapshot, request = setup
    invalid = history.tail(1).copy()
    invalid["nav_date"] = value
    invalid.to_csv(snapshot, index=False)
    request = request.model_copy(
        update={"mode": mode, "data_snapshot_sha256": sha256(snapshot.read_bytes()).hexdigest()}
    )
    expected = "nav_date must be a valid YYYY-MM-DD" if mode == "forward" else "nav_date 必须"
    with pytest.raises(ValueError, match=expected):
        store.add_forecast(request, snapshot=snapshot)
    assert store.records("predictions") == []
    assert not (store.root / "snapshots").exists()


@pytest.mark.parametrize("value", ["2026-10-28T23:30:00", "2026-10-28T00:00:00+08:00", "NaT"])
def test_invalid_nav_dates_do_not_append_settlement(setup, value):
    store, _, history, snapshot, request = setup
    prediction = store.add_forecast(request, snapshot=snapshot)
    store.settle(prediction.prediction_id, history)
    predictions = (store.root / "predictions.jsonl").read_bytes()
    outcomes = (store.root / "outcomes.jsonl").read_bytes()
    invalid = history.tail(1).copy()
    invalid["nav_date"] = value
    with pytest.raises(ValueError, match="nav_date 必须"):
        store.settle(prediction.prediction_id, invalid)
    assert (store.root / "predictions.jsonl").read_bytes() == predictions
    assert (store.root / "outcomes.jsonl").read_bytes() == outcomes


def test_duplicate_forecast_is_idempotent_and_changed_request_is_rejected(setup):
    store, clock, _, snapshot, request = setup
    first = store.add_forecast(request, snapshot=snapshot)
    assert store.add_forecast(request, snapshot=snapshot).prediction_id == first.prediction_id
    assert len(store.records("predictions")) == 1
    with pytest.raises(ValueError, match="已有预测"):
        store.add_forecast(request.model_copy(update={"p_up": 0.3}), snapshot=snapshot)
    assert store.score(expected_count=1)["forecast_coverage"] == 1
    clock[0] = datetime(2026, 10, 30, 12, tzinfo=timezone.utc)
    assert store.add_forecast(request, snapshot=snapshot).issued_at == first.issued_at


def test_multiple_methods_do_not_inflate_coverage(setup):
    store, _, _, snapshot, request = setup
    store.add_forecast(request, snapshot=snapshot)
    alternative = store.add_method(name="other", hypothesis="另一个候选", files={"m.md": "p=0.3"})
    store.add_forecast(
        request.model_copy(update={"method_id": alternative.method_id}), snapshot=snapshot
    )
    report = store.score(expected_count=1)
    assert set(report["forecast_coverage_by_method"].values()) == {1.0}
    assert report["forecast_coverage"] is None


def test_replay_is_separate_and_late_is_not_on_time(setup):
    store, clock, _, snapshot, request = setup
    clock[0] = datetime(2026, 10, 28, 12, 2, tzinfo=timezone.utc)
    late = store.add_forecast(request, snapshot=snapshot)
    assert late.late
    replay = request.model_copy(
        update={
            "mode": "replay",
            "base_nav_date": date(2026, 10, 26),
            "target_nav_date": date(2026, 10, 27),
        }
    )
    store.add_forecast(replay, snapshot=snapshot)
    groups = store.score()["groups"]
    assert f"forward_on_time/{request.method_id}" not in groups
    assert groups[f"forward_late/{request.method_id}"]["pending"] == 1
    assert groups[f"replay/{request.method_id}"]["pending"] == 1


def test_invalid_tail_is_not_silently_ignored(setup):
    store, *_ = setup
    (store.root / "predictions.jsonl").write_text('{"truncated":', encoding="utf-8")
    with pytest.raises(ValueError):
        store.score()


def test_reused_test_cases_are_marked_as_development(setup):
    store, *_ = setup
    result = {
        "status": "completed",
        "test_predictions": [{"fund_code": "000001", "target_nav_date": "2026-10-01"}],
    }
    first = store.add_experiment(result)
    assert first["result"]["evaluation_status"] == "first_recorded_historical_holdout"
    second = store.add_experiment(result)
    assert second["result"]["evaluation_status"] == "development_reuse"
    assert second["result"]["previously_evaluated_cases"] == 1


def test_failed_after_test_access_still_counts_as_used(setup):
    store, *_ = setup
    cases = [{"fund_code": "000001", "target_nav_date": "2026-10-01"}]
    store.add_experiment({"status": "failed", "evaluated_test_cases": cases})
    retry = store.add_experiment({"status": "completed", "test_predictions": cases})
    assert retry["result"]["evaluation_status"] == "development_reuse"
