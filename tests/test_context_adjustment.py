"""使用合成账本验证有界语境调整与旧预测兼容，不连接外部数据。

fixture 在临时目录建立可控时钟、两基金行情、基线方法和证据；candidate 构造固定
策略候选。通过 Ledger.add_forecast 检查基线身份、时间、快照、步长、截断和持久化，
并比较拒绝前后的预测与快照，确保失败无新增副作用。篡改 JSONL 仅模拟损坏记录；
所有输入均为本地合成数据，覆盖 models、context_adjustment 和 ledger 的共同契约。
"""

import json
from datetime import datetime, timezone
from hashlib import sha256

import pytest

from fund_research.forward import register_forward_method
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput, ForecastInput

POLICY = json.dumps(
    {
        "kind": "bounded_context_adjustment",
        "version": 1,
        "baseline_method_name": "pooled_recent_up_frequency",
        "allowed_deltas": [-0.1, -0.05, 0, 0.05, 0.1],
        "probability_floor": 0.01,
        "probability_ceiling": 0.99,
    }
)


@pytest.fixture
def setup(tmp_path):
    clock = [datetime(2026, 10, 28, 12, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: clock[0])
    base_method = register_forward_method(ledger, fund_codes=["000001", "000002"], lookback_dates=1)
    method = ledger.add_method(
        name="candidate", hypothesis="合成候选", files={"context-adjustment-policy.json": POLICY}
    )
    evidence = ledger.add_evidence(
        EvidenceInput(
            url="https://example.org/test", content="合成观点", query="测试", observed_at=clock[0]
        )
    )
    snapshot = tmp_path / "history.csv"
    snapshot.write_text(
        "fund_code,nav_date,unit_nav,observed_at,source\n000001,2026-10-28,1.0,2026-10-28T11:00:00Z,synthetic\n000002,2026-10-28,1.0,2026-10-28T11:00:00Z,synthetic\n"
    )
    common = dict(
        fund_code="000001",
        base_nav_date="2026-10-28",
        target_nav_date="2026-10-29",
        information_cutoff="2026-10-28T12:00:00Z",
        deadline="2026-10-28T12:01:00Z",
        p_up=0.5,
        method_id=base_method.method_id,
        data_snapshot_sha256=sha256(snapshot.read_bytes()).hexdigest(),
        rationale="合成",
    )
    base = ledger.add_forecast(ForecastInput(**common), snapshot=snapshot)

    def candidate(delta=0.05, p=0.55, support="directional", **changes):
        data = {
            **common,
            "method_id": method.method_id,
            "p_up": p,
            "evidence_ids": [evidence.evidence_id],
            "context_adjustment": {
                "baseline_prediction_id": base.prediction_id,
                "delta": delta,
                "support": support,
            },
            **changes,
        }
        return ForecastInput.model_validate(data)

    return ledger, snapshot, base, method, base_method, candidate, clock


def state(ledger):
    p = ledger.root / "predictions.jsonl"
    d = ledger.root / "snapshots"
    return (
        p.read_bytes() if p.exists() else None,
        {x.name: x.read_bytes() for x in d.glob("*")} if d.exists() else {},
    )


def change_record(ledger, kind, fn):
    path = ledger.root / (kind + ".jsonl")
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    fn(rows)
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


def rejected(ledger, snapshot, req, match=None):
    before = state(ledger)
    with pytest.raises(ValueError, match=match):
        ledger.add_forecast(req, snapshot=snapshot)
    assert state(ledger) == before


def test_candidate_persists_and_is_idempotent(setup):
    ledger, snapshot, base, _, _, candidate, _ = setup
    req = candidate()
    first = ledger.add_forecast(req, snapshot=snapshot)
    before = state(ledger)
    assert ledger.add_forecast(req, snapshot=snapshot).prediction_id == first.prediction_id
    assert state(ledger) == before
    saved = ledger.records("predictions")
    assert (
        len(saved) == 2
        and saved[-1]["context_adjustment"]["baseline_prediction_id"] == base.prediction_id
    )


@pytest.mark.parametrize(
    "delta,p,support",
    [
        (-0.1, 0.4, "directional"),
        (-0.05, 0.45, "directional"),
        (0, 0.5, "insufficient"),
        (0, 0.5, "directional"),
        (0.05, 0.55, "directional"),
        (0.1, 0.6, "directional"),
    ],
)
def test_permitted_deltas(setup, delta, p, support):
    ledger, snapshot, _, _, _, candidate, _ = setup
    assert ledger.add_forecast(candidate(delta, p, support), snapshot=snapshot).p_up == p


@pytest.mark.parametrize(
    "base_p,delta,p", [(0.99, 0.1, 0.99), (0.01, -0.1, 0.01), (0.0, 0, 0.01), (1.0, 0, 0.99)]
)
def test_bounds_and_zero_delta_keep_declaration(setup, base_p, delta, p):
    ledger, snapshot, _, _, _, candidate, _ = setup
    change_record(ledger, "predictions", lambda rows: rows[0].update(p_up=base_p))
    result = ledger.add_forecast(
        candidate(delta, p, "insufficient" if delta == 0 else "directional"), snapshot=snapshot
    )
    assert result.p_up == p and result.context_adjustment.delta == delta


@pytest.mark.parametrize(
    "delta,p,support",
    [(0.02, 0.52, "directional"), (0.05, 0.54, "directional"), (0.05, 0.55, "insufficient")],
)
def test_bad_delta_or_probability_rejected(setup, delta, p, support):
    ledger, snapshot, _, _, _, candidate, _ = setup
    rejected(ledger, snapshot, candidate(delta, p, support))


def test_policy_requires_decision_and_evidence(setup):
    ledger, snapshot, _, _, _, candidate, _ = setup
    rejected(ledger, snapshot, candidate(context_adjustment=None))
    rejected(ledger, snapshot, candidate(evidence_ids=[]))


def test_generic_legacy_method_compatibility(setup):
    ledger, snapshot, _, _, _, candidate, _ = setup
    method = ledger.add_method(name="generic", hypothesis="old", files={"method.txt": "old"})
    rejected(ledger, snapshot, candidate(method_id=method.method_id))
    req = candidate(method_id=method.method_id, context_adjustment=None)
    created = ledger.add_forecast(req, snapshot=snapshot)
    assert created.context_adjustment is None
    change_record(ledger, "predictions", lambda rows: rows[-1].pop("context_adjustment"))
    assert ledger.add_forecast(req, snapshot=snapshot).prediction_id == created.prediction_id


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "fund",
        "base_date",
        "target_date",
        "deadline",
        "hash",
        "mode",
        "method_name",
        "late",
        "issued_after_cutoff",
        "cutoff_after_issue",
        "method_after_cutoff",
        "baseline_method_identity",
        "candidate_method_identity",
        "duplicate_policy",
    ],
)
def test_invalid_baseline_or_method_is_rejected_before_writes(setup, mutation):
    ledger, snapshot, base, method, base_method, candidate, _ = setup

    def mutate(rows):
        p = rows[0]
        if mutation == "missing":
            p["prediction_id"] = "missing"
        elif mutation == "duplicate":
            rows.append(dict(p))
        elif mutation == "fund":
            p["fund_code"] = "000002"
        elif mutation == "base_date":
            p["base_nav_date"] = "2026-10-27"
        elif mutation == "target_date":
            p["target_nav_date"] = "2026-10-30"
        elif mutation == "deadline":
            p["deadline"] = "2026-10-28T12:02:00Z"
        elif mutation == "hash":
            p["data_snapshot_sha256"] = "a" * 64
        elif mutation == "mode":
            p["mode"] = "replay"
        elif mutation == "late":
            p["late"] = True
        elif mutation == "issued_after_cutoff":
            p["issued_at"] = "2026-10-28T12:00:01Z"
        elif mutation == "cutoff_after_issue":
            p["information_cutoff"] = "2026-10-28T12:00:01Z"

    if mutation in (
        "missing",
        "duplicate",
        "fund",
        "base_date",
        "target_date",
        "deadline",
        "hash",
        "mode",
        "late",
        "issued_after_cutoff",
        "cutoff_after_issue",
    ):
        change_record(ledger, "predictions", mutate)
    else:

        def mutate_method(rows):
            target = next(
                r
                for r in rows
                if r["method_id"]
                == (
                    method.method_id
                    if mutation in ("candidate_method_identity", "duplicate_policy")
                    else base_method.method_id
                )
            )
            if mutation == "method_name":
                from fund_research.models import method_content_id

                target["name"] = "another"
                target["method_id"] = method_content_id(
                    **{k: target[k] for k in ("name", "hypothesis", "files", "parent_method_id")}
                )
                change_record(
                    ledger, "predictions", lambda p: p[0].update(method_id=target["method_id"])
                )
            elif mutation == "method_after_cutoff":
                target["recorded_at"] = "2026-10-28T12:00:01Z"
            elif mutation == "duplicate_policy":
                target["files"]["nested/context-adjustment-policy.json"] = POLICY
            else:
                target["files"]["corrupt.txt"] = "changed"

        change_record(ledger, "methods", mutate_method)
    rejected(ledger, snapshot, candidate())


@pytest.mark.parametrize("value", [True, False, "0.1", "invalid"])
def test_adjustment_delta_rejects_boolean_and_strings(setup, value):
    _, _, base, _, _, candidate, _ = setup
    with pytest.raises(ValueError):
        candidate(
            context_adjustment={
                "baseline_prediction_id": base.prediction_id,
                "delta": value,
                "support": "directional",
            }
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", True),
        ("version", 1.0),
        ("version", "1"),
        ("allowed_deltas", [0, True]),
        ("allowed_deltas", [0, "0.1"]),
        ("probability_floor", False),
        ("probability_floor", "0.01"),
        ("probability_ceiling", True),
        ("probability_ceiling", "0.99"),
    ],
)
def test_policy_rejects_non_numeric_or_invalid_version(field, value):
    from fund_research.context_adjustment import ContextPolicy

    data = json.loads(POLICY)
    data[field] = value
    with pytest.raises(ValueError):
        ContextPolicy.model_validate(data)


def test_integer_numeric_values_are_valid(setup):
    from fund_research.context_adjustment import ContextPolicy

    policy = ContextPolicy.model_validate(
        {
            **json.loads(POLICY),
            "allowed_deltas": [0, 1, -1],
            "probability_floor": 0,
            "probability_ceiling": 1,
        }
    )
    assert (
        policy.allowed_deltas == [0, 1, -1]
        and policy.probability_floor == 0
        and policy.probability_ceiling == 1
    )
    ledger, snapshot, _, _, _, candidate, _ = setup
    assert (
        ledger.add_forecast(
            candidate(delta=0, p=0.5, support="insufficient"), snapshot=snapshot
        ).context_adjustment.delta
        == 0
    )


@pytest.mark.parametrize(
    "field,value",
    [("support", "invalid"), ("delta", True), ("delta", "0.05"), ("delta", float("nan"))],
)
def test_model_copy_invalid_adjustment_rejected_before_writes(setup, field, value):
    ledger, snapshot, _, _, _, candidate, _ = setup
    valid = candidate()
    corrupted = valid.context_adjustment.model_copy(update={field: value})
    rejected(ledger, snapshot, valid.model_copy(update={"context_adjustment": corrupted}))


def test_named_candidate_requires_policy_for_new_forecast(setup):
    ledger, snapshot, _, _, _, candidate, _ = setup
    method = ledger.add_method(
        name="codex_context_bounded_adjustment",
        hypothesis="旧自然语言",
        files={"method.txt": "旧方案"},
    )
    rejected(ledger, snapshot, candidate(method_id=method.method_id, context_adjustment=None))


def test_named_candidate_with_policy_and_decision_succeeds(setup):
    ledger, snapshot, _, _, _, candidate, _ = setup
    method = ledger.add_method(
        name="codex_context_bounded_adjustment",
        hypothesis="机器策略",
        files={"context-adjustment-policy.json": POLICY},
    )
    req = candidate(method_id=method.method_id)
    saved = ledger.add_forecast(req, snapshot=snapshot)
    assert saved.context_adjustment == req.context_adjustment
    assert ledger.add_forecast(req, snapshot=snapshot).prediction_id == saved.prediction_id


def test_named_legacy_forecast_without_decision_remains_readable_and_idempotent(setup):
    from fund_research.models import Forecast, method_content_id

    ledger, snapshot, _, _, _, candidate, _ = setup
    old = ledger.add_method(
        name="legacy_placeholder", hypothesis="历史方法", files={"method.txt": "历史自然语言"}
    )
    original = candidate(method_id=old.method_id, context_adjustment=None)
    saved = ledger.add_forecast(original, snapshot=snapshot)
    identity = {
        "name": "codex_context_bounded_adjustment",
        "hypothesis": old.hypothesis,
        "files": old.files,
        "parent_method_id": old.parent_method_id,
    }
    old_id = method_content_id(**identity)

    def edit_method(rows):
        row = next(x for x in rows if x["method_id"] == old.method_id)
        row.update(name=identity["name"], method_id=old_id)

    def edit_prediction(rows):
        row = next(x for x in rows if x["prediction_id"] == saved.prediction_id)
        row["method_id"] = old_id
        row.pop("context_adjustment")

    change_record(ledger, "methods", edit_method)
    change_record(ledger, "predictions", edit_prediction)
    historical = next(
        Forecast.model_validate(x)
        for x in ledger.records("predictions")
        if x["prediction_id"] == saved.prediction_id
    )
    assert historical.context_adjustment is None
    retry = original.model_copy(update={"method_id": old_id})
    before = state(ledger)
    assert ledger.add_forecast(retry, snapshot=snapshot).prediction_id == saved.prediction_id
    assert state(ledger) == before
