"""使用隔离账本验证舆情预测的只读时序评分和恢复边界。"""

import json
import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_forward_cycle_accounts_v2 as v2_fixtures
import test_sentiment_forecast_intent as fixtures
from filelock import FileLock

from fund_research import forward_cycle_registry as cycles
from fund_research import nav_snapshot_csv
from fund_research import sentiment_forecast_intent as intents
from fund_research.models import EvidenceInput, ForecastInput
from fund_research.sentiment_timing_score import _account_state, score_sentiment_timing
from fund_research.settlement_input_registry import register_settlement_input


@pytest.fixture
def rig(tmp_path, request):
    ledger, paper, context, now = v2_fixtures.rig.__wrapped__(tmp_path.resolve())
    method = ledger.add_method(
        name="sentiment", hypothesis="synthetic", files={"prompt": "fixture"}
    )
    evidence = [
        ledger.add_evidence(
            EvidenceInput(
                url="https://example.org/a",
                content="same",
                query="q",
                observed_at=now[0],
                related_funds=["000001"],
            )
        )
        for _ in range(2)
    ]
    prepared = cycles.prepare_cycle_v2(ledger, paper, context)
    append = ledger._append

    def delayed_proof(name, row):
        result = append(name, row)
        if getattr(request, "param", False) and name == cycles._PROOFS:
            now[0] += timedelta(seconds=1)
        return result

    ledger._append = delayed_proof
    try:
        cycle = cycles.freeze_cycle(ledger, paper, prepared["context"])
    finally:
        ledger._append = append
    setup = ledger, paper, context, now, method, evidence, cycle
    session = SimpleNamespace(
        lock=FileLock(str(tmp_path / "project.lock")),
        ledger=ledger,
        paper=paper,
        clock=lambda: now[0],
    )
    return setup, session


def _prepared(
    rig,
    *,
    same_input=False,
    same_forecast=False,
    same_persistence=False,
    monkeypatch=None,
    interrupt=False,
    late=False,
):
    setup, session = rig
    ledger, paper, _, now, _, _, _ = setup
    now[0] += timedelta(seconds=1)
    bundle, request = fixtures.prepare(setup)
    if not same_input:
        now[0] += timedelta(seconds=1)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    if not same_forecast:
        now[0] += timedelta(seconds=1)
    original = ledger._append

    def altered(name, item):
        if interrupt and name == intents._PERSISTENCES:
            raise OSError("synthetic interruption")
        result = original(name, item)
        if name == "predictions":
            if late:
                now[0] = request.deadline + timedelta(seconds=1)
            elif not same_persistence:
                now[0] += timedelta(microseconds=1)
        return result

    ledger._append = altered
    try:
        if interrupt:
            with pytest.raises(OSError, match="interruption"):
                intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])
            result = None
        else:
            result = intents.add_sentiment_forecast(
                ledger, paper, intent_id=event["event"]["intent_id"]
            )
    finally:
        ledger._append = original
    return request, event, result


def test_verified_pending_and_legacy_raw_are_separate(rig):
    setup, session = rig
    ledger, _, context, now, _, _, _ = setup
    direct = ledger.add_method(name="direct", hypothesis="fixture", files={"x": "y"})
    request, _, result = _prepared(rig)
    ledger.add_forecast(
        ForecastInput.model_validate(
            request.model_copy(update={"method_id": direct.method_id}).model_dump()
        ),
        snapshot=Path(context["snapshot_path"]),
    )
    report = score_sentiment_timing(session)
    states = {row["prediction_id"]: row["status"] for row in report["prediction_timing"]}
    assert states[result["prediction"].prediction_id] == "eligible"
    assert list(states.values()).count("unknown") == 1
    assert report["raw_legacy"]["score"] == ledger.score()
    group = report["timing_verified"]["groups"][request.method_id]
    assert group["issued"] == 1 and group["settled"] == 0 and group["pending"] == 1
    assert report["source_authentication"] == "unknown"
    assert report["inference_authentication"] == "caller_declared"
    assert report["account_policy_authentication"] == "current_content_only"
    assert not report["alert_authorized"]


@pytest.mark.parametrize(
    "same_input,same_forecast,same_persistence",
    [(True, False, False), (False, True, False), (False, False, True)],
)
def test_equal_time_boundaries_remain_unknown(rig, same_input, same_forecast, same_persistence):
    _prepared(
        rig, same_input=same_input, same_forecast=same_forecast, same_persistence=same_persistence
    )
    report = score_sentiment_timing(rig[1])
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}


def test_cycle_and_input_same_time_stays_unknown(rig):
    setup, session = rig
    ledger, paper, _, now, _, _, _ = setup
    bundle, request = fixtures.prepare(setup)
    now[0] += timedelta(seconds=1)
    event = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def later(name, row):
        saved = append(name, row)
        if name == "predictions":
            now[0] += timedelta(microseconds=1)
        return saved

    ledger._append = later
    try:
        intents.add_sentiment_forecast(ledger, paper, intent_id=event["event"]["intent_id"])
    finally:
        ledger._append = append
    report = score_sentiment_timing(session)
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert "cycle and input" in report["prediction_timing"][0]["reason"]


def test_v1_cycle_remains_raw_available_and_timing_unknown(tmp_path):
    setup = fixtures.setup.__wrapped__(tmp_path.resolve())
    ledger, paper, _, now, _, _, cycle = setup
    context = cycle["context"]
    with sqlite3.connect(paper.path) as db:
        state = json.loads(
            db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
        )
        state["policy"] = {
            "funds": sorted(context["funds"]),
            "rules": context["funds"],
            **context["thresholds"],
        }
        db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
    session = SimpleNamespace(
        lock=FileLock(str(tmp_path / "project.lock")),
        ledger=ledger,
        paper=paper,
        clock=lambda: now[0],
    )
    _, _, prediction = _prepared((setup, session))
    assert prediction["timing_score_eligibility"] == "eligible_if_other_checks_pass"
    assert prediction["authenticated_timing_score_eligibility"] == "unknown"
    report = score_sentiment_timing(session)
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}
    assert report["raw_legacy"]["score"] == ledger.score()


@pytest.mark.parametrize("rig", [True], indirect=True)
@pytest.mark.parametrize("delay,expected", [(0, "unknown"), (1, "eligible")])
def test_v2_proof_observation_strictly_precedes_input(rig, monkeypatch, delay, expected):
    setup, session = rig
    ledger, paper, _, now, _, _, cycle = setup
    assert cycles.cycle_proof_lower_bound(cycle) == now[0]
    assert datetime.fromisoformat(cycle["proof"]["completed_at"]) < now[0]
    now[0] += timedelta(seconds=delay)
    bundle, request = fixtures.prepare(setup)
    now[0] += timedelta(seconds=1)
    intent = intents.freeze_forecast_intent(ledger, paper, bundle_id=bundle, request=request)
    now[0] += timedelta(seconds=1)
    append = ledger._append

    def advance_prediction(name, row):
        result = append(name, row)
        if name == "predictions":
            now[0] += timedelta(microseconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", advance_prediction)
    prediction = intents.add_sentiment_forecast(
        ledger, paper, intent_id=intent["event"]["intent_id"]
    )
    assert prediction["timing_score_eligibility"] == "eligible_if_other_checks_pass"
    assert prediction["cycle_order_authentication"] == (
        "unknown" if delay == 0 else "recorded_before"
    )
    report = score_sentiment_timing(session)
    assert report["prediction_timing"][0]["status"] == expected


def test_v2_cutoff_before_proof_observation_is_rejected(rig):
    setup, _ = rig
    with pytest.raises(ValueError, match="cutoff outside cycle"):
        fixtures.fixtures.freeze(setup, information_cutoff=setup[3][0] - timedelta(seconds=1))


@pytest.mark.parametrize("failure,expected", [("interrupt", "unknown"), ("late", "late")])
def test_interrupted_or_after_deadline_persistence(rig, monkeypatch, failure, expected):
    _prepared(
        rig, monkeypatch=monkeypatch, interrupt=failure == "interrupt", late=failure == "late"
    )
    report = score_sentiment_timing(rig[1])
    assert report["prediction_timing"][0]["status"] == expected
    assert report["timing_verified"]["groups"] == {}


def test_settled_score_uses_bound_result_and_date_weighting(rig):
    setup, session = rig
    ledger, _, context, now, _, _, _ = setup
    request, _, result = _prepared(rig)
    now[0] += timedelta(days=2)
    stamp = now[0].isoformat()
    raw = (
        "fund_code,nav_date,unit_nav,observed_at,source\n"
        f"000001,{context['base_nav_date']},1.2,{stamp},NA\n"
        f"000001,{context['target_nav_date']},1.3,{stamp},NA\n"
    ).encode()
    registration = register_settlement_input(ledger, raw)["registration"]["registration_id"]
    ledger.settle_registered(result["prediction"].prediction_id, registration, request_id="fixture")
    report = score_sentiment_timing(session)
    group = report["timing_verified"]["groups"][request.method_id]
    assert group["settled"] == 1 and group["direction_accuracy"] == 1
    assert group["brier_score"] == pytest.approx(0.09)


def test_settled_legacy_result_cannot_enter_verified_score(rig):
    setup, session = rig
    ledger, _, context, now, _, _, _ = setup
    _, _, result = _prepared(rig)
    now[0] += timedelta(days=2)
    stamp = now[0].isoformat()
    payload = (
        "fund_code,nav_date,unit_nav,observed_at,source\n"
        f"000001,{context['base_nav_date']},1.2,{stamp},NA\n"
        f"000001,{context['target_nav_date']},1.3,{stamp},NA\n"
    ).encode()
    history = nav_snapshot_csv.parse_nav_snapshot_csv(payload, now=now[0])["history"]
    ledger.settle(result["prediction"].prediction_id, history)
    report = score_sentiment_timing(session)
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}
    assert next(iter(report["raw_legacy"]["score"]["groups"].values()))["settled"] == 1


def test_ambiguous_intent_cannot_authorize_scoring(rig):
    setup, session = rig
    ledger = setup[0]
    _prepared(rig)
    path = ledger.root / f"{intents._EVENTS}.jsonl"
    path.write_bytes(path.read_bytes() * 2)
    report = score_sentiment_timing(session)
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}


@pytest.mark.parametrize("damage", ["proof", "evidence", "parser", "guard"])
def test_damaged_dependencies_are_unknown(rig, monkeypatch, damage):
    setup, session = rig
    ledger, paper, _, _, _, _, _ = setup
    _prepared(rig)
    if damage == "proof":
        path = ledger.root / f"{intents._PERSISTENCES}.jsonl"
        rows = ledger._read(intents._PERSISTENCES)
        rows[0]["proof_sha256"] = "0" * 64
        path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    elif damage == "evidence":
        (ledger.root / "evidence.jsonl").unlink()
    elif damage == "parser":
        monkeypatch.setattr(nav_snapshot_csv, "PARSER_ID", "changed")
    else:
        path = Path(paper.path)
        moved = path.with_name("moved.sqlite3")
        path.rename(moved)
        path.write_bytes(moved.read_bytes())
    report = score_sentiment_timing(session)
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert not report["timing_verified"]["groups"]


@pytest.mark.parametrize("phase", ["intent", "archive_recheck"])
def test_account_write_during_read_snapshot_is_detected(rig, monkeypatch, phase):
    import fund_research.sentiment_timing_score as scoring

    setup, session = rig
    _, paper, _, _, _, _, _ = setup
    _prepared(rig)
    with sqlite3.connect(paper.path) as db:
        db.execute("PRAGMA journal_mode=WAL")
    original = (
        intents.verify_forecast_prediction
        if phase == "intent"
        else scoring._forecast_snapshot_history
    )
    changed = []

    def concurrent(*args, **kwargs):
        result = original(*args, **kwargs)
        if not changed and (phase == "intent" or len(calls) == 2):
            with sqlite3.connect(paper.path) as db:
                raw = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
                state = json.loads(raw)
                state["synthetic_revision"] = 1
                db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
                db.commit()
            changed.append(True)
        return result

    calls = []

    def instrumented(*args, **kwargs):
        calls.append(True)
        return concurrent(*args, **kwargs)

    target = intents if phase == "intent" else scoring
    method = "verify_forecast_prediction" if phase == "intent" else "_forecast_snapshot_history"
    monkeypatch.setattr(target, method, instrumented)
    report = score_sentiment_timing(session)
    assert changed
    assert report["account_view_status"] == "unknown"
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}


def test_account_write_during_release_identity_check_is_detected(rig, monkeypatch):
    import fund_research.sentiment_timing_score as scoring

    setup, session = rig
    _, paper, _, now, _, _, _ = setup
    _prepared(rig)
    with sqlite3.connect(paper.path) as db:
        db.execute("PRAGMA journal_mode=WAL")
    original = scoring._paper_identity
    calls = []

    def concurrent(paper_store):
        result = original(paper_store)
        calls.append(True)
        if len(calls) == 3:
            with sqlite3.connect(paper.path) as db:
                raw = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
                state = json.loads(raw)
                state["account_id"] = "other"
                db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
                db.commit()
            now[0] += timedelta(seconds=1)
        return result

    monkeypatch.setattr(scoring, "_paper_identity", concurrent)
    report = score_sentiment_timing(session)
    assert len(calls) == 3
    assert report["account_view_status"] == "unknown"
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}
    assert datetime.fromisoformat(report["observed_at"]) < now[0]


def test_observed_time_describes_snapshot_before_later_changes(rig, monkeypatch):
    import fund_research.sentiment_timing_score as scoring

    setup, session = rig
    _, paper, _, now, _, _, _ = setup
    _prepared(rig)
    original = scoring._groups

    def later(cases):
        result = original(cases)
        with sqlite3.connect(paper.path) as db:
            raw = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
            state = json.loads(raw)
            state["account_id"] = "other"
            db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
            db.commit()
        now[0] += timedelta(seconds=1)
        return result

    monkeypatch.setattr(scoring, "_groups", later)
    report = score_sentiment_timing(session)
    assert report["account_view_status"] == "stable"
    assert report["account_view_scope"] == "sqlite_snapshot_at_observed_at"
    assert report["prediction_timing"][0]["status"] == "eligible"
    assert datetime.fromisoformat(report["observed_at"]) < now[0]


@pytest.mark.parametrize("damage", ["identity", "other_identity", "funds", "rules", "threshold"])
def test_account_identity_and_policy_must_match_frozen_cycle(rig, damage):
    setup, session = rig
    _, paper, _, _, _, _, _ = setup
    _prepared(rig)
    with sqlite3.connect(paper.path) as db:
        account = "frequency" if damage == "other_identity" else "sentiment"
        raw = db.execute("SELECT state FROM accounts WHERE id=?", (account,)).fetchone()[0]
        state = json.loads(raw)
        if damage in ("identity", "other_identity"):
            state["account_id"] = "other"
        elif damage == "funds":
            state["policy"]["funds"] = []
        elif damage == "rules":
            state["policy"]["rules"] = {}
        else:
            state["policy"]["buy_threshold"] = 0.8
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
        db.commit()
    report = score_sentiment_timing(session)
    assert report["prediction_timing"][0]["status"] == "unknown"
    if damage in {"identity", "other_identity"}:
        assert "paper account identity" in report["prediction_timing"][0]["reason"]
    else:
        reason = report["prediction_timing"][0]["reason"]
        assert "account" in reason and ("policy" in reason or "snapshot" in reason)
    assert report["timing_verified"]["groups"] == {}


@pytest.mark.parametrize("damage", ["duplicate_other", "missing_pk", "extra_column", "trigger"])
def test_accounts_schema_and_all_identities_fail_closed(rig, damage):
    setup, session = rig
    ledger, paper, _, _, _, _, _ = setup
    _prepared(rig)
    raw_score = ledger.forecast_report()["score"]
    with sqlite3.connect(paper.path) as db:
        if damage in {"duplicate_other", "missing_pk"}:
            db.execute("ALTER TABLE accounts RENAME TO old_accounts")
            db.execute("CREATE TABLE accounts (id TEXT, state TEXT NOT NULL)")
            if damage == "duplicate_other":
                raw = db.execute("SELECT state FROM old_accounts WHERE id='frequency'").fetchone()[
                    0
                ]
                invalid = json.loads(raw)
                invalid["account_id"] = "tampered"
                db.execute("INSERT INTO accounts VALUES (?,?)", ("frequency", json.dumps(invalid)))
            db.execute("INSERT INTO accounts SELECT * FROM old_accounts")
            db.execute("DROP TABLE old_accounts")
        elif damage == "extra_column":
            db.execute("ALTER TABLE accounts ADD COLUMN extra TEXT")
        else:
            db.execute(
                "CREATE TRIGGER deny_account BEFORE UPDATE ON AcCoUnTs "
                "BEGIN SELECT RAISE(ABORT, 'blocked'); END"
            )
        db.commit()
    report = score_sentiment_timing(session)
    assert report["account_view_status"] == "unknown"
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}
    assert report["raw_legacy"]["score"] == raw_score


def test_ambiguous_other_account_json_does_not_authorize_scoring(rig):
    setup, session = rig
    _, paper, _, _, _, _, _ = setup
    _prepared(rig)
    with sqlite3.connect(paper.path) as db:
        raw = db.execute("SELECT state FROM accounts WHERE id='frequency'").fetchone()[0]
        raw = raw.replace('"account_id":', '"account_id": "tampered", "account_id":', 1)
        db.execute("UPDATE accounts SET state=? WHERE id='frequency'", (raw,))
        db.commit()
    report = score_sentiment_timing(session)
    assert report["account_view_status"] == "unknown"
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}


@pytest.mark.parametrize("literal", ["1e999", "-1e999", "1e309", "-1e309"])
def test_nested_overflowed_account_float_is_unknown(rig, literal):
    setup, session = rig
    ledger, paper, _, _, _, _, _ = setup
    _prepared(rig)
    raw_score = ledger.forecast_report()["score"]
    with sqlite3.connect(paper.path) as db:
        raw = db.execute("SELECT state FROM accounts WHERE id='frequency'").fetchone()[0]
        state = json.loads(raw)
        state["synthetic_nested"] = [{"inner": ["OVERFLOW_TOKEN"]}]
        raw = json.dumps(state).replace('"OVERFLOW_TOKEN"', literal)
        db.execute("UPDATE accounts SET state=? WHERE id='frequency'", (raw,))
        db.commit()
    report = score_sentiment_timing(session)
    assert report["account_view_status"] == "unknown"
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert "nonfinite" in report["prediction_timing"][0]["reason"]
    assert report["timing_verified"]["groups"] == {}
    assert report["raw_legacy"]["score"] == raw_score


def test_account_state_preserves_finite_float_semantics():
    state = _account_state('{"account_id":"synthetic","numbers":[1e308,-0.0,5e-324]}')
    first, zero, tiny = state["numbers"]
    assert first == 1e308 and math.isfinite(first)
    assert zero == 0.0 and math.copysign(1.0, zero) == -1.0
    assert tiny == 5e-324 and math.isfinite(tiny)


@pytest.mark.parametrize(
    "index_sql",
    [
        "CREATE UNIQUE INDEX account_state_unique ON accounts(state)",
        "CREATE UNIQUE INDEX account_partial_id ON accounts(id) WHERE state <> ''",
        "CREATE UNIQUE INDEX account_expression ON accounts(lower(id))",
        "CREATE UNIQUE INDEX account_nocase ON accounts(id COLLATE NOCASE)",
    ],
)
def test_additional_account_constraints_are_unknown(rig, index_sql):
    setup, session = rig
    _, paper, _, _, _, _, _ = setup
    _prepared(rig)
    with sqlite3.connect(paper.path) as db:
        db.execute(index_sql)
        db.commit()
    report = score_sentiment_timing(session)
    assert report["account_view_status"] == "unknown"
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}


def test_standard_nonunique_and_redundant_account_indexes_are_allowed(rig):
    setup, session = rig
    _, paper, _, _, _, _, _ = setup
    _prepared(rig)
    with sqlite3.connect(paper.path) as db:
        db.execute("CREATE INDEX normal_account_lookup ON accounts(state)")
        db.execute("CREATE UNIQUE INDEX redundant_id ON accounts(id,state)")
        db.commit()
    report = score_sentiment_timing(session)
    assert report["account_view_status"] == "stable"
    assert report["prediction_timing"][0]["status"] == "eligible"


@pytest.mark.parametrize("phase", ["intent", "archive_recheck", "final_environment"])
def test_parser_drift_during_scoring_removes_verified_candidate(rig, monkeypatch, phase):
    import fund_research.sentiment_timing_score as scoring

    _prepared(rig)
    if phase == "intent":
        original = intents.verify_forecast_prediction

        def drift(*args, **kwargs):
            result = original(*args, **kwargs)
            monkeypatch.setattr(nav_snapshot_csv, "PARSER_ID", "changed-after-parse")
            return result

        monkeypatch.setattr(intents, "verify_forecast_prediction", drift)
    elif phase == "archive_recheck":
        original = scoring._forecast_snapshot_history
        calls = []

        def drift(*args, **kwargs):
            result = original(*args, **kwargs)
            calls.append(True)
            if len(calls) == 2:
                monkeypatch.setattr(nav_snapshot_csv, "PARSER_ID", "changed-during-recheck")
            return result

        monkeypatch.setattr(scoring, "_forecast_snapshot_history", drift)
    else:
        original = scoring._source_material
        calls = []

        def drift():
            sources, environment = original()
            calls.append(True)
            if len(calls) >= 3:
                environment = {**environment, "parser_id": "changed-after-recheck"}
            return sources, environment

        monkeypatch.setattr(scoring, "_source_material", drift)
    report = score_sentiment_timing(rig[1])
    assert report["prediction_timing"][0]["status"] == "unknown"
    assert report["timing_verified"]["groups"] == {}
