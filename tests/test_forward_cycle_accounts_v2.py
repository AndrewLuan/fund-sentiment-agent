"""离线验证周期 v2 的账户快照、登记恢复和 v1 兼容。"""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pytest
import test_forward_cycle_registry as fixtures

from fund_research import forward_cycle_registry as registry
from fund_research.ledger import Ledger
from fund_research.paper import PaperStore, policy_sha256


@pytest.fixture
def rig(tmp_path):
    ledger, paper, context, now = fixtures.rig.__wrapped__(tmp_path.resolve())
    canonical = registry.CycleContext.model_validate(context).model_dump(mode="json")
    policy = dict(
        funds=sorted(canonical["funds"]),
        rules=canonical["funds"],
        allocation="initial_cash_equal_sleeves",
        **canonical["thresholds"],
    )
    with sqlite3.connect(paper.path) as db:
        raw = db.execute("SELECT state FROM accounts WHERE id='frequency'").fetchone()[0]
        state = json.loads(raw)
        state["policy"] = policy
        db.execute("UPDATE accounts SET state=? WHERE id='frequency'", (json.dumps(state),))
        db.commit()
    paper.create_account("sentiment", "sentiment", "123.4500", policy)
    return ledger, paper, context, now


def _edit(paper, account, field, value):
    with sqlite3.connect(paper.path) as db:
        raw = db.execute("SELECT state FROM accounts WHERE id=?", (account,)).fetchone()[0]
        state = json.loads(raw)
        state[field] = value
        db.execute("UPDATE accounts SET state=? WHERE id=?", (json.dumps(state), account))
        db.commit()


def test_v2_preparation_freeze_and_read_are_bound_to_actual_accounts(rig):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)
    assert prepared["account_snapshot_status"] == "prepared_not_registered"
    assert prepared["context"]["schema_version"] == 2
    assert not ledger._read(registry._EVENTS)
    result = registry.freeze_cycle(ledger, paper, prepared["context"])
    assert result["created"] and result["initial_account_creation_authentication"] == "unknown"
    assert result["proof_observation_order"] == "unknown"
    assert result["clock_assumption"] == "controlled_local_clock"
    assert result["independent_time_authentication"] == "unknown"
    assert result["final_observation_persistence_time_authentication"] == "unknown"
    saved = result["account_snapshot"]
    assert [x["account_id"] for x in saved["accounts"]] == ["frequency", "sentiment"]
    sentiment = saved["accounts"][1]
    assert sentiment["initial_cash_exact"] == "123.4500"
    assert sentiment["policy_sha256"] == policy_sha256(sentiment["policy"])
    assert sentiment["policy"]["rules"] == result["context"]["funds"]
    assert saved["guard"] == result["event"]["guard"]
    artifact = ledger.root / registry._ARTIFACTS / f"{prepared['account_snapshot_sha256']}.bin"
    assert sha256(artifact.read_bytes()).hexdigest() == prepared["account_snapshot_sha256"]
    assert registry.read_cycle(ledger, result["cycle_id"])["account_snapshot"] == saved
    assert not registry.freeze_cycle(ledger, paper, prepared["context"])["created"]
    assert not ledger.records("predictions")


def test_old_v1_context_bytes_and_guard_behavior_remain_unchanged(rig):
    ledger, paper, context, _ = rig
    result = registry.freeze_cycle(ledger, paper, context)
    canonical = registry.CycleContext.model_validate(context).model_dump(mode="json")
    raw = json.dumps(
        canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    assert result["cycle_id"] == sha256(raw).hexdigest()
    assert (ledger.root / registry._ARTIFACTS / f"{result['cycle_id']}.bin").read_bytes() == raw
    _edit(paper, "sentiment", "initial_cash", "999")
    reread = registry.read_cycle(ledger, result["cycle_id"])
    assert reread == {k: result[k] for k in ("cycle_id", "context", "event", "receipt", "proof")}
    with pytest.raises(ValueError, match="already registered"):
        registry.prepare_cycle_v2(ledger, paper, context)
    assert len(ledger._read(registry._EVENTS)) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("account_id", "other"),
        ("name", "changed"),
        ("initial_cash", "999"),
        ("initial_cash", "NaN"),
        ("policy", {}),
    ],
)
def test_saved_preparing_context_fails_closed_on_account_change(rig, field, value):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    _edit(paper, "sentiment", field, value)
    with pytest.raises(ValueError):
        registry.freeze_cycle(ledger, paper, prepared)
    assert ledger._read(registry._EVENTS) == []


@pytest.mark.parametrize(
    "field,value", [("name", "different"), ("initial_cash", "50"), ("policy", {})]
)
def test_v2_read_and_completed_retry_reject_account_identity_drift(rig, field, value):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    result = registry.freeze_cycle(ledger, paper, prepared)
    _edit(paper, "sentiment", field, value)
    with pytest.raises(ValueError):
        registry.read_cycle(ledger, result["cycle_id"])
    with pytest.raises(ValueError):
        registry.freeze_cycle(ledger, paper, prepared)


@pytest.mark.parametrize("stage", [registry._EVENTS, registry._RECEIPTS, registry._PROOFS])
def test_v2_interruption_reuses_saved_context(rig, monkeypatch, stage):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    append = ledger._append

    def interrupt(name, row):
        if name == stage:
            raise OSError("synthetic interruption")
        return append(name, row)

    monkeypatch.setattr(ledger, "_append", interrupt)
    with pytest.raises(OSError, match="interruption"):
        registry.freeze_cycle(ledger, paper, prepared)
    monkeypatch.setattr(ledger, "_append", append)
    done = registry.freeze_cycle(ledger, paper, prepared)
    assert done["context"] == prepared
    assert len(ledger._read(registry._EVENTS)) == 1
    assert len(ledger._read(registry._RECEIPTS)) == 1
    assert len(ledger._read(registry._PROOFS)) == 1


def test_incomplete_v2_cannot_recover_after_deadline(rig, monkeypatch):
    ledger, paper, context, now = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    append = ledger._append

    def interrupt(name, row):
        if name == registry._RECEIPTS:
            raise OSError("interruption")
        return append(name, row)

    monkeypatch.setattr(ledger, "_append", interrupt)
    with pytest.raises(OSError):
        registry.freeze_cycle(ledger, paper, prepared)
    monkeypatch.setattr(ledger, "_append", append)
    now[0] = datetime.fromisoformat(prepared["deadline"]) + timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._PROOFS)


def test_incomplete_v2_cannot_recover_after_account_change(rig, monkeypatch):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    append = ledger._append

    def interrupt(name, row):
        if name == registry._RECEIPTS:
            raise OSError("interruption")
        return append(name, row)

    monkeypatch.setattr(ledger, "_append", interrupt)
    with pytest.raises(OSError):
        registry.freeze_cycle(ledger, paper, prepared)
    monkeypatch.setattr(ledger, "_append", append)
    _edit(paper, "sentiment", "initial_cash", "5")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._PROOFS)


@pytest.mark.parametrize("existing", ["prediction", "advice", "order"])
def test_prepare_never_retroactively_attaches_account_snapshot(rig, existing):
    ledger, paper, context, _ = rig
    if existing == "prediction":
        fixtures.record_forecast(ledger, context)
    elif existing == "advice":
        paper.record_advice_batch(
            "sentiment",
            [
                dict(
                    request_id="fixture",
                    fund_code="000001",
                    prediction_id="p",
                    execution_date=context["target_nav_date"],
                    deadline=context["deadline"],
                    probability=0.8,
                    action="buy",
                )
            ],
        )
    else:
        paper.submit_order(
            "sentiment",
            "fixture",
            "000001",
            "buy",
            context["target_nav_date"],
            context["funds"]["000001"],
            amount="1",
        )
    with pytest.raises(ValueError, match="already exists"):
        registry.prepare_cycle_v2(ledger, paper, context)
    assert not ledger._read(registry._EVENTS)


def test_policy_fields_must_agree_with_cycle_before_preparing(rig):
    ledger, paper, context, _ = rig
    with sqlite3.connect(paper.path) as db:
        raw = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
        state = json.loads(raw)
    state["policy"]["buy_threshold"] = 0.9
    _edit(paper, "sentiment", "policy", state["policy"])
    with pytest.raises(ValueError, match="policy and cycle context mismatch"):
        registry.prepare_cycle_v2(ledger, paper, context)
    assert not ledger._read(registry._EVENTS)


def test_write_transaction_protects_prepare_and_freeze(rig, monkeypatch):
    ledger, paper, context, _ = rig
    original = registry._account_snapshot
    checked = []

    def probe(*args):
        with sqlite3.connect(paper.path, timeout=0, isolation_level=None) as other:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
        checked.append(True)
        return original(*args)

    monkeypatch.setattr(registry, "_account_snapshot", probe)
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    assert len(checked) >= 2
    assert registry.freeze_cycle(ledger, paper, prepared)["created"]
    assert len(checked) >= 4


def test_concurrent_v2_freeze_reuses_one_proof(rig):
    ledger, paper, context, now = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    barrier = Barrier(2)

    def worker(_):
        other_ledger = Ledger(ledger.root, clock=lambda: now[0])
        other_paper = PaperStore(paper.path, clock=lambda: now[0])
        barrier.wait(timeout=10)
        return registry.freeze_cycle(other_ledger, other_paper, prepared)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, range(2)))
    assert sorted(x["created"] for x in results) == [False, True]
    assert len(ledger._read(registry._EVENTS)) == len(ledger._read(registry._PROOFS)) == 1


@pytest.mark.parametrize("stage", ["prepare", "freeze"])
@pytest.mark.parametrize(
    "damage", ["orphan_request", "orphan_order", "duplicate", "payload", "account"]
)
def test_v2_preflight_rejects_request_order_inconsistency(rig, stage, damage):
    ledger, paper, context, _ = rig
    prepared = (
        registry.prepare_cycle_v2(ledger, paper, context)["context"] if stage == "freeze" else None
    )
    # 非本轮基金的合法历史订单允许存在；损坏任何关联均不可推断目标日无动作。
    paper.submit_order(
        "sentiment",
        "fixture",
        "000003",
        "buy",
        context["target_nav_date"],
        context["funds"]["000001"],
        amount="1",
    )
    with sqlite3.connect(paper.path) as db:
        if damage == "orphan_request":
            raw = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
            state = json.loads(raw)
            state["orders"] = []
            db.execute("UPDATE accounts SET state=? WHERE id='sentiment'", (json.dumps(state),))
        elif damage == "orphan_order":
            db.execute("DELETE FROM requests WHERE account='sentiment'")
        elif damage == "duplicate":
            payload, order_id = db.execute(
                "SELECT payload,order_id FROM requests WHERE account='sentiment'"
            ).fetchone()
            db.execute(
                "INSERT INTO requests VALUES (?,?,?,?)",
                ("sentiment", "duplicate", payload, order_id),
            )
        elif damage == "payload":
            raw = db.execute("SELECT payload FROM requests WHERE account='sentiment'").fetchone()[0]
            payload = json.loads(raw)
            payload["fund_code"] = "000001"
            db.execute(
                "UPDATE requests SET payload=? WHERE account='sentiment'",
                (json.dumps(payload, sort_keys=True),),
            )
        else:
            db.execute("UPDATE requests SET account='missing'")
        db.commit()
    with pytest.raises(ValueError, match="paper request and order"):
        if stage == "prepare":
            registry.prepare_cycle_v2(ledger, paper, context)
        else:
            registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._EVENTS)


def test_target_fund_orphan_request_is_rejected(rig):
    ledger, paper, context, _ = rig
    paper.submit_order(
        "sentiment",
        "fixture",
        "000001",
        "buy",
        context["target_nav_date"],
        context["funds"]["000001"],
        amount="1",
    )
    _edit(paper, "sentiment", "orders", [])
    with pytest.raises(ValueError, match="paper request and order"):
        registry.prepare_cycle_v2(ledger, paper, context)
    assert not ledger._read(registry._EVENTS)


def test_other_fund_order_is_allowed_when_request_matches(rig):
    ledger, paper, context, _ = rig
    paper.submit_order(
        "sentiment",
        "fixture",
        "000003",
        "buy",
        context["target_nav_date"],
        context["funds"]["000001"],
        amount="1",
    )
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    assert registry.freeze_cycle(ledger, paper, prepared)["created"]


def test_executed_buy_units_do_not_change_request_identity(rig):
    ledger, paper, context, _ = rig
    paper.submit_order(
        "sentiment",
        "fixture",
        "000003",
        "buy",
        context["target_nav_date"],
        context["funds"]["000001"],
        amount="1",
    )
    with sqlite3.connect(paper.path) as db:
        raw = db.execute("SELECT state FROM accounts WHERE id='sentiment'").fetchone()[0]
    state = json.loads(raw)
    state["orders"][0].update(status="confirmed", units="1.2", nav="0.83")
    _edit(paper, "sentiment", "orders", state["orders"])
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    assert registry.freeze_cycle(ledger, paper, prepared)["created"]


def test_ambiguous_duplicate_json_keys_are_rejected(rig):
    ledger, paper, context, _ = rig
    paper.submit_order(
        "sentiment",
        "fixture",
        "000003",
        "buy",
        context["target_nav_date"],
        context["funds"]["000001"],
        amount="1",
    )
    with sqlite3.connect(paper.path) as db:
        raw = db.execute("SELECT payload FROM requests WHERE account='sentiment'").fetchone()[0]
        db.execute(
            "UPDATE requests SET payload=? WHERE account='sentiment'",
            ('{"fund_code": "000001", ' + raw[1:],),
        )
        db.commit()
    with pytest.raises(ValueError, match="paper request and order payload mismatch"):
        registry.prepare_cycle_v2(ledger, paper, context)


def test_incomplete_v2_recovery_rechecks_orphan_request(rig, monkeypatch):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    append = ledger._append

    def interrupt(name, row):
        if name == registry._RECEIPTS:
            raise OSError("interruption")
        return append(name, row)

    monkeypatch.setattr(ledger, "_append", interrupt)
    with pytest.raises(OSError):
        registry.freeze_cycle(ledger, paper, prepared)
    monkeypatch.setattr(ledger, "_append", append)
    paper.submit_order(
        "sentiment",
        "fixture",
        "000001",
        "buy",
        context["target_nav_date"],
        context["funds"]["000001"],
        amount="1",
    )
    _edit(paper, "sentiment", "orders", [])
    with pytest.raises(ValueError, match="paper request and order"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._RECEIPTS)
    assert not ledger._read(registry._PROOFS)


@pytest.mark.parametrize("stage", ["prepare", "freeze"])
def test_duplicate_request_identity_is_rejected_even_when_orders_match(rig, stage):
    ledger, paper, context, _ = rig
    prepared = (
        registry.prepare_cycle_v2(ledger, paper, context)["context"] if stage == "freeze" else None
    )
    for fund, request_id in (("000003", "first"), ("000004", "second")):
        paper.submit_order(
            "sentiment",
            request_id,
            fund,
            "buy",
            context["target_nav_date"],
            context["funds"]["000001"],
            amount="1",
        )
    with sqlite3.connect(paper.path) as db:
        db.execute("ALTER TABLE requests RENAME TO requests_original")
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT)"
        )
        db.execute("INSERT INTO requests SELECT * FROM requests_original")
        db.execute("UPDATE requests SET request='first' WHERE request='second'")
        db.execute("DROP TABLE requests_original")
        db.commit()
        # 单独验证逐账户唯一性，不依赖前置主键结构核验。
        with pytest.raises(ValueError, match="request and order identity"):
            registry._validate_request_rows(db, paper, ["frequency", "sentiment"])
    with pytest.raises(ValueError, match="requests schema or primary key"):
        if stage == "prepare":
            registry.prepare_cycle_v2(ledger, paper, context)
        else:
            registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._EVENTS)


@pytest.mark.parametrize(
    "schema",
    [
        "account TEXT, request TEXT, payload TEXT, order_id TEXT",
        "account TEXT, request TEXT, payload TEXT, order_id TEXT, PRIMARY KEY(request, account)",
        "account TEXT, request TEXT, payload TEXT, order_id TEXT, PRIMARY KEY(account COLLATE NOCASE, request)",
        "account TEXT, request TEXT, payload TEXT, order_id TEXT, extra TEXT, PRIMARY KEY(account, request)",
        "account TEXT, request TEXT, payload TEXT, order_id TEXT, PRIMARY KEY(account, request) ON CONFLICT REPLACE",
    ],
)
def test_nonstandard_requests_schema_rejected(rig, schema):
    ledger, paper, context, _ = rig
    with sqlite3.connect(paper.path) as db:
        db.execute("DROP TABLE requests")
        db.execute(f"CREATE TABLE requests ({schema})")
        db.commit()
    with pytest.raises(ValueError, match="requests schema or primary key"):
        registry.prepare_cycle_v2(ledger, paper, context)
    assert not ledger._read(registry._EVENTS)


@pytest.mark.parametrize("stage", ["prepare", "freeze"])
@pytest.mark.parametrize(
    "index_sql",
    [
        "CREATE UNIQUE INDEX extra_global ON requests(request)",
        "CREATE UNIQUE INDEX extra_partial ON requests(request) WHERE account='sentiment'",
        "CREATE UNIQUE INDEX extra_expression ON requests(lower(request))",
        "CREATE UNIQUE INDEX extra_case ON requests(account,request COLLATE NOCASE)",
        "CREATE UNIQUE INDEX extra_partial_pair ON requests(account,request) WHERE payload IS NOT NULL",
        "CREATE UNIQUE INDEX extra_expression_pair ON requests(account,request,lower(payload))",
    ],
)
def test_additional_unique_index_constraints_fail_closed(rig, stage, index_sql):
    ledger, paper, context, _ = rig
    prepared = (
        registry.prepare_cycle_v2(ledger, paper, context)["context"] if stage == "freeze" else None
    )
    with sqlite3.connect(paper.path) as db:
        db.execute(index_sql)
        db.commit()
    with pytest.raises(ValueError, match="requests schema or primary key"):
        if stage == "prepare":
            registry.prepare_cycle_v2(ledger, paper, context)
        else:
            registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._EVENTS)


def test_nonunique_and_redundant_unique_indexes_preserve_account_scope(rig):
    ledger, paper, context, _ = rig
    with sqlite3.connect(paper.path) as db:
        db.execute("CREATE INDEX normal_lookup ON requests(request)")
        db.execute("CREATE UNIQUE INDEX redundant_pair ON requests(request,account)")
        db.execute("CREATE UNIQUE INDEX redundant_superset ON requests(account,request,order_id)")
        db.commit()
    for account in ("sentiment", "frequency"):
        paper.submit_order(
            account,
            "same",
            "000003",
            "buy",
            context["target_nav_date"],
            context["funds"]["000001"],
            amount="1",
        )
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    assert registry.freeze_cycle(ledger, paper, prepared)["created"]


@pytest.mark.parametrize("damage", ["check", "foreign_key", "trigger", "trigger_mixed_case"])
def test_additional_table_constraints_and_triggers_fail_closed(rig, damage):
    ledger, paper, context, _ = rig
    with sqlite3.connect(paper.path) as db:
        if damage in {"trigger", "trigger_mixed_case"}:
            table = "ReQuEsTs" if damage == "trigger_mixed_case" else "requests"
            db.execute(
                f"CREATE TRIGGER deny_request BEFORE INSERT ON {table} "
                "BEGIN SELECT RAISE(ABORT, 'blocked'); END"
            )
        else:
            db.execute("DROP TABLE requests")
            if damage == "check":
                db.execute(
                    "CREATE TABLE requests (account TEXT, request TEXT CHECK(request <> 'same'), "
                    "payload TEXT, order_id TEXT, PRIMARY KEY(account, request))"
                )
            else:
                db.execute(
                    "CREATE TABLE requests (account TEXT REFERENCES accounts(id), request TEXT, "
                    "payload TEXT, order_id TEXT, PRIMARY KEY(account, request))"
                )
        db.commit()
    with pytest.raises(ValueError, match="requests schema or primary key"):
        registry.prepare_cycle_v2(ledger, paper, context)
    assert not ledger._read(registry._EVENTS)


def test_unique_index_damage_is_rechecked_after_cycle_completion(rig):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    result = registry.freeze_cycle(ledger, paper, prepared)
    with sqlite3.connect(paper.path) as db:
        db.execute("CREATE UNIQUE INDEX extra_global ON requests(request)")
        db.commit()
    with pytest.raises(ValueError, match="requests schema or primary key"):
        registry.read_cycle(ledger, result["cycle_id"])
    with pytest.raises(ValueError, match="requests schema or primary key"):
        registry.freeze_cycle(ledger, paper, prepared)


def test_legacy_v1_keeps_existing_index_behavior(rig):
    ledger, paper, context, _ = rig
    with sqlite3.connect(paper.path) as db:
        db.execute("CREATE UNIQUE INDEX extra_global ON requests(request)")
        db.commit()
    result = registry.freeze_cycle(ledger, paper, context)
    assert result["context"]["schema_version"] == 1
    assert registry.read_cycle(ledger, result["cycle_id"])["event"] == result["event"]


def test_completed_v2_retry_rechecks_requests_schema(rig):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    result = registry.freeze_cycle(ledger, paper, prepared)
    with sqlite3.connect(paper.path) as db:
        db.execute("DROP TABLE requests")
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT)"
        )
        db.commit()
    with pytest.raises(ValueError, match="requests schema or primary key"):
        registry.read_cycle(ledger, result["cycle_id"])
    with pytest.raises(ValueError, match="requests schema or primary key"):
        registry.freeze_cycle(ledger, paper, prepared)


def test_incomplete_v2_recovery_rechecks_requests_primary_key(rig, monkeypatch):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    original = ledger._append

    def interrupt(name, row):
        if name == registry._RECEIPTS:
            raise OSError("interruption")
        return original(name, row)

    monkeypatch.setattr(ledger, "_append", interrupt)
    with pytest.raises(OSError):
        registry.freeze_cycle(ledger, paper, prepared)
    monkeypatch.setattr(ledger, "_append", original)
    with sqlite3.connect(paper.path) as db:
        db.execute("DROP TABLE requests")
        db.execute(
            "CREATE TABLE requests (account TEXT, request TEXT, payload TEXT, order_id TEXT)"
        )
        db.commit()
    with pytest.raises(ValueError, match="requests schema or primary key"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._PROOFS)


def test_request_identity_is_scoped_to_each_account(rig):
    ledger, paper, context, _ = rig
    for account in ("sentiment", "frequency"):
        paper.submit_order(
            account,
            "shared",
            "000003",
            "buy",
            context["target_nav_date"],
            context["funds"]["000001"],
            amount="1",
        )
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    assert registry.freeze_cycle(ledger, paper, prepared)["created"]


def test_legacy_v1_preflight_remains_compatible(rig):
    ledger, paper, context, _ = rig
    paper.submit_order(
        "sentiment",
        "fixture",
        "000001",
        "buy",
        context["target_nav_date"],
        context["funds"]["000001"],
        amount="1",
    )
    _edit(paper, "sentiment", "orders", [])
    result = registry.freeze_cycle(ledger, paper, context)
    assert result["context"]["schema_version"] == 1
    assert registry.read_cycle(ledger, result["cycle_id"])["event"] == result["event"]


@pytest.mark.parametrize("stage", ["prepare", "freeze", "read"])
def test_v2_rejects_duplicate_or_corrupt_accounts_before_proof(rig, stage):
    ledger, paper, context, _ = rig
    prepared = (
        registry.prepare_cycle_v2(ledger, paper, context)["context"] if stage != "prepare" else None
    )
    result = registry.freeze_cycle(ledger, paper, prepared) if stage == "read" else None
    with sqlite3.connect(paper.path) as db:
        db.execute("ALTER TABLE accounts RENAME TO accounts_original")
        db.execute("CREATE TABLE accounts (id TEXT, state TEXT NOT NULL)")
        db.execute("INSERT INTO accounts SELECT * FROM accounts_original")
        db.execute("INSERT INTO accounts SELECT * FROM accounts_original WHERE id='frequency'")
        db.execute("DROP TABLE accounts_original")
        db.commit()
    with pytest.raises(ValueError, match="accounts schema or primary key"):
        if stage == "prepare":
            registry.prepare_cycle_v2(ledger, paper, context)
        elif stage == "freeze":
            registry.freeze_cycle(ledger, paper, prepared)
        else:
            registry.read_cycle(ledger, result["cycle_id"])
    if stage != "read":
        assert not ledger._read(registry._EVENTS)
        assert not ledger._read(registry._PROOFS)


def test_v2_proof_crossing_deadline_cannot_be_upgraded_after_clock_rollback(rig, monkeypatch):
    ledger, paper, context, now = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    append = ledger._append

    def crosses(name, row):
        result = append(name, row)
        if name == registry._PROOFS:
            now[0] = datetime.fromisoformat(prepared["deadline"]) + timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", crosses)
    with pytest.raises(ValueError, match="deadline"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert len(ledger._read(registry._PROOFS)) == 1
    assert not ledger._read(registry._V2_OBSERVATIONS)
    assert (
        len(ledger._read(registry._V2_EXPIRIES))
        == len(ledger._read(registry._V2_EXPIRY_ANCHORS))
        == 1
    )
    monkeypatch.setattr(ledger, "_append", append)
    now[0] = datetime.fromisoformat(prepared["deadline"]) - timedelta(seconds=1)
    assert (
        registry.cycle_registration_status(ledger, prepared["target_nav_date"])["status"]
        == "expired"
    )
    with pytest.raises(ValueError, match="deadline expired"):
        registry.freeze_cycle(ledger, paper, prepared)
    cycle_id = ledger._read(registry._EVENTS)[0]["cycle_id"]
    with pytest.raises(ValueError, match="deadline expired"):
        registry.read_cycle(ledger, cycle_id)
    assert not ledger._read(registry._V2_OBSERVATIONS)


def test_v2_observation_append_crossing_deadline_remains_expired(rig, monkeypatch):
    ledger, paper, context, now = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    append = ledger._append

    def crosses(name, row):
        result = append(name, row)
        if name == registry._V2_OBSERVATIONS:
            now[0] = datetime.fromisoformat(prepared["deadline"]) + timedelta(seconds=1)
        return result

    monkeypatch.setattr(ledger, "_append", crosses)
    with pytest.raises(ValueError, match="deadline"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert len(ledger._read(registry._V2_OBSERVATIONS)) == 1
    assert len(ledger._read(registry._V2_EXPIRIES)) == 1
    monkeypatch.setattr(ledger, "_append", append)
    now[0] = datetime.fromisoformat(prepared["deadline"]) - timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline expired"):
        registry.freeze_cycle(ledger, paper, prepared)
    cycle_id = ledger._read(registry._EVENTS)[0]["cycle_id"]
    with pytest.raises(ValueError, match="deadline expired"):
        registry.read_cycle(ledger, cycle_id)


def test_v2_expiry_single_copy_loss_fails_closed(rig):
    ledger, paper, context, now = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    now[0] = datetime.fromisoformat(prepared["deadline"]) + timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline"):
        registry.freeze_cycle(ledger, paper, prepared)
    (ledger.root / f"{registry._V2_EXPIRY_ANCHORS}.jsonl").unlink()
    now[0] = datetime.fromisoformat(prepared["deadline"]) - timedelta(seconds=1)
    with pytest.raises(ValueError, match="expiry observation and anchor mismatch"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._EVENTS)


@pytest.mark.parametrize("damage", ["missing", "tampered"])
def test_completed_v2_observation_loss_or_tamper_fails_closed(rig, damage):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    result = registry.freeze_cycle(ledger, paper, prepared)
    path = ledger.root / f"{registry._V2_OBSERVATIONS}.jsonl"
    if damage == "missing":
        path.unlink()
        assert (
            registry.cycle_registration_status(ledger, prepared["target_nav_date"])["status"]
            == "unknown"
        )
    else:
        row = json.loads(path.read_bytes())
        row["proof_sha256"] = "0" * 64
        path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="observation"):
        registry.read_cycle(ledger, result["cycle_id"])
    with pytest.raises(ValueError, match="observation"):
        registry.freeze_cycle(ledger, paper, prepared)


def test_v2_proof_append_interruption_cannot_recreate_observation(rig, monkeypatch):
    ledger, paper, context, now = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    original = ledger._append

    def interrupted(name, row):
        result = original(name, row)
        if name == registry._PROOFS:
            raise OSError("after proof write")
        return result

    monkeypatch.setattr(ledger, "_append", interrupted)
    with pytest.raises(OSError, match="after proof write"):
        registry.freeze_cycle(ledger, paper, prepared)
    monkeypatch.setattr(ledger, "_append", original)
    now[0] += timedelta(seconds=1)
    assert len(ledger._read(registry._PROOFS)) == 1
    assert (
        registry.cycle_registration_status(ledger, prepared["target_nav_date"])["status"]
        == "unknown"
    )
    with pytest.raises(ValueError, match="observation unavailable"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._V2_OBSERVATIONS)


@pytest.mark.parametrize("failure", ["observation_append", "unreadable_clock"])
def test_missing_v2_proof_observation_cannot_be_backfilled(rig, monkeypatch, failure):
    ledger, paper, context, now = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    original_now, append = now[0], ledger._append

    def interrupt(name, row):
        if failure == "observation_append" and name == registry._V2_OBSERVATIONS:
            raise OSError("interruption")
        result = append(name, row)
        if failure == "unreadable_clock" and name == registry._PROOFS:
            now[0] = None
        return result

    monkeypatch.setattr(ledger, "_append", interrupt)
    with pytest.raises((OSError, AttributeError, ValueError, TypeError)):
        registry.freeze_cycle(ledger, paper, prepared)
    monkeypatch.setattr(ledger, "_append", append)
    now[0] = original_now + timedelta(seconds=1)
    assert not ledger._read(registry._V2_OBSERVATIONS)
    assert (
        registry.cycle_registration_status(ledger, prepared["target_nav_date"])["status"]
        == "unknown"
    )
    with pytest.raises(ValueError, match="observation unavailable"):
        registry.freeze_cycle(ledger, paper, prepared)
    cycle_id = ledger._read(registry._EVENTS)[0]["cycle_id"]
    with pytest.raises(ValueError, match="observation unavailable"):
        registry.read_cycle(ledger, cycle_id)
    assert not ledger._read(registry._V2_OBSERVATIONS)


def test_v2_expired_before_event_survives_clock_rollback(rig):
    ledger, paper, context, now = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    now[0] = datetime.fromisoformat(prepared["deadline"]) + timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline"):
        registry.freeze_cycle(ledger, paper, prepared)
    assert not ledger._read(registry._EVENTS)
    now[0] = datetime.fromisoformat(prepared["deadline"]) - timedelta(seconds=1)
    assert (
        registry.cycle_registration_status(ledger, prepared["target_nav_date"])["status"]
        == "expired"
    )
    with pytest.raises(ValueError, match="deadline expired"):
        registry.freeze_cycle(ledger, paper, prepared)


@pytest.mark.parametrize("version", [1, 2])
def test_expiry_deadline_conflicting_with_existing_event_fails_globally(rig, version):
    ledger, paper, context, now = rig
    if version == 2:
        saved = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    else:
        saved = context
    cycle = registry.freeze_cycle(ledger, paper, saved)
    wrong_deadline = datetime.fromisoformat(saved["deadline"]) - timedelta(seconds=1)
    basis = {"target_nav_date": saved["target_nav_date"], "deadline": wrong_deadline.isoformat()}
    row = {
        "expiry_id": registry.directories._digest(basis),
        **basis,
        "observed_at": (wrong_deadline + timedelta(seconds=1)).isoformat(),
    }
    row["event_sha256"] = registry.directories._digest(row)
    ledger._append(registry._V2_EXPIRIES, row)
    ledger._append(registry._V2_EXPIRY_ANCHORS, row)
    before = {path: path.read_bytes() for path in ledger.root.glob("*.jsonl")}
    for check in (
        lambda: registry.validate_v2_registry(ledger),
        lambda: registry.cycle_registration_status(ledger, saved["target_nav_date"]),
        lambda: registry.cycle_registration_status(ledger, "2030-01-01"),
        lambda: registry.read_cycle(ledger, cycle["cycle_id"]),
        lambda: registry.freeze_cycle(ledger, paper, saved),
        lambda: registry.prepare_cycle_v2(ledger, paper, context),
    ):
        with pytest.raises(ValueError, match="cycle expiry deadline mismatch"):
            check()
    assert {path: path.read_bytes() for path in ledger.root.glob("*.jsonl")} == before


def test_pre_event_expiry_remains_valid_and_prevents_v1_registration(rig):
    ledger, paper, context, now = rig
    saved = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    now[0] = datetime.fromisoformat(saved["deadline"]) + timedelta(seconds=1)
    with pytest.raises(ValueError, match="deadline"):
        registry.freeze_cycle(ledger, paper, saved)
    assert not ledger._read(registry._EVENTS)
    registry.validate_v2_registry(ledger)
    now[0] = datetime.fromisoformat(saved["deadline"]) - timedelta(seconds=1)
    with pytest.raises(ValueError, match="existing expiry observation"):
        registry.freeze_cycle(ledger, paper, context)
    assert not ledger._read(registry._EVENTS)


def test_v2_snapshot_corruption_and_database_replacement_fail(rig):
    ledger, paper, context, _ = rig
    prepared = registry.prepare_cycle_v2(ledger, paper, context)["context"]
    result = registry.freeze_cycle(ledger, paper, prepared)
    artifact = ledger.root / registry._ARTIFACTS / f"{prepared['account_snapshot_sha256']}.bin"
    original = artifact.read_bytes()
    artifact.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="sha256"):
        registry.read_cycle(ledger, result["cycle_id"])
    artifact.write_bytes(original)
    path = Path(paper.path)
    moved = path.with_name("moved.sqlite3")
    path.rename(moved)
    path.write_bytes(moved.read_bytes())
    with pytest.raises(ValueError, match="guard"):
        registry.read_cycle(ledger, result["cycle_id"])
