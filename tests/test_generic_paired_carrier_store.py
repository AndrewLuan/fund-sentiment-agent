"""离线验证通用载体双账户与旧版身份的兼容边界。"""

import sqlite3
from datetime import datetime

import pytest
from test_provisional_comparison_policy import policy as legacy_policy

from fund_research import paired_store
from fund_research import provisional_paired_store as store
from fund_research.generic_paired_carrier_policy import GenericPairedCarrierPolicy


def generic_policy():
    old = legacy_policy()
    return {
        "schema_version": "generic_paired_carrier_v2",
        "fixed_template_sha256": "b" * 64,
        **{
            key: old[key]
            for key in (
                "nav_method_id",
                "frozen_at",
                "start_at",
                "end_date",
                "funds",
                "buy_threshold",
                "sell_threshold",
                "evaluation",
            )
        },
    }


def initialize(path, policy):
    def clock():
        return datetime.fromisoformat("2026-01-01T12:00:00+08:00")

    return store.initialize(
        path,
        protocol=policy,
        protocol_event_id="protocol-event",
        protocol_event_sha256="a" * 64,
        clock=clock,
    )


def test_legacy_identity_and_account_ids_remain_golden(tmp_path):
    identity = store._identity(legacy_policy(), "protocol-event", "a" * 64)
    expected = "57afb496202fa105870af749166d40c91c831ba21bf12d43dd64c92f1a52a3f5"
    assert store._digest(identity) == expected
    assert {state["account_id"] for state in paired_store._states(identity)} == {
        f"paired-{expected}-baseline",
        f"paired-{expected}-candidate",
    }
    path = tmp_path / "v1.sqlite3"
    initialized = initialize(path, legacy_policy())
    assert initialized["identity"] == identity
    with sqlite3.connect(path) as db:
        assert (
            db.execute("SELECT value FROM paired_meta WHERE key='kind'").fetchone()[0]
            == store._KIND
        )


def test_generic_v2_uses_distinct_marker_and_no_legacy_model(tmp_path):
    path = tmp_path / "v2.sqlite3"
    policy = GenericPairedCarrierPolicy.model_validate(generic_policy())
    first = initialize(path, policy)
    second = initialize(path, policy.model_dump(mode="json"))
    assert first["created"] and not second["created"]
    assert first["identity"] == second["identity"]
    assert first["identity"]["protocol"]["schema_version"] == "generic_paired_carrier_v2"
    assert "candidate_model_id" not in first["identity"]["protocol"]
    assert {item["policy"]["arm"] for item in first["accounts"].values()} == {
        "baseline",
        "candidate",
    }
    assert all(item["initial_cash"] == "1000" for item in first["accounts"].values())
    with sqlite3.connect(path) as db:
        assert (
            db.execute("SELECT value FROM paired_meta WHERE key='kind'").fetchone()[0]
            == store._KIND_V2
        )
        db.execute("UPDATE paired_meta SET value=? WHERE key='kind'", (store._KIND,))
    with pytest.raises(ValueError, match="identity invalid"):
        store.inspect(path, clock=lambda: datetime.fromisoformat("2026-01-01T12:00:00+08:00"))


def test_cross_version_reuse_cannot_replace_existing_account(tmp_path):
    path = tmp_path / "paired.sqlite3"
    original = initialize(path, legacy_policy())
    with pytest.raises(ValueError, match="identity conflict"):
        initialize(path, generic_policy())
    assert (
        store.inspect(path, clock=lambda: datetime.fromisoformat("2026-01-01T12:00:00+08:00"))[
            "identity"
        ]
        == original["identity"]
    )
