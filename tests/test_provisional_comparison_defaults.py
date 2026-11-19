"""用临时账本和合成模型验证自动协议的预算、时间、选择与重试。

复用 test_provisional_comparison_registry 的已登记模型和基金规则，
验证无模型或方法时等待、自动初始化、相同输入恢复及配置变化避免重叠协议。
测试全部在 pytest 临时目录内进行，不读取真实行情或产生真实订单。
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from decimal import Decimal
from threading import Event
from zoneinfo import ZoneInfo

import pytest
import test_live
from filelock import Timeout
from test_provisional_candidate_selection import POLICY
from test_provisional_candidate_selection import completed_run as completed_run
from test_provisional_comparison_registry import prepared as prepared

from fund_research import provisional_comparison_defaults as automatic


@pytest.fixture
def config(tmp_path):
    (tmp_path / "method.md").write_text("fixture", encoding="utf-8")
    return {
        "window_days": 180,
        "minimum_lead_minutes": 30,
        "nav_method_name": "synthetic-nav",
        "nav_method_files": ["method.md"],
        "min_net_profit_probability": 0.5,
        "min_excess_return": "0",
        "max_drawdown": "0.20",
        "max_unknown_fraction": "0.20",
        "max_single_loss": "0.10",
    }


@pytest.fixture
def ticking(prepared):
    live, clock, synthetic, model, policy = prepared

    def tick():
        clock[0] += timedelta(microseconds=1)
        return clock[0]

    live.clock = live.ledger.clock = live.paper.clock = tick
    return live, clock, synthetic, model, policy


def test_exact_remainder_and_non_cent_rejection():
    assert automatic._budget(100000, ["023520", "003096", "022653"]) == {
        "003096": "33333.34",
        "022653": "33333.33",
        "023520": "33333.33",
    }
    with pytest.raises(ValueError, match="one cent"):
        automatic._budget(Decimal("1.001"), ["003096"])


def test_prepare_and_retry_reuses_frozen_protocol(ticking, config, tmp_path):
    live, clock, _, model, _ = ticking
    first = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    assert first["status"] == "ready"
    assert first["reused"] is False
    data = first["comparison"]
    policy = data["protocol"]["protocol"]
    assert policy["candidate_model_id"] == model["model_id"]
    assert policy["evaluation"]["min_completed"] == POLICY["min_cases"]
    assert policy["evaluation"]["min_dates"] == POLICY["min_dates"]
    assert sum(Decimal(item["initial_budget"]) for item in policy["funds"].values()) == Decimal(
        str(live.settings.initial_cash)
    )
    start = datetime.fromisoformat(policy["start_at"])
    assert datetime.fromisoformat(policy["frozen_at"]) < start
    assert datetime.fromisoformat(data["binding"]["recorded_at"]) < start
    assert datetime.fromisoformat(data["store"]["observation"]["observed_at"]) < start
    clock[0] += timedelta(minutes=1)
    again = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    assert again["reused"] is True
    assert again["comparison"]["protocol"]["protocol_id"] == data["protocol"]["protocol_id"]
    assert again["comparison"]["binding"] == data["binding"]


def test_frozen_protocol_recovers_before_start(ticking, config, tmp_path, monkeypatch):
    live, _, _, _, _ = ticking
    original = automatic.control.initialize_comparison
    calls = []

    def interrupted(session, protocol):
        if not calls:
            calls.append(1)
            automatic.registry.register(session, protocol)
            raise OSError("synthetic interruption")
        return original(session, protocol)

    monkeypatch.setattr(automatic.control, "initialize_comparison", interrupted)
    with pytest.raises(OSError, match="synthetic interruption"):
        automatic.prepare_default_comparison(
            live, project_root=tmp_path, defaults=config, selection_policy=POLICY
        )
    result = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    assert result["status"] == "ready"
    assert result["reused"] is True
    assert len(live.ledger._read(automatic.registry._EVENTS)) == 1


def test_retry_after_start_keeps_original_and_missing_model_waits(ticking, config, tmp_path):
    live, clock, _, model, _ = ticking
    first = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    policy = first["comparison"]["protocol"]["protocol"]
    clock[0] = datetime.fromisoformat(policy["start_at"]) + timedelta(minutes=1)
    retry = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    assert retry["status"] == "ready"
    assert retry["comparison"]["binding"] == first["comparison"]["binding"]
    (live.root / "provisional-trade-models" / f"{model['model_sha256']}.bin").unlink()
    waiting = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    assert waiting["status"] == "waiting"
    assert waiting["reason"] == "current_model_status"
    assert waiting["protocol_id"] == first["comparison"]["protocol"]["protocol_id"]
    assert len(live.ledger._read(automatic.registry._EVENTS)) == 1


def test_active_protocol_is_reused_before_searching_for_newer_model(
    ticking, config, tmp_path, monkeypatch
):
    live, _, _, _, _ = ticking
    first = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )

    def unexpected_search(*_args):
        raise AssertionError("active protocol must keep its original model")

    monkeypatch.setattr(automatic, "_model", unexpected_search)
    retry = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    assert retry["reused"] is True
    assert retry["comparison"]["binding"] == first["comparison"]["binding"]
    assert len(live.ledger._read(automatic.registry._EVENTS)) == 1


def test_competing_preparation_does_not_create_duplicate_account(
    ticking, config, tmp_path, monkeypatch
):
    live, _, _, _, _ = ticking
    entered, release = Event(), Event()
    original = automatic.control.initialize_comparison

    def delayed(session, protocol):
        entered.set()
        assert release.wait(timeout=10)
        return original(session, protocol)

    def prepare():
        return automatic.prepare_default_comparison(
            live, project_root=tmp_path, defaults=config, selection_policy=POLICY
        )

    monkeypatch.setattr(automatic.control, "initialize_comparison", delayed)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(prepare)
        try:
            assert entered.wait(timeout=10)
            with pytest.raises(Timeout):
                prepare()
        finally:
            release.set()
        first = pending.result(timeout=20)
    retry = prepare()
    assert retry["reused"] is True
    assert retry["comparison"]["binding"] == first["comparison"]["binding"]
    assert len(live.ledger._read(automatic.registry._EVENTS)) == 1


def test_model_and_method_unavailable_wait_without_creating_protocol(tmp_path, config):
    live, _, _ = test_live.rig.__wrapped__(tmp_path)
    live.initialize()
    result = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    assert result == {"status": "waiting", "reason": "nav_method_unavailable_or_ambiguous"}
    live.ledger.add_method(
        name="synthetic-nav", hypothesis="fixture", files={"method.md": "fixture"}
    )
    result = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    assert result == {"status": "waiting", "reason": "eligible_provisional_model_unavailable"}
    assert live.ledger._read(automatic.registry._EVENTS) == []


def test_changed_config_waits_for_existing_automatic_window(ticking, config, tmp_path):
    live, clock, _, _, _ = ticking
    first = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults=config, selection_policy=POLICY
    )
    changed = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults={**config, "window_days": 90}, selection_policy=POLICY
    )
    old = first["comparison"]["protocol"]
    assert changed == {
        "status": "waiting",
        "reason": "overlapping_automatic_comparison",
        "protocol_ids": [old["protocol_id"]],
    }
    assert len(live.ledger._read(automatic.registry._EVENTS)) == 1
    clock[0] = datetime.fromisoformat(old["protocol"]["end_date"] + "T00:00:00+08:00")
    clock[0] += timedelta(days=1)
    following = automatic.prepare_default_comparison(
        live, project_root=tmp_path, defaults={**config, "window_days": 90}, selection_policy=POLICY
    )
    assert following["status"] == "ready"
    assert following["comparison"]["protocol"]["protocol_id"] != old["protocol_id"]


def test_method_snapshot_must_match_the_complete_file_set(ticking, config, tmp_path):
    live, clock, _, _, _ = ticking
    live.ledger.add_method(
        name="extra-method",
        hypothesis="different logic",
        files={"method.md": "fixture", "extra.py": "additional code"},
    )
    defaults = automatic.ComparisonDefaults.model_validate(
        {**config, "nav_method_name": "extra-method"}
    )
    assert automatic._method(live, tmp_path, defaults, clock[0]) is None


def test_start_skips_weekend_and_last_minute(ticking, config):
    live, _, _, _, _ = ticking
    now = datetime(2026, 5, 15, 20, 15, tzinfo=ZoneInfo("Asia/Shanghai"))
    start, target = automatic._start(live, now, automatic.ComparisonDefaults.model_validate(config))
    assert start.isoformat() == "2026-05-18T20:30:00+08:00"
    assert target.isoformat() == "2026-05-19"
