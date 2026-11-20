# 功能概述：验证逐建议研究案例的可见时间和训练截止。
# 代码库关系：隔离测试研究投影的时序；到账证据由独立账本审计覆盖。
# 输入输出与副作用：使用合成案例，保留正、负和零数值收益。

from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from fund_research import shadow_advice_horizon_research as research


def test_research_cutoff_retains_positive_negative_and_zero(monkeypatch):
    now = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
    session = SimpleNamespace(clock=lambda: now)

    def sample(_session, identity, *, training_cutoff):
        value = {"gain": "1", "loss": "-2", "zero": "0"}[identity]
        return {
            "status": "observed",
            "case": {
                "label_observed_at": (now - timedelta(seconds=1)).isoformat(),
                "feature_projection_observed_at": now.isoformat(),
                "net_value_exact": value,
                "label": 1 if identity == "gain" else 0 if identity == "loss" else None,
            },
        }

    monkeypatch.setattr(research, "_case", sample)
    result = research.collect_research_cases(
        session, ["gain", "loss", "zero"], training_cutoff=now + timedelta(seconds=1)
    )
    assert result["status"] == "observed"
    assert [row["case"]["net_value_exact"] for row in result["cases"]] == ["1", "-2", "0"]
    assert result["main_account_win_rate"] == "excluded"
    assert (
        research.collect_research_cases(session, ["gain"], training_cutoff=now)["status"]
        == "waiting"
    )


def test_research_discards_projection_crossing_cutoff(monkeypatch):
    now = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
    clock = [now]
    session = SimpleNamespace(clock=lambda: clock[0])

    def cross(_session, _identity, *, training_cutoff):
        clock[0] = now + timedelta(seconds=1)
        return {
            "status": "observed",
            "case": {
                "label_observed_at": now.isoformat(),
                "feature_projection_observed_at": clock[0].isoformat(),
            },
        }

    monkeypatch.setattr(research, "_case", cross)
    result = research.collect_research_cases(
        session, ["case"], training_cutoff=now + timedelta(seconds=1)
    )
    assert result["status"] == "unknown" and result["cases"] == []
    with pytest.raises(ValueError, match="unique binding IDs"):
        research.collect_research_cases(session, ["case", "case"], training_cutoff=now)


def test_new_process_review_uses_real_observation_and_original_inputs(monkeypatch):
    now = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
    clock = [now]
    session = SimpleNamespace(
        clock=lambda: clock[0], lock=nullcontext(), ledger=SimpleNamespace(lock=nullcontext())
    )
    monkeypatch.setattr(research.directories, "_pinned_root", lambda _: nullcontext(lambda: None))
    monkeypatch.setattr(
        research.bindings,
        "read_binding",
        lambda *_: {"status": "ready", "event": {"identity": {"binding": {"action": "buy"}}}},
    )
    inputs = {"sale_batch": {"batch": "original"}}
    monkeypatch.setattr(
        research.archive,
        "_records",
        lambda *_: (
            None,
            None,
            None,
            {("id", "buy"): {"identity": {"case": {"content": {"inputs": inputs}}}}},
        ),
    )
    calls = []

    def read(*_args, **kwargs):
        calls.append(kwargs["before"])
        return (
            {"status": "unknown", "reason": "shadow case process completion unavailable"}
            if len(calls) == 1
            else {"status": "unknown", "reason": "review_after_cutoff"}
        )

    def review(_session, _binding, **kwargs):
        assert kwargs == inputs
        clock[0] = now + timedelta(seconds=2)
        return {"status": "observed"}

    monkeypatch.setattr(research.archive, "read_latest", read)
    monkeypatch.setattr(research.archive, "fresh_review_buy", review)
    cutoff = now + timedelta(seconds=1)
    result = research.collect_research_cases(session, ["id"], training_cutoff=cutoff)
    assert result["status"] == "unknown" and result["cases"] == []
    assert calls == [cutoff, cutoff]
