"""验证显式来源时间判断的契约，以及直接实验入口在训练前执行阻断。

全部状态、证据引用、行情和特征均为合成输入；测试不访问引用文件、网页或模型。
模型测试覆盖非法状态与必填证据，实验测试覆盖不同嵌套来源位置、失败记录与旧格式限制。
check_temporal_integrity 不修改输入，Method 仍可登记问题文本，但不是来源真实性认证。
"""

from copy import deepcopy

import pandas as pd
import pytest
from pydantic import ValidationError

from fund_research import experiment
from fund_research.models import Method, TemporalIntegrity, check_temporal_integrity


def _state(status="challenged"):
    return {
        "status": status,
        "reason": " 合成条目内容与日期矛盾 ",
        "evidence_refs": ["local/does-not-exist.json", "https://example.invalid/evidence"],
    }


@pytest.mark.parametrize(
    "state",
    [
        None,
        {"status": "verified"},
        {"status": True},
        {"status": "unverified", "extra": 1},
        {"status": "challenged", "reason": "issue"},
        {"status": "rejected", "reason": " ", "evidence_refs": ["report.json"]},
        {"status": "challenged", "reason": "issue", "evidence_refs": [" "]},
        {"status": "challenged", "reason": "issue", "evidence_refs": [1]},
        {"status": "challenged", "reason": "issue", "evidence_refs": "report.json"},
    ],
)
def test_invalid_explicit_state_rejected(state):
    with pytest.raises(ValidationError):
        TemporalIntegrity.model_validate(state, strict=True)
    with pytest.raises(ValueError, match="temporal_integrity"):
        check_temporal_integrity({"manifest": {"temporal_integrity": state}})


def test_unverified_is_default_and_keeps_original_text_without_opening_references():
    assert TemporalIntegrity().status == "unverified"
    original = {"sources": [{"temporal_integrity": _state("unverified")}, {"old_source": True}]}
    before = deepcopy(original)
    check_temporal_integrity(original)
    assert original == before
    check_temporal_integrity({"legacy": {"files": []}})


@pytest.mark.parametrize("status", ["challenged", "rejected"])
@pytest.mark.parametrize("location", ["top", "source", "collection", "title_audit"])
def test_direct_experiment_blocks_all_source_locations_before_build_or_fit(
    monkeypatch, status, location
):
    provenance = {
        "kind": "historical_archive",
        "retrieved_at": "2024-01-01T00:00:00Z",
        "availability_assumption": {
            "lag_calendar_days": 1,
            "available_hour": 12,
            "timezone": "Asia/Shanghai",
        },
        "manifest": {"source": "synthetic"},
    }
    state = _state(status)
    targets = {
        "top": provenance,
        "source": provenance["manifest"].setdefault("source_manifest", {}),
        "collection": provenance["manifest"].setdefault(
            "collection_manifest", {"sources": [{}, {}]}
        )["sources"][1],
        "title_audit": provenance["manifest"].setdefault(
            "title_archive_audit", {"files": [{"source": {}}]}
        )["files"][0]["source"],
    }
    targets[location]["temporal_integrity"] = state
    before = deepcopy(provenance)

    def forbidden(*args, **kwargs):
        pytest.fail("明确来源时间问题必须先于特征构造和拟合拒绝")

    monkeypatch.setattr(experiment, "build_features", forbidden)
    monkeypatch.setattr(experiment, "_pipeline", forbidden)
    with pytest.raises(experiment.ExperimentError, match="来源时间判断阻止研究") as error:
        experiment.run_experiment(
            pd.DataFrame({"fund_code": ["000001"], "nav_date": ["2020-01-02"], "unit_nav": [1.0]}),
            sentiment=pd.DataFrame({"fund_code": ["000001"]}),
            sentiment_provenance=provenance,
            sentiment_time_mode="archive_assumption",
            evaluation_mode="development_only",
        )
    record = error.value.record
    assert record["status"] == "failed" and record["candidates"] == []
    assert record["development_feedback"]["status"] == "not_started"
    assert record["sentiment_provenance"] == provenance == before
    assert record["usage_restriction"] == "archival_research_only"
    assert "temporal_integrity" in record["error"]["message"]


def test_legacy_and_unverified_still_require_development_only():
    legacy = {
        "kind": "historical_archive",
        "retrieved_at": "2024-01-01T00:00:00Z",
        "manifest": {"source": "legacy"},
        "availability_assumption": {
            "lag_calendar_days": 1,
            "available_hour": 12,
            "timezone": "Asia/Shanghai",
        },
    }
    assert experiment._archive_context(legacy) == legacy["availability_assumption"]
    legacy["manifest"]["temporal_integrity"] = _state("unverified")
    assert experiment._archive_context(legacy) == legacy["availability_assumption"]
    with pytest.raises(experiment.ExperimentError, match="development_only"):
        experiment.run_experiment(
            pd.DataFrame(),
            sentiment=pd.DataFrame(),
            sentiment_provenance=legacy,
            sentiment_time_mode="archive_assumption",
            evaluation_mode="full",
        )


def test_method_can_record_source_problem_without_changing_source_state():
    state = _state()
    method = Method(
        method_id="synthetic",
        name="record issue",
        hypothesis="investigate timestamp mismatch",
        files={"issue.json": str(state)},
        recorded_at="2024-01-01T00:00:00Z",
    )
    assert method.files["issue.json"] == str(state)
    with pytest.raises(ValueError, match="来源时间判断阻止研究"):
        check_temporal_integrity({"method_id": method.method_id, "temporal_integrity": state})
