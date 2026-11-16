"""离线验证证据概览保留重复、时间边界与身份未知，并通过 CLI 读取真实临时账本。

item 生成跨域、重复来源及缺失账号的合成证据；测试检查统计而不假定独立人数。
时间案例区分原帖发布、实际获取及登记，基金筛选不从正文猜测相关性。
显式小批ID与既有筛选取交集，遗漏、重复或空清单拒绝，不能绕过时间边界。
CLI 验证带时区参数、错误返回与账本字节不变；不访问网络或训练模型。
来源表示按声明的重写摘要和未声明分别统计，保留重复、来源范围及未知发布时间。
"""

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.coverage import summarize_evidence_coverage
from fund_research.ledger import Ledger
from fund_research.models import EvidenceInput

AS_OF = "2020-01-02T12:00:00Z"
SINCE = "2020-01-02T00:00:00Z"


def item(identity, *, host="one.example", author="07", source="100", **extra):
    return {
        "evidence_id": identity,
        "url": f"https://{host}/discussion",
        "content": "基金161725的表达；正文出现代码不自动增加基金标签。",
        "query": "合成查询",
        "observed_at": "2020-01-02T10:00:00Z",
        "recorded_at": AS_OF,
        "provenance": {
            "author": {"name": "同名账号", "source_id": author},
            "source_record_id": source,
            "content_scope": "body",
            "source_times": [{"role": "publication", "text": "今天"}],
        },
        **extra,
    }


def test_repeated_material_retained_and_identities_scoped_by_host():
    records = [
        item("a", related_funds=["161725"], published_at="2020-01-01T10:00:00Z"),
        item("a-summary", related_funds=["161725"]),
        item("unknown", author=None, source=None),
        item("other-domain", host="two.example"),
        item("other-author", author="08", source="101"),
    ]
    records[1]["provenance"]["content_scope"] = "excerpt"
    original = copy.deepcopy(records)
    result = summarize_evidence_coverage(records, as_of=AS_OF, observed_since=SINCE)
    assert result["selected_evidence_ids"] == [e["evidence_id"] for e in records]
    assert result["summary"] == {
        "evidence_records": 5,
        "content_scopes": {"body": 4, "excerpt": 1},
        "source_representation_counts": {"not_declared": 5},
        "source_kinds": {"web": 5},
        "declared_account_keys": 3,
        "records_without_account_id": 1,
        "declared_source_record_keys": 3,
        "repeated_source_record_entries": 1,
        "records_without_source_record_id": 1,
        "known_published_at_records": 1,
        "unknown_published_at_records": 4,
        "published_before_observed_since_records": 1,
    }
    assert [g["evidence_records"] for g in result["by_source_host"]] == [4, 1]
    assert records == original
    subset = summarize_evidence_coverage(records, as_of=AS_OF, fund_code="161725")
    assert subset["selected_evidence_ids"] == ["a", "a-summary"]
    assert subset["input_records_sha256"] == result["input_records_sha256"]
    records[0]["content"] += "补充"
    assert (
        summarize_evidence_coverage(records, as_of=AS_OF)["input_records_sha256"]
        != result["input_records_sha256"]
    )


def test_representation_counts_preserve_unknown_and_duplicate_sources():
    records = [item("a"), item("b"), item("c", host="two.example")]
    records[0]["provenance"]["source_representation"] = {
        "kind": "rewritten_summary",
        "original_url": "https://one.example/original",
    }
    records[1]["provenance"]["source_representation"] = {
        "kind": "rewritten_summary",
        "original_url": "https://one.example/original",
    }
    records[2]["provenance"] = None
    report = summarize_evidence_coverage(records, as_of=AS_OF)
    assert report["summary"]["source_representation_counts"] == {
        "not_declared": 1,
        "rewritten_summary": 2,
    }
    assert report["by_source_host"][0]["source_representation_counts"] == {"rewritten_summary": 2}
    assert report["by_source_host"][1]["source_representation_counts"] == {"not_declared": 1}
    assert report["summary"]["unknown_published_at_records"] == 3
    assert (
        summarize_evidence_coverage([], as_of=AS_OF)["summary"]["source_representation_counts"]
        == {}
    )


def test_observation_window_and_asof_guard_both_availability_times():
    records = [
        item("boundary", observed_at=SINCE),
        item("late-registration", recorded_at="2020-01-03T00:00:00Z"),
        item(
            "late-observation",
            observed_at="2020-01-03T00:00:00Z",
            recorded_at="2020-01-03T01:00:00Z",
        ),
        item("old-observation", observed_at="2020-01-01T23:59:59Z"),
    ]
    result = summarize_evidence_coverage(
        records, as_of="2020-01-02T20:00:00+08:00", observed_since=SINCE
    )
    assert result["selected_evidence_ids"] == ["boundary"]
    assert result["excluded_records"] == 3
    assert result["summary"]["unknown_published_at_records"] == 1


def test_legacy_and_blank_ids_remain_unknown_without_name_inference():
    legacy = item("legacy")
    del legacy["provenance"]
    records = [legacy, item("blank", author="  ", source="")]
    result = summarize_evidence_coverage(records, as_of=AS_OF)["summary"]
    assert result["declared_account_keys"] == result["declared_source_record_keys"] == 0
    assert result["records_without_account_id"] == result["unknown_published_at_records"] == 2
    assert result["content_scopes"] == {"body": 1, "unknown": 1}
    assert result["published_before_observed_since_records"] is None


@pytest.mark.parametrize(
    "records,kwargs",
    [
        ([item("duplicate"), item("duplicate")], {}),
        ([], {"as_of": "2020-01-02T12:00:00"}),
        ([], {"observed_since": "2020-01-02T00:00:00"}),
        ([], {"observed_since": "2020-01-03T00:00:00Z"}),
        ([], {"fund_code": "bad-code"}),
    ],
)
def test_invalid_identity_or_request_rejected(records, kwargs):
    with pytest.raises(ValueError):
        summarize_evidence_coverage(records, **{"as_of": AS_OF, **kwargs})


def test_empty_selection_is_explicit_without_assumed_population():
    result = summarize_evidence_coverage([item("unassigned")], as_of=AS_OF, fund_code="161725")
    assert result["selected_evidence_ids"] == result["by_source_host"] == []
    assert result["input_records"] == result["excluded_records"] == 1
    assert result["summary"]["evidence_records"] == 0
    assert result["summary"]["known_published_at_records"] == 0


def test_explicit_batch_retains_repeats_and_does_not_include_other_material():
    records = [item("a"), item("a-repeat"), item("unselected", host="two.example")]
    whole = summarize_evidence_coverage(records, as_of=AS_OF)
    batch = summarize_evidence_coverage(records, as_of=AS_OF, evidence_ids=["a-repeat", "a"])
    assert batch["selection"]["evidence_ids"] == ["a-repeat", "a"]
    assert batch["selected_evidence_ids"] == ["a", "a-repeat"]
    assert batch["summary"]["evidence_records"] == 2
    assert batch["summary"]["declared_account_keys"] == 1
    assert batch["summary"]["repeated_source_record_entries"] == 1
    assert [row["source_host"] for row in batch["by_source_host"]] == ["one.example"]
    assert batch["input_records_sha256"] == whole["input_records_sha256"]


def test_explicit_ids_intersect_all_existing_filters():
    records = [
        item("eligible", related_funds=["161725"]),
        item("old", related_funds=["161725"], observed_at="2020-01-01T23:59:59Z"),
        item("wrong-fund", related_funds=["110022"]),
        item("late-registration", related_funds=["161725"], recorded_at="2020-01-03T00:00:00Z"),
        item("late-observation", related_funds=["161725"], observed_at="2020-01-03T00:00:00Z"),
    ]
    result = summarize_evidence_coverage(
        records,
        as_of=AS_OF,
        observed_since=SINCE,
        fund_code="161725",
        evidence_ids=[row["evidence_id"] for row in records],
    )
    assert result["selected_evidence_ids"] == ["eligible"]
    assert result["excluded_records"] == 4
    empty = summarize_evidence_coverage(records, as_of=AS_OF, evidence_ids=["late-registration"])
    assert empty["selected_evidence_ids"] == []


@pytest.mark.parametrize("selection", [[], ["a", "a"], ["missing"], ["a", "missing"], [""]])
def test_invalid_explicit_batch_is_not_silently_shortened(selection):
    with pytest.raises(ValueError):
        summarize_evidence_coverage([item("a")], as_of=AS_OF, evidence_ids=selection)


def test_cli_preserves_ledger_and_rejects_naive_cutoff(tmp_path):
    def clock():
        return datetime(2020, 1, 2, 12, tzinfo=timezone.utc)

    ledger = Ledger(tmp_path, clock=clock)
    payload = item("temporary", related_funds=["161725"])
    del payload["evidence_id"], payload["recorded_at"]
    evidence = ledger.add_evidence(EvidenceInput.model_validate(payload))
    path = tmp_path / "evidence.jsonl"
    before = path.read_bytes()
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    runner = CliRunner()
    args = ["--config", str(config), "--data-dir", str(tmp_path), "evidence-coverage"]
    success = runner.invoke(
        app, [*args, "--as-of", AS_OF, "--observed-since", SINCE, "--fund", "161725"]
    )
    assert success.exit_code == 0, success.output
    assert json.loads(success.stdout)["selected_evidence_ids"] == [evidence.evidence_id]
    second = ledger.add_evidence(EvidenceInput.model_validate(payload))
    before = path.read_bytes()
    explicit = runner.invoke(
        app,
        [
            *args,
            "--as-of",
            AS_OF,
            "--evidence-id",
            second.evidence_id,
            "--evidence-id",
            evidence.evidence_id,
        ],
    )
    assert explicit.exit_code == 0, explicit.output
    assert json.loads(explicit.stdout)["selected_evidence_ids"] == [
        evidence.evidence_id,
        second.evidence_id,
    ]
    missing = runner.invoke(app, [*args, "--evidence-id", "missing"])
    assert missing.exit_code != 0
    assert "证据ID不存在" in missing.output
    failure = runner.invoke(app, [*args, "--as-of", "2020-01-02T12:00:00"])
    assert failure.exit_code != 0
    assert "timezone" in failure.output
    assert path.read_bytes() == before
