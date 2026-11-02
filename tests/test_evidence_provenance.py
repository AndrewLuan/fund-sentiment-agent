"""验证可选来源字段经过Pydantic、CLI和追加账本后保持语境与时间边界。

payload生成合成作者、相对时间、引用和指纹；测试旧证据兼容、严格字段检查、
重复引用保留、坏引文拒绝及CLI重新读取。时间字符串不提升为正式发布时间，
追加携带来源的证据也不能把较晚获取的信息用于更早预测。测试只写临时目录。
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fund_research.cli import app
from fund_research.ledger import Ledger
from fund_research.models import Evidence, EvidenceInput


def payload():
    return {
        "url": "https://example.com/topic",
        "content": "作者引用：快跑。作者反对这句话。快跑。",
        "query": "合成话题",
        "observed_at": "2020-01-02T14:00:00Z",
        "provenance": {
            "source_record_id": "reply-123",
            "author": {"name": "作者", "source_id": "007", "href": "/member/example"},
            "source_times": [
                {"role": "unspecified", "text": "5 mins ago", "title": "2020-01-02 21:55 +08:00"},
                {"role": "modification", "text": "昨天修改"},
            ],
            "content_scope": "body",
            "quoted_texts": ["快跑", "快跑"],
            "source_bytes_sha256": "a" * 64,
            "serialized_fragment_sha256": "b" * 64,
        },
    }


def test_old_evidence_parses_without_migration_or_backfill():
    old = payload()
    del old["provenance"]
    old.update(evidence_id="old-record", recorded_at="2020-01-02T14:01:00Z")
    record = Evidence.model_validate(old)
    assert record.provenance is None
    assert "provenance" not in old
    assert record.published_at is None


def test_source_dates_remain_strings_without_changing_availability():
    data = payload()
    data["provenance"]["source_times"][0]["title"] = "1999-01-01 00:00:00Z"
    record = EvidenceInput.model_validate(data)
    assert record.published_at is None
    assert record.observed_at == datetime(2020, 1, 2, 14, tzinfo=timezone.utc)
    assert record.provenance.source_times[1].text == "昨天修改"
    assert record.provenance.quoted_texts == ["快跑", "快跑"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_record_id", 123),
        ("content_scope", "complete_and_verified"),
        ("quoted_texts", ["不存在的引文"]),
        ("quoted_texts", [""]),
        ("quoted_texts", [5]),
        ("source_bytes_sha256", "not-a-hash"),
        ("source_times", [{"role": "publication", "text": 123}]),
        ("source_times", [{"role": "inferred", "text": "昨天"}]),
    ],
)
def test_bad_provenance_rejected(field, value):
    data = payload()
    data["provenance"][field] = value
    with pytest.raises(ValueError):
        EvidenceInput.model_validate(data)


def test_cli_roundtrip_keeps_metadata_repeats_and_old_bytes(tmp_path):
    runner = CliRunner()
    config = Path(__file__).resolve().parents[1] / "config/project.toml"
    data_dir = tmp_path / "ledger"
    prefix = ["--config", str(config), "--data-dir", str(data_dir)]
    old = payload()
    del old["provenance"]
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(old))
    first = runner.invoke(app, [*prefix, "evidence", str(path)])
    assert first.exit_code == 0, first.output
    ledger_file = data_dir / "evidence.jsonl"
    original_bytes = ledger_file.read_bytes()
    path.write_text(json.dumps(payload(), ensure_ascii=False))
    for _ in range(2):
        result = runner.invoke(app, [*prefix, "evidence", str(path)])
        assert result.exit_code == 0, result.output
    result = runner.invoke(app, [*prefix, "records", "evidence"])
    assert result.exit_code == 0, result.output
    records = json.loads(result.stdout)
    assert len({x["evidence_id"] for x in records}) == 3
    assert records[0]["provenance"] is None
    assert records[1]["provenance"] == records[2]["provenance"]
    assert records[1]["provenance"]["author"]["source_id"] == "007"
    assert records[1]["provenance"]["quoted_texts"] == ["快跑", "快跑"]
    assert ledger_file.read_bytes().startswith(original_bytes)
    assert records[1]["published_at"] is None


def test_model_copy_cannot_bypass_quote_validation_at_ledger_write(tmp_path):
    store = Ledger(tmp_path)
    valid = EvidenceInput.model_validate(payload())
    broken = valid.model_copy(update={"content": "已经换成其他正文"})
    with pytest.raises(ValueError, match="quoted_texts"):
        store.add_evidence(broken)
    assert store.records("evidence") == []
