"""论坛档案同步离线测试：用小型 gzip 与显式日期验证来源失败和时间泄漏边界。

topic 构造合成原帖，read 写入临时压缩文件并调用真实完整读取入口。重点验证
补充不能反选早期正文、父正文后改必须推迟候选补充、重复保留、北京时间跨日，
以及损坏/被质疑/哈希错/超预算档案不能返回可训练集合。无网络和真实收益拟合。
"""

import gzip
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone

import pandas as pd
import pytest

from fund_research.forum_archive import (
    daily_forum_text,
    read_v2ex_events,
    topic_events,
)

RULES = {"candidate_nodes": ("invest",), "candidate_terms": ("基金",)}
DAY = 1609459200  # 2021-01-01 00:00 UTC


def topic():
    return {
        "id": 1,
        "url": "https://www.v2ex.com/t/1",
        "created": DAY,
        "last_modified": DAY,
        "last_touched": DAY + 999999,
        "title": "基金",
        "content": "考虑卖出",
        "node": {"name": "qna"},
        "supplements": [{"created": DAY + 86400, "content": "补充意见"}],
    }


def read(tmp_path, rows, **kwargs):
    source = tmp_path / "source.gz"
    source.write_bytes(gzip.compress(b"".join(json.dumps(r).encode() + b"\n" for r in rows)))
    defaults = dict(
        expected_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        expected_rows=len(rows),
        archive_at=datetime(2022, 1, 1, tzinfo=timezone.utc),
        temporal_integrity="unverified",
        **RULES,
    )
    return read_v2ex_events(source, **(defaults | kwargs))


def test_separate_supplement_and_ignore_thread_activity():
    row = topic()
    before = deepcopy(row)
    events = topic_events(row, **RULES)
    assert row == before
    assert [e["text"] for e in events] == ["基金\n考虑卖出", "补充意见"]
    assert [e["assumed_source_available_at"].timestamp() for e in events] == [DAY, DAY + 86400]


def test_future_supplement_cannot_select_past_topic():
    row = topic()
    row.update(title="软件咨询", content="如何安装")
    row["supplements"][0]["content"] = "基金"
    assert topic_events(row, **RULES) == []


def test_parent_revision_delays_inherited_supplement_selection():
    row = topic()
    row["last_modified"] = DAY + 2 * 86400
    events = topic_events(row, **RULES)
    assert all(e["assumed_source_available_at"].timestamp() == DAY + 2 * 86400 for e in events)
    assert events[1]["source_created_at"].timestamp() == DAY + 86400


def test_repeats_survive_and_no_empty_days_are_created(tmp_path):
    row = topic()
    row["supplements"][0]["created"] += 86400
    events, summary = read(tmp_path, [row, row])
    assert summary["source_rows"] == 2 and summary["event_rows"] == 4
    assert events.line.tolist() == [1, 1, 2, 2]
    daily = daily_forum_text(events)
    assert daily.source_date.dt.strftime("%Y-%m-%d").tolist() == ["2021-01-01", "2021-01-03"]
    assert daily.daily_text.tolist() == ["基金\n考虑卖出\n基金\n考虑卖出", "补充意见\n补充意见"]
    assert daily.event_count.tolist() == [2, 2]
    assert daily.assumed_available_at.iloc[0].isoformat() == "2021-01-02T12:00:00+08:00"


def test_china_date_boundary(tmp_path):
    row = topic()
    row["created"] = row["last_modified"] = DAY + 16 * 3600
    row["supplements"] = []
    events, _ = read(tmp_path, [row])
    assert daily_forum_text(events).source_date.iloc[0] == pd.Timestamp("2021-01-02")


@pytest.mark.parametrize(
    "mutation",
    [
        {"created": True},
        {"id": "1"},
        {"url": "https://v2ex.com/t/2"},
        {"last_modified": DAY - 1},
        {"content": None},
        {"supplements": [{"created": DAY - 1, "content": "早于正文"}]},
    ],
)
def test_malformed_topic_rejected_even_if_not_candidate(mutation):
    row = topic() | {"title": "无关", "content": "无关", "supplements": []} | mutation
    with pytest.raises(ValueError):
        topic_events(row, **RULES)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"expected_sha256": "0" * 64}, "SHA256"),
        ({"expected_rows": 2}, "完整行数"),
        ({"max_line_bytes": 20}, "预算"),
        ({"max_decoded_bytes": 20}, "预算"),
        ({"temporal_integrity": "challenged"}, "unverified"),
        ({"archive_at": datetime(2021, 1, 1, tzinfo=timezone.utc)}, "归档版本"),
        ({"archive_at": datetime(2022, 1, 1)}, "时区"),
    ],
)
def test_source_contract_failures(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        read(tmp_path, [topic()], **overrides)


def test_bad_non_candidate_time_blocks_complete_archive(tmp_path):
    row = topic() | {"title": "无关", "content": "", "supplements": [], "last_modified": 2000000000}
    with pytest.raises(ValueError, match="归档版本"):
        read(tmp_path, [topic(), row])


def test_no_candidates_not_fabricated_as_zero_text(tmp_path):
    events, summary = read(tmp_path, [topic() | {"title": "其它", "content": ""}])
    assert events.empty and summary["complete_stream"]
    assert daily_forum_text(events).empty


def test_broken_json_does_not_return_partial(tmp_path):
    source = tmp_path / "broken.gz"
    source.write_bytes(gzip.compress(json.dumps(topic()).encode() + b"\n{broken"))
    with pytest.raises(json.JSONDecodeError):
        read_v2ex_events(
            source,
            expected_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            expected_rows=2,
            archive_at=datetime(2022, 1, 1, tzinfo=timezone.utc),
            temporal_integrity="unverified",
            **RULES,
        )


def test_naive_event_timestamp_rejected(tmp_path):
    events, _ = read(tmp_path, [topic()])
    events["assumed_source_available_at"] = events.assumed_source_available_at.dt.tz_localize(None)
    with pytest.raises(ValueError, match="时区"):
        daily_forum_text(events)
