"""验证新浪评论离线适配的来源边界；只使用合成 JSON，不访问网络。

覆盖 API 失败、新闻绑定、坏行、空列表及正文缺失，并检查跨列表重复、原始字段
与可变对象隔离。未知字段不丢失，媒体标题不补成评论，日期不推断时区或历史可用性。
"""

from copy import deepcopy

import pytest

from fund_research.sina_evidence import extract_sina_comments


def source():
    return {
        "result": {
            "status": {"code": 0},
            "news": {"channel": "cj", "newsid": "example", "title": "媒体标题"},
            "cmntlist": [],
            "hot_list": [],
            "count": {"total": 33, "show": 4},
        }
    }


def extract(value):
    return extract_sina_comments(value, expected_channel="cj", expected_newsid="example")


def test_empty_lists_only_describe_response():
    output = extract(source())
    assert output["rows"] == []
    assert output["returned_count_by_list"] == {"cmntlist": 0, "hot_list": 0}
    assert output["source_counts"] == {"total": 33, "show": 4}
    assert output["list_completeness"] == "unverified"


@pytest.mark.parametrize("code", [1, -1, True, "0", None])
def test_bad_status_never_means_empty(code):
    value = source()
    value["result"]["status"]["code"] = code
    with pytest.raises(ValueError):
        extract(value)


@pytest.mark.parametrize("value", [{"status": 0, "msg": "非法请求", "data": []}, {}, []])
def test_other_response_shapes_rejected(value):
    with pytest.raises(ValueError):
        extract(value)


@pytest.mark.parametrize("field", ["cmntlist", "hot_list"])
@pytest.mark.parametrize("bad", [None, {}, ""])
def test_missing_or_invalid_list_rejects_batch(field, bad):
    value = source()
    value["result"][field] = bad
    with pytest.raises(ValueError):
        extract(value)
    del value["result"][field]
    with pytest.raises(ValueError):
        extract(value)


@pytest.mark.parametrize("field", ["channel", "newsid"])
def test_news_or_comment_binding_mismatch_rejects_batch(field):
    value = source()
    value["result"]["news"][field] = "other"
    with pytest.raises(ValueError):
        extract(value)
    value = source()
    value["result"]["cmntlist"] = [{"content": "valid"}, {field: "other"}]
    with pytest.raises(ValueError):
        extract(value)


@pytest.mark.parametrize("bad", [None, {"uid": 123}, {"mid": True}, {"content": 12}])
def test_one_bad_row_is_not_silently_dropped(bad):
    value = source()
    value["result"]["hot_list"] = [{"content": "valid"}, bad]
    with pytest.raises(ValueError):
        extract(value)


def test_lists_keep_duplicate_positions_raw_fields_and_html_context():
    comment = {
        "mid": "001",
        "uid": "002",
        "nick": "合成名字",
        "time": "无时区的源日期",
        "content": '<p>这也行<img alt="[疑问]" src="/image"></p>',
        "parent_mid": "previous",
        "unknown": [1],
    }
    value = source()
    value["result"]["cmntlist"] = [comment, deepcopy(comment)]
    value["result"]["hot_list"] = [deepcopy(comment)]
    before = deepcopy(value)
    output = extract(value)
    assert [(r["source_list"], r["source_index"]) for r in output["rows"]] == [
        ("cmntlist", 0),
        ("cmntlist", 1),
        ("hot_list", 0),
    ]
    for row in output["rows"]:
        assert row["source_record"] == comment
        assert row["selected_text"] == "这也行[疑问]"
        assert row["author"] == {"source_id": "002", "name": "合成名字"}
        assert row["source_time_fields"] == {"time": "无时区的源日期"}
        assert row["content"]["raw_html"] == comment["content"]
        assert row["content_scope"] == "excerpt"
        assert row["full_text_status"] == "unverified"
    assert output["source_response"] == before
    output["rows"][0]["source_record"]["unknown"].append(2)
    output["source_response"]["result"]["count"]["total"] = 0
    assert output["rows"][1]["source_record"]["unknown"] == [1]
    assert output["source_counts"]["total"] == 33
    assert value == before


def test_absent_comment_does_not_borrow_title_or_parent():
    value = source()
    value["result"]["cmntlist"] = [{"parent": "别人的话"}, {"content": "<p> </p>"}]
    output = extract(value)
    assert all(r["selected_text"] is None for r in output["rows"])
    assert output["rows"][0]["source_time_fields"] == {"time": None}


@pytest.mark.parametrize("channel,newsid", [("", "example"), ("cj", " "), (1, "example")])
def test_expected_binding_required(channel, newsid):
    with pytest.raises(ValueError):
        extract_sina_comments(source(), expected_channel=channel, expected_newsid=newsid)
