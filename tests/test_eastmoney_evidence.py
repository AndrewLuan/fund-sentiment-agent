"""验证东方财富列表的离线交接，不使用真实用户数据或访问网络。

覆盖失败与源成功空列表的区别、坏行拒绝、重复及未知字段保留、输入隔离，
并检查问答、转述、标题与摘要没有被合并或升级为已核验正文。
"""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from fund_research.eastmoney_evidence import extract_eastmoney_author_list


def test_source_success_empty_is_not_a_completeness_claim():
    result = extract_eastmoney_author_list({"re": True, "result": [], "count": 100})
    assert result["rows"] == []
    assert result["response_status"] == "source_success"
    assert result["returned_count"] == 0
    assert result["source_count"] == 100
    assert result["list_completeness"] == "unverified"


@pytest.mark.parametrize(
    "source",
    [
        {"re": False, "result": []},
        {"re": True},
        {"re": True, "result": None},
        {"re": True, "result": {}},
        {"result": []},
        {"re": "true", "result": []},
        {"re": True, "result": [], "count": True},
        [],
    ],
)
def test_failure_or_unknown_result_never_becomes_successful_empty(source):
    with pytest.raises(ValueError):
        extract_eastmoney_author_list(source)


def test_repeated_rows_and_unknown_fields_survive_without_mutating_input():
    post = {
        "post_id": 12,
        "post_user": {"user_id": "001", "user_nickname": "示例", "extra": [1]},
        "post_content": "重复观点",
        "post_pic_url": ["/a", "/a"],
        "qa": {"unknown": ["保留"]},
        "post_last_time": "时间未知",
    }
    source = {"re": True, "result": [post, deepcopy(post)], "extra": {"unknown": 1}}
    before = deepcopy(source)
    result = extract_eastmoney_author_list(source)
    assert result["returned_count"] == 2
    assert [r["source_index"] for r in result["rows"]] == [0, 1]
    assert [r["source_record_id"] for r in result["rows"]] == ["12", "12"]
    assert result["rows"][0]["author"] == {"source_id": "001", "name": "示例"}
    assert result["rows"][0]["source_image_urls"] == ["/a", "/a"]
    assert result["rows"][0]["source_time_fields"]["post_last_time"] == "时间未知"
    assert result["source_response"] == source
    result["rows"][0]["source_record"]["qa"]["unknown"].append("改动")
    result["source_response"]["extra"]["unknown"] = 2
    assert result["rows"][1]["source_record"]["qa"] == {"unknown": ["保留"]}
    assert source == before


def test_question_answer_and_quoted_source_remain_separate():
    fields = {
        "post_content": "【问】为什么？【答】待披露。",
        "post_title": "标题",
        "post_abstract": "摘要",
        "ask_question": "为什么？",
        "ask_answer": "待披露。",
        "source_post_content": '<p>别人的观点<img alt="[疑问]"></p>',
        "source_post_title": '<a href="/source">引用标题</a>',
    }
    result = extract_eastmoney_author_list({"re": True, "result": [fields]})
    row = result["rows"][0]
    assert row["selected_text"] == fields["post_content"]
    assert row["selected_text_kind"] == "post_content"
    for name, raw in fields.items():
        assert row["text_fields"][name]["raw_html"] == raw
    assert row["text_fields"]["source_post_content"]["text"] == "别人的观点[疑问]"
    assert row["text_fields"]["source_post_title"]["links"] == [
        {"text": "引用标题", "href": "/source"}
    ]
    assert row["content_scope"] == "excerpt"
    assert row["full_text_status"] == row["speaker_attribution"] == "unverified"
    assert result["images_fetched"] is result["semantic_annotation"] is False


@pytest.mark.parametrize("post", [{}, {"post_content": None}, {"post_content": "<p> </p>"}])
def test_missing_content_does_not_promote_title_or_answer(post):
    result = extract_eastmoney_author_list(
        {"re": True, "result": [{**post, "post_title": "只有标题", "ask_answer": "答复"}]}
    )
    assert result["rows"][0]["selected_text"] is None
    assert result["rows"][0]["selected_text_kind"] is None


def test_abstract_fallback_preserves_source_field_and_missing_dates():
    row = extract_eastmoney_author_list(
        {"re": True, "result": [{"post_content": "", "post_abstract": "仅有摘要..."}]}
    )["rows"][0]
    assert row["selected_text"] == "仅有摘要..."
    assert row["selected_text_kind"] == "post_abstract"
    assert row["source_record_id"] is None
    assert all(value is None for value in row["source_time_fields"].values())


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"post_id": True},
        {"post_id": 1.5},
        {"post_user": {"user_id": 1}},
        {"post_content": 12},
        {"ask_answer": []},
        {"post_publish_time": 123},
        {"post_pic_url": [True]},
    ],
)
def test_one_malformed_row_rejects_batch_instead_of_silently_dropping_it(bad):
    with pytest.raises(ValidationError):
        extract_eastmoney_author_list({"re": True, "result": [{"post_id": "0001"}, bad]})
