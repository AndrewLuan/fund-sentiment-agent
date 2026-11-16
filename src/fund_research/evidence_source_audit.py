"""只读审计证据所引用网页工具返回中的表示声明。

audit_evidence_sources 接受已登记的 Evidence 和 SearchRun 对象或字典，逐证据返回
match、mismatch 或 unverifiable 及原因。它以检索 ID 和结果序号绑定，重复 URL
按序号处理；调用 web_capture.prepare_web_capture 复用来源解析及映射，并核对
重建的结果清单。缺失原文、旧格式及需要人工来源解释的返回保持不可判定。
此模块不读写账本、不联网，也不认证原页面的真实性或完整性。输入记录的模型
校验错误交给调用方；重复 ID 和不可解析的来源作为逐条审计结果返回。
"""

from collections import Counter

from .models import Evidence, SearchRun
from .web_capture import prepare_web_capture


def audit_evidence_sources(evidence, search_runs):
    """按输入顺序返回审计行；空证据列表返回空列表。"""
    items = [Evidence.model_validate(x) for x in evidence]
    runs = [SearchRun.model_validate(x) for x in search_runs]
    evidence_counts = Counter(x.evidence_id for x in items)
    run_counts = Counter(x.search_run_id for x in runs)
    by_id = {x.search_run_id: x for x in runs}
    output = []
    for item in items:
        row = {
            "evidence_id": item.evidence_id,
            "search_run_id": str(item.search_run_id) if item.search_run_id else None,
            "search_result_index": item.search_result_index,
            "status": "unverifiable",
            "reason": "",
        }
        output.append(row)
        if evidence_counts[item.evidence_id] != 1:
            row["reason"] = "duplicate_evidence_id"
            continue
        if item.search_run_id is None or item.search_result_index is None:
            row["reason"] = "no_search_reference"
            continue
        if run_counts[item.search_run_id] != 1:
            row["reason"] = (
                "missing_search_run"
                if not run_counts[item.search_run_id]
                else "duplicate_search_run_id"
            )
            continue
        run = by_id[item.search_run_id]
        index = item.search_result_index
        if index >= len(run.results):
            row["reason"] = "result_index_out_of_range"
            continue
        if item.url != run.results[index].url:
            row.update(status="mismatch", reason="evidence_result_url_mismatch")
            continue
        if run.raw_response is None:
            row["reason"] = "missing_raw_response"
            continue
        actions = set(run.parameters) - {"response_length"}
        if not actions or not actions <= {"open", "click"}:
            row["reason"] = "non_page_or_unknown_parameters"
            continue
        capture = {
            "started_at": run.started_at,
            "completed_at": run.completed_at,
            "parameters": run.parameters,
            "result": run.raw_response,
        }
        try:
            parsed = prepare_web_capture(
                capture,
                outcome=run.outcome,
                error=run.error,
                method_id=run.method_id,
                provider=run.provider,
            )
        except (ValueError, TypeError) as exc:
            row["reason"] = "unparseable_or_source_interpretation_required"
            row["detail"] = str(exc)
            continue
        reconstructed = parsed["search_run"]["results"]
        if reconstructed != [x.model_dump(mode="json") for x in run.results]:
            row["reason"] = "reconstructed_results_mismatch"
            continue
        mapped = [x for x in parsed["source_map"] if x["search_result_index"] == index]
        if len(mapped) != 1:
            row["reason"] = "ambiguous_result_mapping"
            continue
        source = parsed["inspection"]["sources"][mapped[0]["source_index"]]
        expected = source.get("source_representation")
        actual = (
            item.provenance.source_representation.model_dump(mode="json")
            if item.provenance and item.provenance.source_representation
            else None
        )
        row["expected_representation"] = expected
        row["recorded_representation"] = actual
        row["status"] = "match" if expected == actual else "mismatch"
        row["reason"] = "representation_matches" if expected == actual else "representation_differs"
    return output
