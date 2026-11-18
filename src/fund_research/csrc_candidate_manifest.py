"""只读重放证监会查询原件并关联调用方声明的基金份额。

inspect_candidates 接受元数据、响应及映射证据的绝对路径与 SHA256 引用，复用
corporate_action_review 的文件校验和 csrc_discovery 的查询解析。每次捕获及其
页内位置构成候选身份；空结果、重复项和缺失链接均保留。查询代码和目标份额
由调用方声明，映射语义与来源真实性未认证。捕获身份包含绝对路径，文件迁移
会产生新身份；候选身份描述捕获位置，份额映射身份需另行建立。
此模块不联网、不写账本或计算收益；
文件与响应校验失败直接抛错，覆盖状态始终 unknown。
"""

import hashlib
import json
import re

from .corporate_action_review import _read_file
from .csrc_discovery import parse_directory


def inspect_candidates(*, capture, query_code, target_share, mapping_evidence):
    """重放一组已保存查询，并保留调用方声明的份额映射依据。"""
    if not isinstance(capture, dict) or set(capture) != {"metadata", "body"}:
        raise ValueError("invalid capture references")
    if not isinstance(target_share, dict) or set(target_share) != {"fund_code", "share_class"}:
        raise ValueError("invalid target share declaration")
    if not isinstance(target_share["fund_code"], str) or not re.fullmatch(
        r"[0-9]{6}", target_share["fund_code"]
    ):
        raise ValueError("invalid target share code")
    if not isinstance(target_share["share_class"], str) or not target_share["share_class"].strip():
        raise ValueError("invalid target share class")
    if not isinstance(mapping_evidence, list) or not mapping_evidence:
        raise ValueError("mapping evidence required")
    for ref in mapping_evidence:
        _read_file(ref)
    metadata = json.loads(_read_file(capture["metadata"]))
    raw = _read_file(capture["body"])
    if metadata["method"] != "GET" or metadata["status"] != 200:
        raise ValueError("a successful GET response is required")
    parsed = parse_directory(
        raw,
        requested_fund_code=query_code,
        endpoint=metadata["url"],
        parameters=metadata["parameters"],
        observed_at=metadata["completed_at"],
        sha256=metadata["sha256"],
    )
    identity = hashlib.sha256(
        json.dumps(capture, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    candidates = []
    for item in parsed["announcements"]:
        fields = item["raw_fields"]
        candidates.append(
            dict(
                capture_id=identity,
                position=item["position"],
                fund_code=item["fund_code"],
                title=item["title"],
                link=item["link"],
                link_status=item["link_status"],
                report_code=fields.get("reportCode"),
                upload_date=fields.get("uploadDate"),
                report_send_date=fields.get("reportSendDate"),
                raw_fields=fields,
                applicability_status="unknown",
            )
        )
    return dict(
        capture_id=identity,
        capture=capture,
        query_code=query_code,
        target_share=target_share,
        mapping_evidence=mapping_evidence,
        mapping_status="unknown",
        source=parsed["source"],
        total_records=parsed["total_records"],
        total_display_records=parsed["total_display_records"],
        candidates=candidates,
        coverage_status="unknown",
    )
