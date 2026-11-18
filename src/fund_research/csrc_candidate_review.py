"""只读核对证监会候选、独立公告原件和份额声明的审阅准备情况。

inspect_candidate_review 复用 csrc_candidate_manifest 重放查询，调用 _read_file
校验公告及映射原件。调用方提供正文定位、份额定位及关联说明；返回准备状态和
缺口，所有语义关联保持调用方声明。无目录链接时保留原缺失状态。更正关联只
保留声明及其原件引用。时间均为调用方声明，仅比较声明的先后顺序；
本模块不认证时钟和关系，不写账本、不联网、不执行账户对账。
"""

from .corporate_action_review import _read_file
from .csrc_candidate_manifest import inspect_candidates
from .paper import _instant


def inspect_candidate_review(
    *,
    manifest_args,
    position,
    announcement=None,
    share_location=None,
    association=None,
    correction=None,
    reviewed_at,
):
    """检查候选及独立原件，返回人工审阅所需信息和缺口。"""
    manifest = inspect_candidates(**manifest_args)
    candidates = manifest["candidates"]
    if type(position) is not int or position < 0 or position >= len(candidates):
        raise ValueError("candidate position unavailable")
    candidate = candidates[position]
    cutoff = _instant(reviewed_at)
    if _instant(manifest["source"]["observed_at"]) > cutoff:
        raise ValueError("candidate observed after review")
    gaps = []
    if announcement is None:
        gaps.append("announcement_missing")
    else:
        if not isinstance(announcement, dict) or set(announcement) != {
            "file",
            "url",
            "observed_at",
            "location",
        }:
            raise ValueError("invalid announcement declaration")
        _read_file(announcement["file"])
        if _instant(announcement["observed_at"]) > cutoff:
            raise ValueError("announcement observed after review")
        if not isinstance(announcement["url"], str) or not announcement["url"].strip():
            gaps.append("announcement_url_missing")
        if not isinstance(announcement["location"], str) or not announcement["location"].strip():
            gaps.append("announcement_location_missing")
    if not isinstance(share_location, str) or not share_location.strip():
        gaps.append("share_location_missing")
    if not isinstance(association, str) or not association.strip():
        gaps.append("association_missing")
    if correction is not None:
        if not isinstance(correction, dict) or set(correction) != {"file", "location", "basis"}:
            raise ValueError("invalid correction declaration")
        _read_file(correction["file"])
        if not all(
            isinstance(correction[k], str) and correction[k].strip() for k in ("location", "basis")
        ):
            gaps.append("correction_basis_missing")
    return dict(
        candidate=candidate,
        capture_id=manifest["capture_id"],
        capture=manifest["capture"],
        source=manifest["source"],
        reviewed_at=cutoff.isoformat(),
        time_declaration="caller_reported_order_only",
        time_verified=False,
        query_code=manifest["query_code"],
        target_share=manifest["target_share"],
        mapping_evidence=manifest["mapping_evidence"],
        announcement=announcement,
        share_location=share_location,
        association=association,
        correction=correction,
        declaration_status="caller_declared_unverified",
        mapping_status="unknown",
        correction_status="unknown",
        coverage_status="unknown",
        readiness="ready_for_manual_review" if not gaps else "incomplete",
        gaps=gaps,
    )
