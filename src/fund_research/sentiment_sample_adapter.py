# 功能概述：把已冻结舆情快照关联到明确的研究样本。
# 主要职责：复用账本依赖核验，保留逐条标注、来源、时间与调用者声明的信号。
# 代码库关系：复用 Ledger 舆情重放及 ForecastInput 契约，不写账本或调用模型。
# 情绪语义、来源真实性和历史持久化保持未知；重复文本按不同证据身份保留。

import hashlib
import json
from datetime import date
from zoneinfo import ZoneInfo

from .models import Evidence, ForecastInput, Method
from .paper import _instant

_RULE = {
    "version": "declared_negative_share_v1",
    "negative": "polarity < 0",
    "denominator": "known_polarity",
    "missing": "unknown",
}
_RULE_SHA256 = hashlib.sha256(
    json.dumps(_RULE, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()


def adapt_sample(
    ledger, *, sample_id, fund_code, base_nav_date, target_nav_date, prediction_cutoff, snapshot_id
):
    """读取单个冻结快照；数值仅描述标注声明，语义状态保持 unknown。"""
    result = dict(
        sample_id=sample_id,
        signal_status="unknown",
        signal=None,
        semantic_verification="unknown",
        rule=_RULE,
        rule_sha256=_RULE_SHA256,
        source_authentication="unknown",
        historical_persistence="unknown",
        references=[],
    )
    try:
        if not isinstance(sample_id, str) or not sample_id.strip() or not snapshot_id:
            raise ValueError("sample or snapshot identity missing")
        cutoff = _instant(prediction_cutoff)
        base, target = date.fromisoformat(base_nav_date), date.fromisoformat(target_nav_date)
        if not base <= cutoff.astimezone(ZoneInfo("Asia/Shanghai")).date() < target:
            raise ValueError("prediction cutoff outside base and target dates")
        with ledger.lock:
            snapshots = [
                r
                for r in ledger._read("sentiment_snapshots")
                if r.get("snapshot_id") == snapshot_id
            ]
            if len(snapshots) != 1:
                raise ValueError("snapshot missing or ambiguous")
            saved = ledger.sentiment_snapshot(snapshot_id)
            manifest = saved["result"]["manifest"]
            if (manifest["fund_code"], manifest["base_nav_date"]) != (fund_code, base_nav_date):
                raise ValueError("sample and snapshot identity mismatch")
            evidence_cutoff = _instant(manifest["cutoff_at"])
            generated = _instant(manifest["generated_at"])
            recorded = _instant(saved["recorded_at"])
            if not evidence_cutoff <= generated <= recorded <= cutoff:
                raise ValueError("snapshot time sequence invalid")
            method_rows, evidence_rows = ledger._read("methods"), ledger._read("evidence")
            methods = {r["method_id"]: Method.model_validate(r) for r in method_rows}
            evidence = {r["evidence_id"]: Evidence.model_validate(r) for r in evidence_rows}
            annotations = ledger._read("annotations")
            if (
                len(methods) != len(method_rows)
                or len(evidence) != len(evidence_rows)
                or len({r["annotation_id"] for r in annotations}) != len(annotations)
            ):
                raise ValueError("duplicate dependency identity")
            request = ForecastInput(
                fund_code=fund_code,
                base_nav_date=base,
                target_nav_date=target,
                information_cutoff=cutoff,
                deadline=cutoff,
                p_up=0.5,
                method_id="audit-only",
                evidence_ids=manifest["evidence_ids"],
                sentiment_snapshot_ids=[snapshot_id],
                data_snapshot_sha256="0" * 64,
                rationale="offline dependency audit",
                mode="forward",
            )
            ledger._validate_forecast_sentiment(
                request, evidence=evidence, methods=methods, now=ledger.clock()
            )
            report = ledger.sentiment_report(snapshot_id)
            cases = report["cases"]
            known = [
                x["annotation"]["polarity"]
                for x in cases
                if x["annotation"]["polarity"] is not None
            ]
            for case in cases:
                source, annotation = case["evidence"], case["annotation"]
                result["references"].append(
                    dict(
                        evidence_id=source["evidence_id"],
                        annotation_id=annotation["annotation_id"],
                        url=source["url"],
                        content=source["content"],
                        provenance=source.get("provenance"),
                        source_kind=source["source_kind"],
                        observed_at=source["observed_at"],
                        recorded_at=source["recorded_at"],
                        annotation_recorded_at=annotation["recorded_at"],
                        polarity=annotation["polarity"],
                        contexts=annotation["contexts"],
                        query=source["query"],
                    )
                )
            result.update(
                snapshot_id=snapshot_id,
                evidence_cutoff=evidence_cutoff.isoformat(),
                snapshot_generated_at=generated.isoformat(),
                snapshot_recorded_at=recorded.isoformat(),
                prediction_cutoff=cutoff.isoformat(),
                target_nav_date=target_nav_date,
                target_identity_status="caller_declared",
                annotation_method_id=manifest["annotation_method_id"],
                feature_method_id=manifest["feature_method_id"],
                snapshot_sha256=manifest["csv_sha256"],
                known_polarity_count=len(known),
                signal=(sum(x < 0 for x in known) / len(known)) if known else None,
                signal_status="caller_declared" if known else "unknown",
            )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result.update(reason=f"{type(exc).__name__}: {exc}", references=[])
    return result
