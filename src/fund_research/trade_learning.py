"""将已核验交易案例投影为可审计的开发样本与时间隔离折。

prepare_trade_learning 仅使用预测概率和截止前证据、标注，保留重复原文；采用 SciPy
连通分量将同目标日、共享预测或证据、持仓区间重叠的案例合组，再用 sklearn
TimeSeriesSplit 生成开发折并清除时间泄漏。输入及切分的规范 SHA256 与排除原因
随结果返回；数据不足时不产生可训练折。本模块消费已由 trade_cases 认证的输出；
生产入口必须自行读取并认证冻结案例，不能把任意调用者字典作为可信标签。
本模块不拟合模型、不读取账户或写入文件。
"""

import hashlib
import json
from collections import Counter
from datetime import date
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import TimeSeriesSplit

from .paper import _instant


def project_prediction_features(forecast, evidence):
    """投影已认证预测的引用材料；保留输入顺序和重复传播。"""
    probability = forecast["p_up"]
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (float, int))
        or not 0 <= probability <= 1
    ):
        raise ValueError("invalid probability")
    refs = forecast["evidence_ids"]
    if not isinstance(refs, list) or len(refs) != len(set(refs)):
        raise ValueError("invalid forecast evidence references")
    identities = [item["evidence_id"] for item in evidence]
    if len(identities) != len(set(identities)) or not set(refs).issubset(identities):
        raise ValueError("evidence identity mismatch")
    selected = [item for item in evidence if item["evidence_id"] in refs]
    if any(not isinstance(item["content"], str) for item in selected):
        raise ValueError("invalid evidence content")
    return dict(p_up=float(probability), evidence=selected)


def candidate_feature_values(samples, candidate):
    """生成训练、登记和未来推理共用的模型输入值。"""
    if candidate == "numeric_logistic":
        return {"p_up": [row["features"]["p_up"] for row in samples]}
    if candidate == "char_tfidf_logistic":
        return [
            "\n".join(item["content"] for item in row["features"]["evidence"]) for row in samples
        ]
    raise ValueError("unsupported candidate")


def _hash(value):
    raw = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _source_url(value):
    """归一化域名、默认端口和片段，保留路径及查询作为来源身份。"""
    if not isinstance(value, str):
        raise ValueError("evidence source URL unavailable")
    parsed = urlsplit(value)
    if (
        parsed.scheme.lower() not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("invalid evidence source URL")
    host = parsed.hostname.lower()
    port = parsed.port
    if port is not None and not (
        (parsed.scheme.lower() == "http" and port == 80)
        or (parsed.scheme.lower() == "https" and port == 443)
    ):
        host += f":{port}"
    return urlunsplit((parsed.scheme.lower(), host, parsed.path or "/", parsed.query, ""))


def prepare_trade_learning(case_output, *, n_splits=2, min_train_samples=4):
    """生成保留证据的开发样本、已隔离折及输入与切分指纹。"""
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if (
        not isinstance(min_train_samples, int)
        or isinstance(min_train_samples, bool)
        or min_train_samples < 2
    ):
        raise ValueError("min_train_samples must be at least two")
    if not isinstance(case_output, dict) or not isinstance(case_output.get("cases"), list):
        raise ValueError("invalid trade cases")
    source_hash = _hash(case_output)
    rows, excluded, seen = [], [], set()
    for case in case_output["cases"]:
        if not isinstance(case, dict):
            raise ValueError("invalid case")
        identity = (case.get("account_id"), case.get("buy_order_id"))
        if any(not isinstance(x, str) or not x for x in identity) or identity in seen:
            raise ValueError("missing or duplicate case identity")
        seen.add(identity)
        status, label = case.get("status"), case.get("label")
        if status != "completed" or label not in ("positive", "negative"):
            excluded.append(
                dict(
                    account_id=identity[0],
                    buy_order_id=identity[1],
                    category="zero" if status == "completed" and label == "zero" else "unknown",
                    status=status,
                    label=label,
                )
            )
            continue
        try:
            forecast = case["prediction"]
            cutoff = _instant(forecast["information_cutoff"])
            available = _instant(case["label_available_at"])
            generated = _instant(case_output["generated_at"])
            if available > generated or cutoff > generated or available <= cutoff:
                raise ValueError("invalid label or cutoff availability")
            probability = forecast["p_up"]
            if (
                isinstance(probability, bool)
                or not isinstance(probability, (float, int))
                or not 0 <= probability <= 1
            ):
                raise ValueError("invalid probability")
            group = case["grouping"]
            target = date.fromisoformat(group["target_nav_date"])
            start, end = (
                date.fromisoformat(group["holding_start"]),
                date.fromisoformat(group["holding_end"]),
            )
            if (
                end < start
                or target > end
                or available.astimezone(ZoneInfo("Asia/Shanghai")).date() < end
                or target.isoformat() != forecast["target_nav_date"]
                or group["fund_code"] != forecast["fund_code"]
            ):
                raise ValueError("invalid grouping")
            evidence = case["evidence"]
            annotations = case.get("annotations", [])
            if not isinstance(evidence, list) or not isinstance(annotations, list):
                raise ValueError("invalid evidence or annotations")
            evidence_ids = [e["evidence_id"] for e in evidence]
            prediction_ids = forecast["evidence_ids"]
            baselines = case.get("baseline_predictions", [])
            if not isinstance(prediction_ids, list) or not isinstance(baselines, list):
                raise ValueError("invalid forecast evidence references")
            if len(prediction_ids) != len(set(prediction_ids)):
                raise ValueError("duplicate forecast evidence references")
            baseline_ids = []
            evidence_deadlines = {identity: cutoff for identity in prediction_ids}
            all_prediction_ids = [forecast["prediction_id"]]
            for base in baselines:
                all_prediction_ids.append(base["prediction_id"])
                base_cutoff = _instant(base["information_cutoff"])
                base_issued = _instant(base["issued_at"])
                if (
                    base["fund_code"] != group["fund_code"]
                    or base["target_nav_date"] != forecast["target_nav_date"]
                    or base_cutoff > cutoff
                    or base_issued < base_cutoff
                    or base_issued > cutoff
                ):
                    raise ValueError("baseline prediction mismatch")
                refs = base["evidence_ids"]
                if not isinstance(refs, list) or len(refs) != len(set(refs)):
                    raise ValueError("invalid baseline evidence references")
                baseline_ids.extend(refs)
                for evidence_id in refs:
                    evidence_deadlines[evidence_id] = min(
                        evidence_deadlines.get(evidence_id, base_cutoff), base_cutoff
                    )
            if len(all_prediction_ids) != len(set(all_prediction_ids)):
                raise ValueError("duplicate prediction identity")
            if len(evidence_ids) != len(set(evidence_ids)) or set(evidence_ids) != set(
                prediction_ids
            ) | set(baseline_ids):
                raise ValueError("evidence identity mismatch")
            source_urls = []
            for e in evidence:
                required_cutoff = evidence_deadlines[e["evidence_id"]]
                if (
                    not isinstance(e["content"], str)
                    or _instant(e["observed_at"]) > required_cutoff
                    or _instant(e["recorded_at"]) > required_cutoff
                    or (e.get("published_at") and _instant(e["published_at"]) > required_cutoff)
                    or (e.get("related_funds") and group["fund_code"] not in e["related_funds"])
                ):
                    raise ValueError("evidence unavailable at cutoff or unrelated fund")
                source_urls.append(_source_url(e["url"]))
            snapshots = case.get("sentiment_snapshots", [])
            if not isinstance(snapshots, list):
                raise ValueError("invalid sentiment snapshots")
            snapshot_ids = [snapshot["snapshot_id"] for snapshot in snapshots]
            if len(snapshot_ids) != len(set(snapshot_ids)):
                raise ValueError("duplicate sentiment snapshot identity")
            by_snapshot = {snapshot["snapshot_id"]: snapshot for snapshot in snapshots}
            annotation_ids = [a["annotation_id"] for a in annotations]
            if len(annotation_ids) != len(set(annotation_ids)):
                raise ValueError("duplicate annotation identity")
            by_annotation = {a["annotation_id"]: a for a in annotations}
            annotation_deadlines = {}
            forecast_annotation_ids = set()
            used_snapshots = set()
            for owner, owner_cutoff, is_forecast in [(forecast, cutoff, True)] + [
                (b, _instant(b["information_cutoff"]), False) for b in baselines
            ]:
                owner_snapshots = owner.get("sentiment_snapshot_ids", [])
                if not isinstance(owner_snapshots, list) or len(owner_snapshots) != len(
                    set(owner_snapshots)
                ):
                    raise ValueError("invalid sentiment snapshot references")
                for snapshot_id in owner_snapshots:
                    if snapshot_id not in by_snapshot:
                        raise ValueError("referenced sentiment snapshot missing")
                    used_snapshots.add(snapshot_id)
                    manifest = by_snapshot[snapshot_id]["result"]["manifest"]
                    refs = manifest["annotation_ids"]
                    if not isinstance(refs, list) or len(refs) != len(set(refs)):
                        raise ValueError("invalid snapshot annotation references")
                    for annotation_id in refs:
                        if annotation_id not in by_annotation:
                            raise ValueError("referenced annotation missing")
                        annotation = by_annotation[annotation_id]
                        if annotation["evidence_id"] not in owner["evidence_ids"]:
                            raise ValueError("annotation evidence not referenced by prediction")
                        annotation_deadlines[annotation_id] = min(
                            annotation_deadlines.get(annotation_id, owner_cutoff), owner_cutoff
                        )
                        if is_forecast:
                            forecast_annotation_ids.add(annotation_id)
            if used_snapshots != set(snapshot_ids):
                raise ValueError("unreferenced sentiment snapshot")
            for annotation_id, required_cutoff in annotation_deadlines.items():
                annotation = by_annotation[annotation_id]
                if _instant(annotation["recorded_at"]) > required_cutoff or (
                    annotation.get("fund_code") and annotation["fund_code"] != group["fund_code"]
                ):
                    raise ValueError("annotation unavailable at cutoff or unrelated fund")
            projected = project_prediction_features(forecast, evidence)
            forecast_evidence = projected["evidence"]
            forecast_annotations = [
                a for a in annotations if a["annotation_id"] in forecast_annotation_ids
            ]
            unreferenced_annotations = [
                a for a in annotations if a["annotation_id"] not in annotation_deadlines
            ]
            baseline_evidence = [e for e in evidence if e["evidence_id"] in baseline_ids]
            rows.append(
                dict(
                    account_id=identity[0],
                    buy_order_id=identity[1],
                    prediction_id=forecast["prediction_id"],
                    prediction_ids=all_prediction_ids,
                    fund_code=group["fund_code"],
                    target_nav_date=target.isoformat(),
                    holding_start=start.isoformat(),
                    holding_end=end.isoformat(),
                    information_cutoff=cutoff.isoformat(),
                    label_available_at=available.isoformat(),
                    label=1 if label == "positive" else 0,
                    features=dict(
                        p_up=projected["p_up"],
                        evidence=forecast_evidence,
                        annotations=forecast_annotations,
                    ),
                    feature_scope="prediction_evidence_only",
                    baseline_evidence=baseline_evidence,
                    unreferenced_annotations=unreferenced_annotations,
                    evidence_ids=evidence_ids,
                    source_urls=source_urls,
                )
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            excluded.append(
                dict(
                    account_id=identity[0],
                    buy_order_id=identity[1],
                    category="unknown",
                    status=status,
                    label=label,
                    reason=f"invalid_input: {exc}",
                )
            )
    rows.sort(
        key=lambda r: (r["target_nav_date"], r["fund_code"], r["account_id"], r["buy_order_id"])
    )
    n = len(rows)
    edges = [(i, i) for i in range(n)]
    for i in range(n):
        a = rows[i]
        for j in range(i):
            b = rows[j]
            if (
                a["target_nav_date"] == b["target_nav_date"]
                or a["prediction_id"] == b["prediction_id"]
                or set(a["prediction_ids"]) & set(b["prediction_ids"])
                or set(a["evidence_ids"]) & set(b["evidence_ids"])
                or set(a["source_urls"]) & set(b["source_urls"])
                or (
                    a["holding_start"] <= b["holding_end"]
                    and b["holding_start"] <= a["holding_end"]
                )
            ):
                edges.extend(((i, j), (j, i)))
    groups = []
    if n:
        coords = np.asarray(edges, dtype=int)
        graph = coo_matrix(
            (np.ones(len(edges), dtype=np.int8), (coords[:, 0], coords[:, 1])), shape=(n, n)
        ).tocsr()
        _, components = connected_components(graph, directed=False)
        for component in sorted(
            set(components),
            key=lambda c: min(rows[i]["target_nav_date"] for i in range(n) if components[i] == c),
        ):
            groups.append([i for i in range(n) if components[i] == component])
    folds, failures = [], []
    if len(groups) <= n_splits:
        failures.append("insufficient_independent_groups")
    else:
        for fold, (train_groups, validation_groups) in enumerate(
            TimeSeriesSplit(n_splits=n_splits).split(groups), 1
        ):
            validation = [i for g in validation_groups for i in groups[g]]
            candidates = [i for g in train_groups for i in groups[g]]
            cutoff = min(_instant(rows[i]["information_cutoff"]) for i in validation)
            first_holding = min(rows[i]["holding_start"] for i in validation)
            train = [
                i
                for i in candidates
                if _instant(rows[i]["label_available_at"]) < cutoff
                and rows[i]["holding_end"] < first_holding
            ]
            purged = [i for i in candidates if i not in train]
            if len(train) < min_train_samples:
                failures.append(f"fold_{fold}_insufficient_training_samples")
            if len({rows[i]["label"] for i in train}) < 2:
                failures.append(f"fold_{fold}_insufficient_training_classes")
            folds.append(
                dict(
                    fold=fold,
                    usable=len(train) >= min_train_samples
                    and len({rows[i]["label"] for i in train}) >= 2,
                    train_indices=train,
                    validation_indices=validation,
                    purged_indices=purged,
                    validation_cutoff=cutoff.isoformat(),
                    validation_holding_start=first_holding,
                )
            )
    split = dict(groups=groups, folds=folds, n_splits=n_splits, min_train_samples=min_train_samples)
    return dict(
        status="insufficient_data" if failures else "ready",
        reasons=failures,
        input_sha256=source_hash,
        split_sha256=_hash(split),
        samples=rows,
        excluded=excluded,
        groups=groups,
        folds=folds,
        counts=dict(Counter(x["category"] for x in excluded)),
    )
