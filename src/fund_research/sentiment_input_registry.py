"""冻结逐基金预测前的舆情输入及本地持久化时点。

freeze_sentiment_inputs 复用已登记周期、Ledger、PaperStore 写事务和内容寻址文件。
它保存方法、指定证据、关联检索记录、可选舆情快照及其标注/方法原文；不同证据 ID
即使文本相同也分别保存。可选原始附件由调用方声明种类及字节；来源真实性未知。
事件、回执、证明及证明持久化观察分开追加；completion.observed_at 是证明同步上界。
completion 写后单独记录同步观察，未留该观察的历史包保留原身份并标记未知；
已存在 completion 但缺写后观察时不补造证明，保留预测时序未知。
同一 ledger 文件锁与 paper 写事务限制参与者并发。
未完成登记仅在截止前且对应预测、sentiment 建议和订单均不存在时恢复；已有完整证明
可幂等读取，历史预测无法事后取得证明。read_sentiment_inputs 复核文件、账本依赖、
周期和账户路径身份。该模块不创建预测、建议或订单；预测是否使用输入仍是调用方声明。
本模块不核验输入包与预测的先后关联；时间相等时严格先后也保持未知。
跨 JSONL/SQLite 不构成单事务；目录和祖先由调用方控制，绕锁的写入不在认证范围内。
"""

import hashlib
import json
import os
import re
import stat
import uuid
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

from . import forward_cycle_registry as cycles
from . import paired_portfolio_protocol as directories
from . import trusted_model_bytes
from .models import Evidence, Forecast, ForecastInput, Method, SearchRun, method_content_id
from .paper import AdviceIntent, _instant
from .partial_nav_capture import _MonotoneLedger
from .settlement_input_registry import _sync_artifact

_EVENTS = "sentiment_input_events"
_RECEIPTS = "sentiment_input_receipts"
_PROOFS = "sentiment_input_proofs"
_COMPLETIONS = "sentiment_input_completions"
_COMPLETION_OBSERVATIONS = "sentiment_input_completion_observations"
_ARTIFACTS = "sentiment-input-artifacts"
_HEX = re.compile(r"[a-f0-9]{64}\Z")


def _json(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def _sync(ledger, check):
    """持锁同步完整行和祖先目录。"""
    for name in (_EVENTS, _RECEIPTS, _PROOFS, _COMPLETIONS, _COMPLETION_OBSERVATIONS):
        path = ledger.root / f"{name}.jsonl"
        try:
            original = os.lstat(path)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(original.st_mode):
            raise ValueError("regular input registry file required")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            before = os.fstat(fd)
            os.fsync(fd)
            if before.st_size:
                os.lseek(fd, -1, os.SEEK_END)
                if os.read(fd, 1) != b"\n":
                    raise ValueError("incomplete input registry line")
            after, current = os.fstat(fd), os.lstat(path)
            if (
                not cycles._file_identity(original)
                == cycles._file_identity(before)
                == cycles._file_identity(after)
                == cycles._file_identity(current)
            ):
                raise ValueError("input registry file changed")
        finally:
            os.close(fd)
    directories._sync_ledger_directory(ledger)
    check()


def _records(ledger, name, key):
    rows = ledger._read(name)
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(key), str) or row[key] in result:
            raise ValueError(f"invalid or duplicate {name} identity")
        result[row[key]] = row
    return result


def _registry(ledger, now):
    """验证登记链及不可重复身份；返回事件与对应终态。"""
    events = _records(ledger, _EVENTS, "event_id")
    receipts = _records(ledger, _RECEIPTS, "event_id")
    proofs = _records(ledger, _PROOFS, "event_id")
    completions = _records(ledger, _COMPLETIONS, "event_id")
    observations = _records(ledger, _COMPLETION_OBSERVATIONS, "event_id")
    keys, bundles = set(), set()
    for event_id, event in events.items():
        if set(event) != {
            "event_id",
            "bundle_id",
            "cycle_id",
            "fund_code",
            "method_id",
            "target_nav_date",
            "information_cutoff",
            "guard",
            "recorded_at",
            "event_sha256",
        }:
            raise ValueError("invalid input event")
        uuid.UUID(event_id)
        key = (event["cycle_id"], event["fund_code"], event["method_id"])
        if (
            key in keys
            or event["bundle_id"] in bundles
            or _HEX.fullmatch(event["bundle_id"]) is None
            or event["event_sha256"]
            != directories._digest({k: v for k, v in event.items() if k != "event_sha256"})
            or _instant(event["recorded_at"]) > now
        ):
            raise ValueError("invalid or duplicate input event")
        keys.add(key)
        bundles.add(event["bundle_id"])
        receipt = receipts.get(event_id)
        proof = proofs.get(event_id)
        completion = completions.get(event_id)
        if receipt is not None:
            if (
                set(receipt) != {"event_id", "event_sha256", "observed_at", "receipt_sha256"}
                or receipt["event_sha256"] != event["event_sha256"]
                or receipt["receipt_sha256"]
                != directories._digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
                or not _instant(event["recorded_at"]) <= _instant(receipt["observed_at"]) <= now
            ):
                raise ValueError("invalid input receipt")
        if proof is not None:
            if (
                receipt is None
                or set(proof) != {"event_id", "receipt_sha256", "completed_at", "proof_sha256"}
                or proof["receipt_sha256"] != receipt["receipt_sha256"]
                or proof["proof_sha256"]
                != directories._digest({k: v for k, v in proof.items() if k != "proof_sha256"})
                or not _instant(receipt["observed_at"])
                <= _instant(proof["completed_at"])
                <= min(now, _instant(event["information_cutoff"]))
            ):
                raise ValueError("invalid input proof")
        if completion is not None:
            if (
                proof is None
                or set(completion)
                != {"event_id", "proof_sha256", "observed_at", "completion_sha256"}
                or completion["proof_sha256"] != proof["proof_sha256"]
                or completion["completion_sha256"]
                != directories._digest(
                    {k: v for k, v in completion.items() if k != "completion_sha256"}
                )
                or not _instant(proof["completed_at"])
                <= _instant(completion["observed_at"])
                <= min(now, _instant(event["information_cutoff"]))
            ):
                raise ValueError("invalid input completion")
        observation = observations.get(event_id)
        if observation is not None and (
            completion is None
            or set(observation)
            != {"event_id", "completion_sha256", "observed_at", "observation_sha256"}
            or observation["completion_sha256"] != completion["completion_sha256"]
            or observation["observation_sha256"]
            != directories._digest(
                {k: v for k, v in observation.items() if k != "observation_sha256"}
            )
            or not _instant(completion["observed_at"])
            <= _instant(observation["observed_at"])
            <= min(now, _instant(event["information_cutoff"]))
        ):
            raise ValueError("invalid input completion observation")
    if set(receipts) - set(events) or set(proofs) - set(events) or set(completions) - set(events):
        raise ValueError("orphan input proof or receipt")
    if set(observations) - set(completions):
        raise ValueError("orphan input completion observation")
    return events, receipts, proofs, completions, observations


def _guard(paper, cycle):
    path = Path(paper.path).absolute()
    info = os.lstat(path)
    guard = cycle["event"]["guard"]
    if (
        not stat.S_ISREG(info.st_mode)
        or path.resolve(strict=True) != path
        or guard["paper_path"] != str(path)
        or (info.st_dev, info.st_ino) != (guard["paper_dev"], guard["paper_ino"])
        or "sentiment" not in guard["account_ids"]
    ):
        raise ValueError("cycle paper guard mismatch")
    return guard


def _before(ledger, paper, db, fund, target, baseline_method, *, allow_missing_decision_id=None):
    """只排除该舆情方法预测及 sentiment 账户行为，允许频率基线。"""
    from .sentiment_missing_decision import assert_no_competing_decision

    assert_no_competing_decision(ledger, fund, target, allowed_id=allow_missing_decision_id)
    for row in ledger._read("predictions"):
        prediction = Forecast.model_validate(row)
        if (
            prediction.mode == "forward"
            and prediction.fund_code == fund
            and prediction.target_nav_date.isoformat() == target
            and prediction.method_id != baseline_method
        ):
            raise ValueError("sentiment forecast already exists")
    state = paper._load(db, "sentiment")
    if state.get("account_id") != "sentiment":
        raise ValueError("sentiment account identity mismatch")
    for advice in state.get("advices", []):
        intent = AdviceIntent.model_validate(advice["intent"])
        if intent.fund_code == fund and intent.execution_date.isoformat() == target:
            raise ValueError("sentiment advice already exists")
    orders = state["orders"]
    if not isinstance(orders, list):
        raise ValueError("paper order identity unavailable")
    order_by_id = {}
    for order in orders:
        if (
            not isinstance(order, dict)
            or not isinstance(order.get("fund_code"), str)
            or re.fullmatch(r"[0-9]{6}", order["fund_code"]) is None
            or not isinstance(order.get("execution_date"), str)
            or not isinstance(order.get("order_id"), str)
            or not order["order_id"]
            or order["order_id"] in order_by_id
        ):
            raise ValueError("paper order identity unavailable")
        if date.fromisoformat(order["execution_date"]).isoformat() != order["execution_date"]:
            raise ValueError("paper order identity unavailable")
        order_by_id[order["order_id"]] = order
    requests = db.execute(
        "SELECT request, payload, order_id FROM requests WHERE account=?", ("sentiment",)
    ).fetchall()
    linked = set()
    fields = ("fund_code", "side", "execution_date", "rules", "prediction_id")
    for request_id, raw_payload, order_id in requests:
        if (
            not isinstance(request_id, str)
            or not request_id
            or not isinstance(order_id, str)
            or order_id not in order_by_id
            or order_id in linked
        ):
            raise ValueError("paper request and order identity mismatch")
        payload = json.loads(raw_payload)
        order = order_by_id[order_id]
        if (
            not isinstance(payload, dict)
            or set(payload) != set(fields) | {"amount", "units"}
            or any(payload[field] != order.get(field) for field in fields)
            or (
                order.get("side") == "buy"
                and (payload["amount"] != order.get("amount") or payload["units"] is not None)
            )
            or (
                order.get("side") == "sell"
                and (payload["units"] != order.get("units") or payload["amount"] is not None)
            )
            or order.get("side") not in ("buy", "sell")
        ):
            raise ValueError("paper request and order payload mismatch")
        linked.add(order_id)
    if linked != set(order_by_id):
        raise ValueError("paper request and order identity mismatch")
    for order in orders:
        if order["fund_code"] == fund and order["execution_date"] == target:
            raise ValueError("sentiment order already exists")


def _material(ledger, cycle, fund, method_id, evidence_ids, snapshot_ids, cutoff, now):
    methods = _records(ledger, "methods", "method_id")
    evidence = _records(ledger, "evidence", "evidence_id")
    searches = _records(ledger, "search_runs", "search_run_id")
    annotations = _records(ledger, "annotations", "annotation_id")
    snapshots = _records(ledger, "sentiment_snapshots", "snapshot_id")
    if method_id not in methods:
        raise ValueError("sentiment method unavailable")
    primary = Method.model_validate(methods[method_id])
    if primary.name == "pooled_recent_up_frequency":
        raise ValueError("sentiment method required")
    selected_evidence, selected_search = [], {}
    search_method_starts = {}
    for identity in evidence_ids:
        if identity not in evidence:
            raise ValueError("evidence unavailable")
        source = Evidence.model_validate(evidence[identity])
        if source.related_funds and fund not in source.related_funds:
            raise ValueError("evidence fund mismatch")
        if _instant(source.recorded_at) < _instant(source.observed_at):
            raise ValueError("evidence recorded before observation")
        if max(_instant(source.observed_at), _instant(source.recorded_at)) > min(now, cutoff):
            raise ValueError("evidence after information cutoff")
        if source.search_run_id is not None:
            run_id = str(source.search_run_id)
            if run_id not in searches:
                raise ValueError("search run unavailable")
            run = SearchRun.model_validate(searches[run_id])
            if (
                source.search_result_index >= len(run.results)
                or source.url != run.results[source.search_result_index].url
                or source.query != run.query
                or source.observed_at < run.completed_at
                or _instant(run.recorded_at) > _instant(source.recorded_at)
                or _instant(run.recorded_at) > min(now, cutoff)
            ):
                raise ValueError("search run identity or time mismatch")
            if run.method_id is not None:
                when = _instant(run.started_at)
                search_method_starts[run.method_id] = min(
                    search_method_starts.get(run.method_id, when), when
                )
            selected_search[run_id] = searches[run_id]
        selected_evidence.append(evidence[identity])
    selected_snapshots, selected_annotations, method_ids = [], {}, {method_id}
    method_ids.update(search_method_starts)
    for identity in snapshot_ids:
        if identity not in snapshots:
            raise ValueError("sentiment snapshot unavailable")
        saved = ledger.sentiment_snapshot(identity)
        manifest = saved["result"]["manifest"]
        if (
            manifest["fund_code"] != fund
            or manifest["base_nav_date"] != cycle["context"]["base_nav_date"]
            or _instant(saved["recorded_at"]) > min(now, cutoff)
            or not set(manifest["evidence_ids"]).issubset(evidence_ids)
        ):
            raise ValueError("sentiment snapshot identity or time mismatch")
        for annotation_id in manifest["annotation_ids"]:
            if annotation_id not in annotations:
                raise ValueError("annotation unavailable")
            selected_annotations[annotation_id] = annotations[annotation_id]
        method_ids.update((manifest["annotation_method_id"], manifest["feature_method_id"]))
        selected_snapshots.append(saved)
    selected_methods = []
    for identity in sorted(method_ids):
        if identity not in methods:
            raise ValueError("dependency method unavailable")
        method = Method.model_validate(methods[identity])
        definition = method.model_dump(include={"name", "hypothesis", "files", "parent_method_id"})
        if method_content_id(**definition) != identity or _instant(method.recorded_at) > min(
            now, cutoff
        ):
            raise ValueError("method identity or information cutoff mismatch")
        if (
            identity in search_method_starts
            and _instant(method.recorded_at) > search_method_starts[identity]
        ):
            raise ValueError("search method recorded after search start")
        selected_methods.append(methods[identity])
    if snapshot_ids:
        ctx = cycle["context"]
        request = ForecastInput(
            fund_code=fund,
            base_nav_date=ctx["base_nav_date"],
            target_nav_date=ctx["target_nav_date"],
            information_cutoff=cutoff,
            deadline=ctx["deadline"],
            p_up=0.5,
            method_id=method_id,
            evidence_ids=evidence_ids,
            sentiment_snapshot_ids=snapshot_ids,
            data_snapshot_sha256=ctx["snapshot_sha256"],
            rationale="input validation",
        )
        ledger._validate_forecast_sentiment(
            request,
            evidence={k: Evidence.model_validate(v) for k, v in evidence.items()},
            methods={k: Method.model_validate(v) for k, v in methods.items()},
            now=now,
        )
    return {
        "methods": selected_methods,
        "evidence": selected_evidence,
        "search_runs": list(selected_search.values()),
        "snapshots": selected_snapshots,
        "annotations": list(selected_annotations.values()),
    }


def _read_artifact(root, digest):
    return _sync_artifact(SimpleNamespace(root=root), digest)


def _artifact_root(ledger, *, create):
    root = ledger.root / _ARTIFACTS
    if create:
        root.mkdir(exist_ok=True)
    if not stat.S_ISDIR(os.lstat(root).st_mode):
        raise ValueError("input artifact directory must be a real directory")
    return SimpleNamespace(root=root)


def read_sentiment_inputs(ledger, paper, bundle_id):
    """读取已完成输入包并重新核对当前依赖；不添加历史记录。"""
    if not isinstance(bundle_id, str) or _HEX.fullmatch(bundle_id) is None:
        raise ValueError("invalid bundle identity")
    ledger = _MonotoneLedger(ledger)
    with ledger.lock, directories._pinned_root(ledger) as check:
        _sync(ledger, check)
        now = _instant(ledger.clock())
        events, receipts, proofs, completions, observations = _registry(ledger, now)
        matches = [x for x in events.values() if x["bundle_id"] == bundle_id]
        if len(matches) != 1 or matches[0]["event_id"] not in completions:
            raise ValueError("input proof unavailable")
        event = matches[0]
        cycle = cycles.read_cycle(ledger, event["cycle_id"])
        cycle_order = cycles.cycle_order_authentication(cycle, event["recorded_at"])
        if _guard(paper, cycle) != event["guard"]:
            raise ValueError("cycle guard changed")
        artifacts = _artifact_root(ledger, create=False)
        with directories._pinned_root(artifacts) as check_artifacts:
            bundle = json.loads(_read_artifact(artifacts.root, bundle_id))
            raw_artifacts = [
                {**item, "bytes": _read_artifact(artifacts.root, item["sha256"])}
                for item in bundle["raw_artifacts"]
            ]
            directories._sync_ledger_directory(artifacts)
            context = bundle["context"]
            if (
                context["cycle_id"] != event["cycle_id"]
                or context["fund_code"] != event["fund_code"]
                or context["method_id"] != event["method_id"]
                or context["target_nav_date"] != event["target_nav_date"]
                or context["target_nav_date"] != cycle["context"]["target_nav_date"]
                or context["information_cutoff"] != event["information_cutoff"]
            ):
                raise ValueError("input bundle identity mismatch")
            current = _material(
                ledger,
                cycle,
                context["fund_code"],
                context["method_id"],
                context["evidence_ids"],
                context["sentiment_snapshot_ids"],
                _instant(context["information_cutoff"]),
                now,
            )
            if current != bundle["material"]:
                raise ValueError("input dependency changed")
            if _guard(paper, cycle) != event["guard"]:
                raise ValueError("cycle guard changed")
            check_artifacts()
            check()
            ledger.clock()
            return dict(
                event=event,
                receipt=receipts[event["event_id"]],
                proof=proofs[event["event_id"]],
                completion=completions[event["event_id"]],
                completion_observation=observations.get(event["event_id"]),
                completion_persistence_status=(
                    "within_cutoff" if event["event_id"] in observations else "unknown"
                ),
                bundle=bundle,
                raw_artifacts=raw_artifacts,
                source_authentication="unknown",
                inference_authentication="caller_declared",
                prediction_order_authentication="unknown",
                cycle_order_authentication=cycle_order,
            )


def freeze_sentiment_inputs(
    ledger,
    paper,
    *,
    cycle_id,
    fund_code,
    method_id,
    evidence_ids,
    sentiment_snapshot_ids=(),
    information_cutoff,
    raw_artifacts=(),
):
    """事前冻结单基金输入；重复冻结复用完整证明，失败保留原记录。"""
    if not isinstance(information_cutoff, (str, datetime)):
        raise ValueError("invalid information cutoff")
    cutoff = _instant(information_cutoff)
    for values in (evidence_ids, sentiment_snapshot_ids):
        if (
            not isinstance(values, (list, tuple))
            or any(not isinstance(x, str) or not x for x in values)
            or len(values) != len(set(values))
        ):
            raise ValueError("unique input identities required")
    if not evidence_ids or not isinstance(raw_artifacts, (list, tuple)):
        raise ValueError("evidence and artifact list required")
    if (
        not isinstance(fund_code, str)
        or re.fullmatch(r"[0-9]{6}", fund_code) is None
        or not isinstance(method_id, str)
        or not method_id
    ):
        raise ValueError("invalid fund or method identity")
    raw = []
    for item in raw_artifacts:
        if (
            not isinstance(item, dict)
            or set(item) != {"evidence_id", "kind", "bytes"}
            or item["evidence_id"] not in evidence_ids
            or item["kind"] not in ("raw_http", "tool_response", "source_fragment")
            or not isinstance(item["bytes"], bytes)
            or not item["bytes"]
        ):
            raise ValueError("invalid raw artifact declaration")
        raw.append(item)
    ledger = _MonotoneLedger(ledger)
    with ledger.lock, directories._pinned_root(ledger) as check:
        _sync(ledger, check)
        started = _instant(ledger.clock())
        events, receipts, proofs, completions, observations = _registry(ledger, started)
        cycle = cycles.read_cycle(ledger, cycle_id)
        lower_bound = cycles.cycle_proof_lower_bound(cycle)
        guard = _guard(paper, cycle)
        ctx = cycle["context"]
        if (
            fund_code not in ctx["funds"]
            or cutoff > _instant(ctx["deadline"])
            or method_id == ctx["method_id"]
            or _instant(cycle["proof"]["completed_at"]) > min(started, cutoff)
            or (lower_bound is not None and lower_bound > min(started, cutoff))
        ):
            raise ValueError("fund or cutoff outside cycle")
        material = _material(
            ledger,
            cycle,
            fund_code,
            method_id,
            list(evidence_ids),
            list(sentiment_snapshot_ids),
            cutoff,
            started,
        )
        pin = _artifact_root(ledger, create=True)
        root = pin.root
        with directories._pinned_root(pin) as check_artifacts:
            artifacts = [
                {
                    "evidence_id": item["evidence_id"],
                    "kind": item["kind"],
                    "sha256": hashlib.sha256(item["bytes"]).hexdigest(),
                }
                for item in raw
            ]
            bundle = {
                "schema": "sentiment_input_bundle_v1",
                "context": {
                    "cycle_id": cycle_id,
                    "fund_code": fund_code,
                    "method_id": method_id,
                    "target_nav_date": ctx["target_nav_date"],
                    "information_cutoff": cutoff.isoformat(),
                    "evidence_ids": list(evidence_ids),
                    "sentiment_snapshot_ids": list(sentiment_snapshot_ids),
                },
                "material": material,
                "raw_artifacts": artifacts,
                "source_authentication": "unknown",
                "inference_authentication": "caller_declared",
            }
            payload = _json(bundle)
            bundle_id = hashlib.sha256(payload).hexdigest()
            same = [
                x
                for x in events.values()
                if (x["cycle_id"], x["fund_code"], x["method_id"])
                == (cycle_id, fund_code, method_id)
            ]
            if same and same[0]["bundle_id"] != bundle_id:
                raise ValueError("sentiment input identity conflict")
            prior = same[0] if same else None
            if prior and prior["event_id"] in completions:
                verified = read_sentiment_inputs(ledger, paper, bundle_id)
                if verified["completion_persistence_status"] != "within_cutoff":
                    raise ValueError("input completion persistence unknown")
                return dict(verified, created=False)
            if started > cutoff:
                raise ValueError("sentiment input cutoff expired")
            with closing(paper._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                _guard(paper, cycle)
                _before(ledger, paper, db, fund_code, ctx["target_nav_date"], ctx["method_id"])
                for item in raw:
                    if (
                        trusted_model_bytes.put_bytes(root, item["bytes"])
                        != hashlib.sha256(item["bytes"]).hexdigest()
                    ):
                        raise ValueError("raw artifact digest mismatch")
                if trusted_model_bytes.put_bytes(root, payload) != bundle_id:
                    raise ValueError("bundle digest mismatch")
                directories._sync_ledger_directory(pin)
                check_artifacts()
                recorded = _instant(ledger.clock())
                if recorded > cutoff:
                    raise ValueError("sentiment input cutoff expired")
                if prior is None:
                    event = dict(
                        event_id=uuid.uuid4().hex,
                        bundle_id=bundle_id,
                        cycle_id=cycle_id,
                        fund_code=fund_code,
                        method_id=method_id,
                        target_nav_date=ctx["target_nav_date"],
                        information_cutoff=cutoff.isoformat(),
                        guard=guard,
                        recorded_at=recorded.isoformat(),
                    )
                    event["event_sha256"] = directories._digest(event)
                    ledger._append(_EVENTS, event)
                else:
                    event = prior
                _sync(ledger, check)
                _before(ledger, paper, db, fund_code, ctx["target_nav_date"], ctx["method_id"])
                observed = _instant(ledger.clock())
                if observed > cutoff:
                    raise ValueError("sentiment input cutoff expired")
                receipt = receipts.get(event["event_id"])
                if receipt is None:
                    receipt = dict(
                        event_id=event["event_id"],
                        event_sha256=event["event_sha256"],
                        observed_at=observed.isoformat(),
                    )
                    receipt["receipt_sha256"] = directories._digest(receipt)
                    ledger._append(_RECEIPTS, receipt)
                    _sync(ledger, check)
                finished = _instant(ledger.clock())
                if finished > cutoff:
                    raise ValueError("sentiment input cutoff expired")
                proof = proofs.get(event["event_id"])
                if proof is None:
                    proof = dict(
                        event_id=event["event_id"],
                        receipt_sha256=receipt["receipt_sha256"],
                        completed_at=finished.isoformat(),
                    )
                    proof["proof_sha256"] = directories._digest(proof)
                    ledger._append(_PROOFS, proof)
                    _sync(ledger, check)
                proof_observed = _instant(ledger.clock())
                if proof_observed > cutoff:
                    raise ValueError("sentiment input cutoff expired")
                completion = dict(
                    event_id=event["event_id"],
                    proof_sha256=proof["proof_sha256"],
                    observed_at=proof_observed.isoformat(),
                )
                completion["completion_sha256"] = directories._digest(completion)
                ledger._append(_COMPLETIONS, completion)
                _sync(ledger, check)
                _before(ledger, paper, db, fund_code, ctx["target_nav_date"], ctx["method_id"])
                completion_observed = _instant(ledger.clock())
                if completion_observed > cutoff:
                    raise ValueError("input completion persistence unknown after cutoff")
                observation = dict(
                    event_id=event["event_id"],
                    completion_sha256=completion["completion_sha256"],
                    observed_at=completion_observed.isoformat(),
                )
                observation["observation_sha256"] = directories._digest(observation)
                ledger._append(_COMPLETION_OBSERVATIONS, observation)
                _sync(ledger, check)
                _before(ledger, paper, db, fund_code, ctx["target_nav_date"], ctx["method_id"])
                verified = read_sentiment_inputs(ledger, paper, bundle_id)
                if _guard(paper, cycle) != guard:
                    raise ValueError("cycle guard changed")
                check_artifacts()
                db.commit()
                return dict(verified, created=prior is None)
