# 功能概述：逐基金采集归一净值并独立持久化，为未来部分刷新提供可追溯输入。
# 主要职责：capture_partial_nav 对每只基金调用注入的 fetcher 一次，核验其返回的基金、
# 来源与观察时刻，将 CSV 放入稳定内容目录，将 JSON 检查点放入独立批次目录，再交接。
# 代码库关系：复用 validate_history、trusted_model_bytes、目录同步和 handoff_snapshots；
# 暂未接入 live.py，调用方提供已初始化的 Ledger、受控目录、基金名单及来源声明。
# 输入输出与副作用：返回仅包含版本登记成功基金的 DataFrame、逐基金结果和清单路径；
# .bin 文件按 SHA256 命名；共享快照为 UTF-8 CSV，批次目录为 JSON，不修改 latest。
# 快照写入失败记为逐基金失败；检查点或清单持久化失败终止并保留已有证据。
# observed_at 来自 fetcher 声明并核对请求时段，不认证上游来源或原始 HTTP；时间倒退拒绝。
# 所有目录和祖先由调用方控制；失败不会触发额外采集、预测、订单或外部 LLM。

import json
import uuid
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from . import paired_portfolio_protocol as directories
from . import trusted_model_bytes
from .ledger import validate_history
from .market import NAV_COLUMNS, _validate_fund_code
from .paper import _instant
from .versioned_nav_handoff import handoff_snapshots


class _ClockMovedBackwards(ValueError):
    """本机时钟顺序异常时拒绝整个批次。"""


class _MonotoneLedger:
    """复用账本接口并检查本批读取的每一个时钟值。"""

    def __init__(self, ledger):
        self.ledger = ledger
        self.last = None
        self.failed = False

    def __getattr__(self, name):
        return getattr(self.ledger, name)

    def clock(self):
        if self.failed:
            raise _ClockMovedBackwards("clock moved backwards during batch")
        now = _instant(self.ledger.clock())
        if self.last is not None and now < self.last:
            self.failed = True
            raise _ClockMovedBackwards("clock moved backwards during batch")
        self.last = now
        return now


def capture_partial_nav(ledger, directory, fund_codes, fetcher, *, source, parameters=None):
    """采集一次并持久化；source/parameters 描述本次调用方实际使用的采集器。"""
    root = Path(directory).absolute()
    if not root.is_dir():
        raise ValueError("existing capture directory required")
    if not isinstance(fund_codes, (list, tuple)) or not fund_codes:
        raise ValueError("nonempty fund list required")
    for code in fund_codes:
        _validate_fund_code(code)
    if len(set(fund_codes)) != len(fund_codes):
        raise ValueError("duplicate fund")
    if not callable(fetcher) or not isinstance(source, str) or not source.strip():
        raise ValueError("fetcher and source declaration required")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError("parameters must be an object")
    parameters = json.loads(json.dumps(parameters, allow_nan=False))
    ledger = _MonotoneLedger(ledger)
    batch_id = uuid.uuid4().hex
    snapshots = root / "snapshots"
    snapshots.mkdir(exist_ok=True)
    batch = root / batch_id
    batch.mkdir()
    pin = SimpleNamespace(root=batch)
    snapshot_pin = SimpleNamespace(root=snapshots)
    root_pin = SimpleNamespace(root=root)
    directories._sync_ledger_directory(pin)
    results, declarations, accepted = [], [], {}
    batch_started = _instant(ledger.clock())
    last_finished = batch_started

    def checkpoint(kind, value):
        payload = json.dumps(
            {"schema": "partial_nav_capture_v1", "batch_id": batch_id, "kind": kind, **value},
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = trusted_model_bytes.put_bytes(batch, payload)
        directories._sync_ledger_directory(pin)
        return {"path": str(batch / f"{digest}.bin"), "sha256": digest}

    with (
        directories._pinned_root(root_pin) as check_root,
        directories._pinned_root(pin) as check_batch,
        directories._pinned_root(snapshot_pin) as check_snapshots,
    ):
        checkpoint(
            "batch_started",
            {
                "started_at": batch_started.isoformat(),
                "fund_codes": fund_codes,
                "source": source,
                "parameters": parameters,
            },
        )
        for code in fund_codes:
            start = _instant(ledger.clock())
            if start < last_finished:
                raise ValueError("clock moved backwards before fetch")
            stage = "fetch"
            finish = None
            try:
                frame = fetcher(code)
                finish = _instant(ledger.clock())
                if finish < start:
                    raise _ClockMovedBackwards("clock moved backwards during fetch")
                stage = "validate"
                if (
                    not isinstance(frame, pd.DataFrame)
                    or frame.empty
                    or not frame.columns.is_unique
                ):
                    raise ValueError("nonempty NAV dataframe with unique columns required")
                history = validate_history(frame, finish)
                if set(history.fund_code) != {code}:
                    raise ValueError("snapshot fund mismatch")
                if len(set(history.source)) != 1:
                    raise ValueError("one snapshot source required")
                observed_values = {_instant(value) for value in history.observed_at}
                if len(observed_values) != 1:
                    raise ValueError("one snapshot observation time required")
                observed = next(iter(observed_values))
                if not start <= observed <= finish:
                    raise ValueError("snapshot observation outside fetch interval")
                stage = "snapshot"
                payload = history.loc[:, NAV_COLUMNS].to_csv(index=False).encode("utf-8")
                check_batch()
                check_root()
                check_snapshots()
                digest = trusted_model_bytes.put_bytes(snapshots, payload)
                directories._sync_ledger_directory(snapshot_pin)
                check_batch()
                check_root()
                check_snapshots()
                snapshot_path = snapshots / f"{digest}.bin"
                if sha256(payload).hexdigest() != digest:
                    raise ValueError("snapshot digest mismatch")
                declaration = dict(
                    fund_code=code,
                    path=str(snapshot_path),
                    sha256=digest,
                    observed_at=observed.isoformat(),
                    source=history.source.iloc[0],
                )
                item = dict(
                    fund_code=code,
                    status="captured",
                    started_at=start.isoformat(),
                    completed_at=finish.isoformat(),
                    snapshot=declaration,
                    source_authentication="unknown",
                    observation_time_authentication="caller_declared",
                )
                accepted[code] = history.loc[:, NAV_COLUMNS]
            except _ClockMovedBackwards:
                raise
            except Exception as exc:
                failed = _instant(ledger.clock())
                if failed < start or (finish is not None and failed < finish):
                    raise ValueError("clock moved backwards while recording failure") from exc
                failure = dict(
                    stage=stage,
                    reason=f"{type(exc).__name__}: {exc}",
                    started_at=start.isoformat(),
                    completed_at=failed.isoformat(),
                    source=source,
                    parameters=parameters,
                )
                declaration = dict(fund_code=code, failure=failure)
                item = dict(fund_code=code, status="failed", failure=failure)
            last_finished = failed if item["status"] == "failed" else finish
            # 持久化失败时直接停止，避免把无法留存的结果交给版本账本。
            item["checkpoint"] = checkpoint("fund_attempt", {"result": item})
            results.append(item)
            declarations.append(declaration)
        check_batch()
        handoff = handoff_snapshots(
            ledger, declarations, allowed_funds=list(fund_codes), cutoff=None
        )
        by_fund = {row["fund_code"]: row for row in handoff["results"]}
        usable = []
        for item in results:
            outcome = by_fund[item["fund_code"]]
            item["handoff"] = outcome
            item["usable_for_settlement"] = (
                item["status"] == "captured" and outcome["status"] == "recorded"
            )
            if item["usable_for_settlement"]:
                usable.append(accepted[item["fund_code"]])
        time_bounds = [last_finished]
        for outcome in handoff["results"]:
            for key in ("observed_at", "snapshot_completed_at", "event_completed_at"):
                if outcome.get(key) is not None:
                    time_bounds.append(_instant(outcome[key]))
            failure = outcome.get("failure") or {}
            if failure.get("completed_at") is not None:
                time_bounds.append(_instant(failure["completed_at"]))
            abort = (outcome.get("recovery") or {}).get("abort") or {}
            if abort.get("recovery_observed_at") is not None:
                time_bounds.append(_instant(abort["recovery_observed_at"]))
        completed = _instant(ledger.clock())
        if completed < max(time_bounds):
            raise ValueError("clock moved backwards during batch")
        manifest = checkpoint(
            "batch_result",
            {
                "started_at": batch_started.isoformat(),
                "assembled_at": completed.isoformat(),
                "source": source,
                "parameters": parameters,
                "results": results,
                "handoff": handoff,
            },
        )
        check_batch()
        check_root()
        check_snapshots()
    history = pd.concat(usable, ignore_index=True) if usable else pd.DataFrame(columns=NAV_COLUMNS)
    return {
        "batch_id": batch_id,
        "batch_directory": str(batch),
        "manifest": manifest,
        "results": results,
        "history": history,
    }
