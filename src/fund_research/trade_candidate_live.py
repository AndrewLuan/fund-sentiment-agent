"""从当前 Ledger 已认证研究运行生成只读的暂定候选计划。

plan_live_candidate 按周期锁、账本锁顺序读取最新尝试和案例归档链，核对当前账户
案例与冻结事件、来源文件及方法身份；锁外调用 trade_candidate_selection，返回前
重新执行同样的验证。任何变化回退基线。输出绑定事件和实际核验时刻；本模块不写
账本、不训练模型、不修改策略，后续消费者需再次确认结果仍为最新。
"""

import hashlib
import json
from pathlib import Path

from . import trade_candidate_selection, trade_learning, trade_research
from .paper import _instant
from .trade_case_archive import _content_hash, _validated_events
from .trade_cases import build_live_trade_cases


def _selector_hash():
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(trade_candidate_selection.__file__),
        Path(trade_learning.__file__),
    ):
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


_LOADED_SELECTOR_SHA256 = _selector_hash()


def _freeze(live_session, run_id):
    """调用方持有周期锁和 Ledger 锁；构建可重现的一致研究输入。"""
    ledger = live_session.ledger
    now = _instant(live_session.clock())
    runs = trade_research._read_runs(ledger, run_id)
    if not runs:
        raise ValueError("research run unavailable")
    run = runs[-1]
    if run["status"] != "completed":
        raise ValueError("latest research attempt is not completed")
    if (
        _instant(run["generated_at"]) > _instant(run["recorded_at"])
        or _instant(run["recorded_at"]) > now
    ):
        raise ValueError("research attempt time invalid")
    method = run["identity"]["method_sha256"]
    if method != trade_research._LOADED_METHOD_SHA256 or trade_research._method_hash() != method:
        raise ValueError("research method unavailable")
    if _selector_hash() != _LOADED_SELECTOR_SHA256:
        raise ValueError("selector source changed")
    events, latest = _validated_events(ledger)
    if any(_instant(e["recorded_at"]) > now for e in events):
        raise ValueError("case archive contains future event")
    refs = run["identity"]["case_events"]
    accounts = run["identity"]["protocol"]["account_ids"]
    current = build_live_trade_cases(live_session, accounts)
    current_cases = {(c["account_id"], c["buy_order_id"]): c for c in current["cases"]}
    if len(current_cases) != len(current["cases"]) or len(refs) != len(current_cases):
        raise ValueError("current case identities changed")
    index = {e["event_id"]: e for e in events}
    for ref in refs:
        key = (ref["account_id"], ref["buy_order_id"])
        event = index.get(ref["event_id"])
        if (
            key not in current_cases
            or not event
            or not latest.get(key)
            or latest[key]["event_id"] != ref["event_id"]
            or any(event[k] != ref[k] for k in ("account_id", "buy_order_id", "content_sha256"))
            or _content_hash(current_cases[key]) != ref["content_sha256"]
        ):
            raise ValueError("current case version or source changed")
    manifest = run["result"]["case_input_manifest"]
    ids = manifest["event_ids"]
    if (
        not isinstance(ids, list)
        or len(ids) != len(set(ids))
        or set(ids) != {r["event_id"] for r in refs}
    ):
        raise ValueError("case input manifest identity mismatch")
    ordered = [index[key] for key in ids]
    if any(_instant(event["recorded_at"]) > _instant(run["generated_at"]) for event in ordered):
        raise ValueError("case event was recorded after evaluation began")
    case_output = dict(
        generated_at=manifest["generated_at"], cases=[event["case"] for event in ordered]
    )
    if (
        _instant(manifest["generated_at"]) > _instant(run["generated_at"])
        or trade_research._digest(case_output) != manifest["input_sha256"]
        or run["result"].get("input_sha256") != manifest["input_sha256"]
    ):
        raise ValueError("case input manifest mismatch")
    return run, ordered, case_output, now


def plan_live_candidate(live_session, run_id, policy):
    """对最新完成的可信开发运行给出只读计划；变化时回退基线。"""
    # 固定策略内容，避免锁外计算期间由调用方并发修改。
    policy = json.loads(trade_research._canonical(policy))
    trade_candidate_selection.plan_candidate({}, policy, {}, [])
    fallback = dict(
        evaluation_mode="development_only",
        status="provisional",
        selected="baseline",
        run_id=run_id,
        research_event_id=None,
        research_attempt=None,
        reasons=[],
        candidates={},
    )
    try:
        with live_session.lock:
            with live_session.ledger.lock:
                run, events, case_output, _ = _freeze(live_session, run_id)
        plan = trade_candidate_selection.plan_candidate(run, policy, case_output, events)
        with live_session.lock:
            with live_session.ledger.lock:
                current, current_events, current_input, checked_at = _freeze(live_session, run_id)
                if (
                    current["event_id"] != run["event_id"]
                    or current["attempt"] != run["attempt"]
                    or current["result_sha256"] != run["result_sha256"]
                    or trade_research._digest(current_input) != trade_research._digest(case_output)
                    or [e["event_id"] for e in current_events] != [e["event_id"] for e in events]
                ):
                    raise ValueError("research input or attempt changed during selection")
                plan.update(
                    research_event_id=run["event_id"],
                    research_attempt=run["attempt"],
                    checked_at=checked_at.isoformat(),
                    selector_sha256=_LOADED_SELECTOR_SHA256,
                )
                return plan
    except Exception as exc:
        fallback["reasons"].append(f"verification_failed: {type(exc).__name__}: {exc}")
        return fallback
