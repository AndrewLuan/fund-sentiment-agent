"""对已核验开发研究运行执行临时内存拟合。

fit_live_candidate 在周期锁和 Ledger 锁下复用 trade_candidate_live 的冻结核验与
trade_candidate_selection，锁外调用 trade_candidate_fit；随后再次持锁核验同一
研究、案例、来源、选择、源码与时钟。异常或状态变化返回基线且不暴露模型。
本模块不写文件、不序列化模型、不创建订单或推广策略。调用方在后续使用前须
再次核验研究与来源状态，返回时的校验只对应当时的观测。
"""

import hashlib
import json
from pathlib import Path

from . import trade_candidate_fit, trade_candidate_live, trade_candidate_selection, trade_research
from .paper import _instant


def _fit_source_hash():
    digest = hashlib.sha256()
    for module in (trade_candidate_fit, trade_candidate_live, trade_candidate_selection):
        raw = Path(module.__file__).read_bytes()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    raw = Path(__file__).read_bytes()
    digest.update(len(raw).to_bytes(8, "big"))
    digest.update(raw)
    return digest.hexdigest()


_LOADED_FIT_SHA256 = _fit_source_hash()


def fit_live_candidate(live_session, run_id, policy):
    """验证当前候选、锁外拟合并复核；失败时返回不带模型的基线。"""
    fallback = dict(
        status="unavailable", selected="baseline", reasons=[], model=None, manifest=None
    )
    try:
        policy = json.loads(trade_research._canonical(policy))
        with live_session.lock:
            with live_session.ledger.lock:
                started = _instant(live_session.clock())
                method = _fit_source_hash()
                if method != _LOADED_FIT_SHA256:
                    raise ValueError("fit source changed")
                run, events, payload, checked = trade_candidate_live._freeze(live_session, run_id)
                if checked < started:
                    raise ValueError("clock moved backwards")
                plan = trade_candidate_selection.plan_candidate(run, policy, payload, events)
                selected = plan["selected"]
                if selected == "baseline":
                    raise ValueError("no eligible candidate")
                identity = trade_research._digest(
                    dict(run=run, events=events, payload=payload, plan=plan)
                )
                protocol = run["identity"]["protocol"]
        model, manifest = trade_candidate_fit.fit_candidate(
            payload,
            candidate=selected,
            cutoff=checked,
            n_splits=protocol["n_splits"],
            min_train_samples=protocol["min_train_samples"],
        )
        with live_session.lock:
            with live_session.ledger.lock:
                if _fit_source_hash() != method:
                    raise ValueError("fit source changed")
                current, current_events, current_payload, finished = trade_candidate_live._freeze(
                    live_session, run_id
                )
                current_plan = trade_candidate_selection.plan_candidate(
                    current, policy, current_payload, current_events
                )
                current_identity = trade_research._digest(
                    dict(
                        run=current,
                        events=current_events,
                        payload=current_payload,
                        plan=current_plan,
                    )
                )
                if finished < checked or current_identity != identity:
                    raise ValueError("research inputs, selection or clock changed")
                return dict(
                    status="provisional",
                    selected=selected,
                    reasons=[],
                    model=model,
                    manifest=manifest,
                    research_event_id=run["event_id"],
                    research_attempt=run["attempt"],
                    fit_source_sha256=method,
                    started_at=checked.isoformat(),
                    checked_at=finished.isoformat(),
                )
    except Exception as exc:
        fallback["reasons"].append(f"{type(exc).__name__}: {exc}")
        return fallback
