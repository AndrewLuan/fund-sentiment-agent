"""仅从隔离临时目录恢复 V3 合成资格；不访问网络或真实账户。"""

import ast
import hashlib
import json
import socket
import sqlite3
import tempfile
from contextlib import ExitStack, closing, contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from fund_research import fixed_horizon_paired_guard as fixed_guard
from fund_research import fixed_horizon_promotion_evaluator_binding as bindings
from fund_research import main_strategy_atomic_executor as executor
from fund_research import main_strategy_atomic_guard as guard
from fund_research import main_strategy_eligibility_v3 as eligibility
from fund_research import main_strategy_policy_v3 as plans
from fund_research import main_strategy_rolling_action as rolling
from fund_research.live import LiveFund, LiveSession, LiveSettings
from fund_research.paper import _instant

_TIME_KEYS = {
    "recorded_at",
    "observed_at",
    "issued_at",
    "submitted_at",
    "completed_at",
    "generated_at",
    "opened_at",
    "executed_at",
    "confirmed_at",
    "paid_at",
    "released_at",
    "received_at",
}


def _timestamps(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _TIME_KEYS and isinstance(item, str) and "T" in item:
                yield _instant(datetime.fromisoformat(item))
            yield from _timestamps(item)
    elif isinstance(value, list):
        for item in value:
            yield from _timestamps(item)


@contextmanager
def resume_synthetic_checkpoint(manifest_path, *, resume_at):
    """重新打开已存在的临时账本；拒绝缺失证明、源码变化或时钟回拨。"""
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("scope") != "offline_synthetic_only":
        raise ValueError("synthetic checkpoint scope unavailable")
    project = Path(manifest["project_root"]).resolve(strict=True)
    temporary_roots = (Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve())
    if not any(project.is_relative_to(root) for root in temporary_roots):
        raise ValueError("synthetic checkpoint outside temporary directory")
    if manifest_path.parent != project:
        raise ValueError("synthetic checkpoint project mismatch")
    settings = LiveSettings.model_validate(manifest["settings"])
    forward = (project / settings.root).resolve(strict=True)
    if not forward.is_relative_to(project):
        raise ValueError("synthetic forward path outside project")
    paired = Path(manifest["paired_path"]).resolve(strict=True)
    if not forward.is_dir() or not (forward / "paper.sqlite3").is_file():
        raise ValueError("synthetic paper account unavailable")
    if not paired.is_relative_to(forward.resolve(strict=True)):
        raise ValueError("synthetic paired account outside project")
    ledger = forward / "ledger"
    if not ledger.is_dir():
        raise ValueError("synthetic ledger unavailable")
    latest = _instant(datetime.fromisoformat(manifest["clock"]))
    for path in ledger.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            for stamp in _timestamps(json.loads(line)):
                latest = max(latest, stamp)
    for path in forward.rglob("*.sqlite3"):
        if path.is_symlink():
            raise ValueError("synthetic database symlink unavailable")
        with closing(
            sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
        ) as db:
            tables = db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            for (name,) in tables:
                identifier = '"' + name.replace('"', '""') + '"'
                for row in db.execute(f"SELECT * FROM {identifier}"):
                    for value in row:
                        if isinstance(value, str) and value[:1] in "[{":
                            try:
                                parsed = json.loads(value)
                            except json.JSONDecodeError:
                                continue
                            for stamp in _timestamps(parsed):
                                latest = max(latest, stamp)
    requested = _instant(resume_at)
    if requested <= latest:
        raise ValueError("synthetic recovery would move clock backwards")
    clock = [requested]

    def tick():
        clock[0] += timedelta(microseconds=1)
        return clock[0]

    codes = sorted(manifest["funds"])[:2]
    base = date(2026, 5, 18)

    def fetch(fund):
        dates = pd.bdate_range(end=clock[0].date(), periods=25)

        def price(day):
            if day <= base:
                return 1.24 - (len(pd.bdate_range(day, base)) - 1) * 0.01
            return 1.24 + (day - base).days * (0.015 if fund == codes[0] else -0.015)

        return pd.DataFrame(
            dict(
                fund_code=fund,
                nav_date=dates,
                unit_nav=[price(item.date()) for item in dates],
                observed_at=tick().isoformat(),
                source="synthetic",
            )
        )

    session = LiveSession(settings, project, clock=tick, fetcher=fetch)
    session.funds = {
        code: LiveFund.model_validate(item) for code, item in manifest["funds"].items()
    }
    source = plans._source()
    if source != manifest["plan_source"]:
        raise ValueError("synthetic plan source changed")
    with ExitStack() as stack:

        def blocked(*_args, **_kwargs):
            raise AssertionError("synthetic recovery forbids network")

        stack.enter_context(patch.object(socket.socket, "connect", blocked))
        stack.enter_context(patch.object(socket.socket, "connect_ex", blocked))
        parse = ast.parse

        def assume_ready(source, filename="<unknown>", *args, **kwargs):
            tree = parse(source, filename, *args, **kwargs)
            marker = (
                "EXECUTOR_IMPLEMENTATION_READY"
                if filename == "fixed_horizon_paired_executor.py"
                else "EVALUATOR_IMPLEMENTATION_READY"
                if filename == "fixed_horizon_promotion_v2_evaluation.py"
                else None
            )
            if marker:
                tree.body.append(
                    ast.Assign(
                        targets=[ast.Name(id=marker, ctx=ast.Store())],
                        value=ast.Constant(value=True),
                    )
                )
            return tree

        stack.enter_context(patch.object(ast, "parse", assume_ready))
        stack.enter_context(
            patch.object(
                fixed_guard, "_LOADED_EXECUTOR_IDENTITY", fixed_guard._current_executor_identity()
            )
        )
        stack.enter_context(
            patch.object(bindings, "_LOADED_IDENTITY", bindings._current_identity())
        )
        stack.enter_context(patch.object(plans, "_LEGACY_INTERLOCK_READY", True))
        stack.enter_context(patch.object(plans, "_source", lambda: source))
        stack.enter_context(
            patch.object(
                plans,
                "_ready_source",
                lambda path, *_: hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        stack.enter_context(patch.object(executor, "MAIN_STRATEGY_EXECUTOR_READY", True))
        stack.enter_context(patch.object(guard, "MAIN_STRATEGY_GUARD_READY", True))
        stack.enter_context(patch.object(rolling, "MAIN_STRATEGY_ROLLING_READY", True))
        current = plans.read_main_strategy_plan(session, manifest["plan_id"])
        if current.get("status") != "waiting":
            raise ValueError(f"synthetic plan unavailable: {current}")
        events, _, finals = eligibility._records(session, _instant(tick()))
        matched = [
            event
            for key, event in events.items()
            if key in finals and event["record_id"] == manifest["eligibility_id"]
        ]
        if len(matched) != 1 or matched[0]["identity"]["plan_id"] != manifest["plan_id"]:
            raise ValueError("synthetic eligibility observation unavailable")
        yield session, clock, plans._parse(current["event"]["identity"]["plan"]), manifest
