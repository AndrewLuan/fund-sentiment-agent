"""短生命周期非 LLM 合成评价子进程；只接受显式的临时项目目录。"""

import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock

from fund_research import qualification_dynamic_evidence as dynamic
from fund_research.ledger import Ledger


def main(root, *, hold=False):
    root = Path(root).resolve(strict=True)
    if not any(
        root.is_relative_to(path)
        for path in (Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve())
    ):
        raise ValueError("synthetic worker must use a temporary project")
    if not (root / "ledger").is_dir() or not (root / "pair.sqlite3").is_file():
        raise ValueError("synthetic worker input unavailable")
    now = datetime.now(timezone.utc)
    session = SimpleNamespace(
        root=root,
        ledger=Ledger(root / "ledger"),
        lock=FileLock(str(root / "cycle.lock"), timeout=0.1),
        clock=lambda: now,
    )

    def evaluate():
        value = json.loads((root / "bundle" / "evidence.json").read_text())
        assert not (root / "missing.json").exists()
        listing = sorted(os.listdir(root / "bundle"))
        with closing(sqlite3.connect(root / "pair.sqlite3")) as db:
            rows = db.execute("SELECT id, value FROM evidence ORDER BY id").fetchall()
        return {"value": value, "listing": listing, "rows": rows}

    dynamic.initialize_worker_observer()
    with session.lock, session.ledger.lock:
        with dynamic.observe_evaluation(
            session,
            evaluate=evaluate,
            source_fingerprint=lambda: {"fixture": "implementation-v1"},
            input_fingerprint=lambda: {"fixture": "input-v1"},
            deadline=now + timedelta(minutes=1),
        ) as snapshot:
            snapshot.verify()
            result = {
                "result": snapshot.result,
                "manifest": snapshot.manifest,
                "manifest_sha256": snapshot.manifest_sha256,
            }
            if hold:
                print(json.dumps(result, sort_keys=True), flush=True)
                if sys.stdin.readline() != "release\n":
                    raise ValueError("synthetic worker not released")
                return None
            return result


if __name__ == "__main__":
    if len(sys.argv) not in {2, 3} or (len(sys.argv) == 3 and sys.argv[2] != "--hold"):
        raise SystemExit("usage: qualification_dynamic_worker_fixture.py TEMP_ROOT [--hold]")
    result = main(sys.argv[1], hold=len(sys.argv) == 3)
    if result is not None:
        print(json.dumps(result, sort_keys=True))
