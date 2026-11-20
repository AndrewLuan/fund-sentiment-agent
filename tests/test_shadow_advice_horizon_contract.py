# 功能概述：验证期限影子交易的源码归档和受审语义比较。
# 代码库关系：仅使用离线临时目录和独立 Python 进程模拟源码升级。
# 输入输出与副作用：保留原源码字节，检查注释升级、关键逻辑变化和归档损坏。

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fund_research import shadow_advice_horizon_contract as contract


def _capture_in_process(tmp_path, original, replacement):
    package = tmp_path / "overlay" / "fund_research"
    package.mkdir(parents=True)
    package.joinpath("__init__.py").write_text(
        f"__path__.append({str(original.parent)!r})\n", encoding="utf-8"
    )
    package.joinpath(original.name).write_text(replacement, encoding="utf-8")
    program = (
        "import json,sys; "
        "from fund_research.shadow_advice_horizon_contract import capture_contract; "
        "print(json.dumps(capture_contract(sys.argv[1])))"
    )
    env = {**os.environ, "PYTHONPATH": str(package.parent)}
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path / "archive")],
        check=True,
        text=True,
        capture_output=True,
        env=env,
        timeout=90,
    )
    return json.loads(result.stdout)


def test_source_upgrade_checks_frozen_semantics_and_archived_bytes(tmp_path):
    directory = tmp_path / "archive"
    saved = contract.capture_contract(directory)
    paper = Path(contract.paper.__file__)
    original = paper.read_text(encoding="utf-8")
    assert "def _session(day, rules):\n" in original
    comment = original.replace(
        "def _session(day, rules):\n",
        "def _session(day, rules):\n    # 无行为变化的维护注释。\n",
        1,
    )
    upgraded = _capture_in_process(tmp_path, paper, comment)
    assert upgraded["source_files"]["paper"] != saved["source_files"]["paper"]
    assert contract.compatible(saved, upgraded)
    assert contract.verify_archived_contract(saved, directory)["status"] == "verified"

    altered = original.replace(
        "return day not in rules.closed_dates and xcals.get_calendar(rules.calendar).is_session(",
        "return day in rules.closed_dates and xcals.get_calendar(rules.calendar).is_session(",
        1,
    )
    assert altered != original
    paper_overlay = tmp_path / "overlay" / "fund_research" / paper.name
    paper_overlay.write_text(altered, encoding="utf-8")
    program = (
        "import json,sys; "
        "from fund_research.shadow_advice_horizon_contract import capture_contract; "
        "print(json.dumps(capture_contract(sys.argv[1])))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(directory)],
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(paper_overlay.parent.parent)},
        timeout=90,
    )
    changed = json.loads(result.stdout)
    assert not contract.compatible(saved, changed)
    directory.joinpath(saved["source_files"]["paper"] + ".bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        contract.verify_compatible(saved, directory)
