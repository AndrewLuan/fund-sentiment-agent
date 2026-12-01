"""Forward diagnostics read existing files only, including legacy reports."""

import json
from pathlib import Path

from fund_research.runtime_status import saved_forward_status


def test_diagnostics_do_not_promote_local_report_to_dot_receipt(tmp_path):
    config = tmp_path / "forward.json"
    config.write_bytes((Path(__file__).resolve().parents[1] / "config/forward.json").read_bytes())
    root = tmp_path / "data/forward"
    assert saved_forward_status(tmp_path, config)["report_state"] == "waiting_for_report"
    assert not root.exists()
    root.mkdir(parents=True)
    report = root / "report.json"
    report.write_text("{")
    assert saved_forward_status(tmp_path, config)["report_state"] == "read_failed"
    report.write_text(
        json.dumps(
            {
                "status": "data_error",
                "error": "partial",
                "market_data": [
                    {"fund_code": "003096", "latest_nav_date": "2026-11-11"},
                    {"fund_code": "022653", "status": "failed", "error": "upstream"},
                ],
            }
        )
    )
    result = saved_forward_status(tmp_path, config)
    assert result["next_step"] == "inspect_report_error"
    assert result["native_schedule"]["last_trigger"] is None
    assert [row["status"] for row in result["funds"]] == ["unknown", "failed", "unknown"]
    assert result["funds"][0]["latest_nav_date"] == "2026-11-11"
    assert list(root.iterdir()) == [report]


def test_dot_and_legacy_runtime_validate_execution_boundaries():
    import pytest
    from pydantic import ValidationError

    from fund_research.project_settings import ProjectSettings

    for host, execution in (("dot", "current_dot_session"), ("codex", "current_codex_session")):
        conf = {"project": {}, "runtime": {"host": host, "llm_execution": execution}}
        assert ProjectSettings.model_validate(conf).runtime.host == host
        for unsafe in ("additional_llm_calls", "nested_agent_cli"):
            with pytest.raises(ValidationError):
                ProjectSettings.model_validate(
                    {**conf, "runtime": {**conf["runtime"], unsafe: True}}
                )
    with pytest.raises(ValidationError):
        ProjectSettings.model_validate(
            {"project": {}, "runtime": {"host": "dot", "llm_execution": "current_codex_session"}}
        )
