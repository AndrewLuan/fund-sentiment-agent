# 功能概述：验证 V3 影子写入器的本机源码观察和历史归档边界。
# 代码库关系：使用真实写入器与调度器，以及内容寻址归档。
# 输入输出与副作用：仅访问 pytest 临时目录。

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from fund_research import shadow_v3_advice as writer
from fund_research import shadow_v3_orchestration as orchestration
from fund_research import shadow_v3_writer_identity as identity


def test_archived_writer_remains_readable_after_orchestrator_update(tmp_path, monkeypatch):
    session = SimpleNamespace(root=tmp_path, clock=lambda: datetime.now(timezone.utc))
    observed = identity.capture_writer(session)
    assert identity.verify_writer(session, observed)["status"] == "observed"
    monkeypatch.setattr(orchestration, "prepare_action", lambda *_args, **_kwargs: None)
    assert identity.verify_writer(session, observed)["status"] == "observed"
    assert (
        identity.verify_writer(session, observed, require_current_writer=True)["status"]
        == "observed"
    )
    with pytest.raises(ValueError, match="semantic function"):
        identity.capture_writer(session)


def test_archived_writer_rejects_missing_bytes_and_current_writer_tamper(tmp_path, monkeypatch):
    session = SimpleNamespace(root=tmp_path, clock=lambda: datetime.now(timezone.utc))
    observed = identity.capture_writer(session)
    monkeypatch.setattr(writer, "prepare_v3", lambda *_args, **_kwargs: None)
    with pytest.raises(ValueError, match="semantic function"):
        identity.verify_writer(session, observed, require_current_writer=True)
    digest = observed["modules"]["shadow_v3_advice"]["source_sha256"]
    root = tmp_path / "shadow-v3-writer-sources"
    (root / f"{digest}.bin").unlink()
    with pytest.raises((ValueError, OSError)):
        identity.verify_writer(session, observed)
