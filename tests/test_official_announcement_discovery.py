"""以模拟采集与解析验证分页预算、原件和失败保留。"""

import pytest

from fund_research import official_announcement_discovery as module


def options(site="huaan", fund_code="022653", pages=None):
    return dict(
        site=site,
        fund_code=fund_code,
        pages=pages or [1, 2],
        max_pages=2,
        total_seconds=10,
        page_seconds=3,
        max_bytes=100,
        timeout=(1, 1),
        user_agent="Mozilla/5.0",
    )


def test_three_sites_preserve_order_repeats_and_bytes(monkeypatch):
    calls = []

    def fetch(**kw):
        calls.append(kw)
        return dict(
            worker_status="completed",
            result=dict(
                complete=True,
                raw_bytes=b"raw",
                observed_at="2026-11-17T00:00:00+00:00",
                sha256="hash",
            ),
        )

    monkeypatch.setattr(module, "fetch_bounded", fetch)
    for parser in (module.huaan_discovery, module.bosera_discovery, module.zofund_discovery):
        monkeypatch.setattr(
            parser,
            "parse_directory",
            lambda *a, **k: dict(announcements=[{"id": 1}, {"id": 1}], coverage_status="unknown"),
        )
    for site, fund in (("huaan", "022653"), ("bosera", "023520"), ("zofund", "003096")):
        result = module.discover(**options(site, fund, pages=[2, 1]))
        assert [x["page"] for x in result["pages"]] == [2, 1]
        assert all(
            x["fetch"]["result"]["raw_bytes"] == b"raw" and len(x["parsed"]["announcements"]) == 2
            for x in result["pages"]
        )
        assert result["coverage_status"] == "unknown"
    assert len(calls) == 6 and all(c["user_agent"] == "Mozilla/5.0" for c in calls)


def test_failure_partial_and_budget(monkeypatch):
    times = iter([0, 0, 1, 11])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))
    calls = []

    def fetch(**kw):
        calls.append(kw)
        return dict(
            worker_status="completed",
            result=dict(complete=False, raw_bytes=b"partial", error={"type": "Timeout"}),
        )

    monkeypatch.setattr(module, "fetch_bounded", fetch)
    opts = options(pages=[1, 2, 3])
    opts.update(max_pages=3)
    result = module.discover(**opts)
    assert result["pages"][0]["fetch"]["result"]["raw_bytes"] == b"partial"
    assert (
        result["pages"][1]["status"] == "fetch_failed"
        and result["pages"][2]["status"] == "not_requested"
    )
    assert len(calls) == 2


def test_invalid_budget_and_site():
    for update in (
        dict(max_pages=1),
        dict(total_seconds=0),
        dict(max_bytes=True),
        dict(fund_code="999999"),
    ):
        with pytest.raises(ValueError):
            module.discover(**dict(options(), **update))


def test_real_parsers_accept_synthetic_pages(monkeypatch):
    import hashlib
    import json

    from test_bosera_discovery import sample as bosera_sample
    from test_huaan_discovery import HTML
    from test_zofund_discovery import sample as zofund_sample

    payloads = {
        "huaan": HTML,
        "bosera": json.dumps(bosera_sample(), ensure_ascii=False).encode(),
        "zofund": json.dumps(zofund_sample(), ensure_ascii=False).encode(),
    }
    for site, fund in (("huaan", "022653"), ("bosera", "023520"), ("zofund", "003096")):
        raw = payloads[site]
        monkeypatch.setattr(
            module,
            "fetch_bounded",
            lambda **kw: dict(
                worker_status="completed",
                result=dict(
                    complete=True,
                    raw_bytes=raw,
                    observed_at="2026-11-17T00:00:00+00:00",
                    sha256=hashlib.sha256(raw).hexdigest(),
                ),
            ),
        )
        result = module.discover(**options(site, fund, pages=[1]))
        assert result["pages"][0]["status"] == "parsed"
        assert len(result["pages"][0]["parsed"]["announcements"]) == 2


def test_capture_sink_precedes_parse_and_failure_blocks_parse(monkeypatch):
    calls = []

    def fetch(**kwargs):
        return dict(
            worker_status="completed",
            result=dict(
                complete=True,
                raw_bytes=b"raw",
                observed_at="2026-11-17T00:00:00+00:00",
                sha256="sha",
            ),
        )

    def sink(item):
        calls.append(("sink", item["fetch"]["result"]["raw_bytes"]))

    def parser(*args, **kwargs):
        calls.append(("parse", args[0]))
        return {"announcements": [], "coverage_status": "unknown"}

    monkeypatch.setattr(module, "fetch_bounded", fetch)
    monkeypatch.setattr(module.huaan_discovery, "parse_directory", parser)
    result = module.discover(**options(pages=[1]), capture_sink=sink)
    assert calls == [("sink", b"raw"), ("parse", b"raw")]
    assert result["pages"][0]["capture_status"] == "handed_off_caller_managed"
    calls.clear()

    def broken(item):
        raise OSError("disk unavailable")

    result = module.discover(**options(pages=[1]), capture_sink=broken)
    assert calls == [] and result["pages"][0]["status"] == "sink_failed"
    assert "disk unavailable" in result["pages"][0]["reason"]
    assert result["pages"][0]["fetch"]["result"]["raw_bytes"] == b"raw"
    assert module.discover(**options(pages=[1]))["pages"][0]["capture_status"] == "not_persisted"
