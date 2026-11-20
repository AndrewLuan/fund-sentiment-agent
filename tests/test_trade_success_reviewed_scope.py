# 功能概述：用临时订单与公告目录测试单批次本机净收益和覆盖范围。
# 主要职责：覆盖非零费用结清、缺页、公告缺审阅和影子账户隔离。
# 代码库关系：复用 PaperStore、官方捕获封装及单批本机对账入口。
# 输入输出与副作用：仅写 pytest 临时目录，不访问网络或实际账户。

import hashlib
import json
from datetime import datetime, timezone
from threading import RLock
from types import SimpleNamespace

import pytest
from test_bosera_discovery import sample

from fund_research import corporate_action_review as reviews
from fund_research.ledger import Ledger
from fund_research.official_announcement_discovery import _request
from fund_research.official_announcement_sink import capture_sink
from fund_research.paper import PaperStore
from fund_research.trade_success_reviewed_scope import inspect_reviewed_batch


@pytest.fixture
def completed(tmp_path):
    now = [datetime(2026, 11, 3, 12, tzinfo=timezone.utc)]
    ledger = Ledger(tmp_path / "ledger", clock=lambda: now[0])
    paper = PaperStore(tmp_path / "paper.sqlite3", clock=lambda: now[0])
    paper.create_account("sentiment", "sentiment", "100", {"distribution_mode": "cash"})
    rules = {
        "calendar": "XSHG",
        "purchase_fee_rate": "0",
        "redemption_fee_bands": [{"fee_rate": "0.01"}],
        "confirmation_sessions": 1,
        "redemption_available_sessions": 1,
        "redemption_payment_sessions": 1,
    }
    buy = paper.submit_order("sentiment", "buy", "023520", "buy", "2026-11-04", rules, amount="100")
    now[0] = datetime(2026, 11, 5, 12, tzinfo=timezone.utc)
    buy_nav = {
        "fund_code": "023520",
        "nav_date": "2026-11-04",
        "nav": "1",
        "observed_at": now[0].isoformat(),
    }
    paper.advance([buy_nav])
    paper.submit_order("sentiment", "sell", "023520", "sell", "2026-11-06", rules, units="100")
    now[0] = datetime(2026, 11, 6, 12, tzinfo=timezone.utc)
    sell_nav = {
        "fund_code": "023520",
        "nav_date": "2026-11-06",
        "nav": "1.1",
        "observed_at": now[0].isoformat(),
    }
    paper.advance([buy_nav, sell_nav])
    now[0] = datetime(2026, 11, 11, 12, tzinfo=timezone.utc)
    paper.advance([buy_nav, sell_nav])
    payload = sample()
    payload["data"]["paginator"] = {"total": 1, "page": 1, "totalRecord": 0}
    payload["data"]["resultList"] = []
    raw = json.dumps(payload).encode()
    method, endpoint, params = _request("bosera", "023520", 1)
    path = capture_sink(tmp_path)(
        {
            "page": 1,
            "method": method,
            "endpoint": endpoint,
            "parameters": params,
            "fetch": {
                "worker_status": "completed",
                "result": {
                    "complete": True,
                    "raw_bytes": raw,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "observed_at": "2026-11-11T11:00:00+00:00",
                },
            },
        }
    )
    ref = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    scope = {
        "account_id": "sentiment",
        "site": "bosera",
        "fund_code": "023520",
        "share_class": "A",
        "from_date": "2026-11-04",
        "through_date": "2026-11-10",
    }
    session = SimpleNamespace(lock=RLock(), ledger=ledger, paper=paper, clock=lambda: now[0])
    return session, buy["order_id"], scope, ref


def test_paid_net_profit_with_reviewed_empty_directory(completed):
    session, buy, scope, ref = completed
    result = inspect_reviewed_batch(session, buy_order_id=buy, scope=scope, capture_refs=[ref])
    assert result["status"] == "locally_reviewed", json.dumps(result)
    assert result["profit_exact"] == "8.900"
    assert result["profitable"] is True
    assert result["directory_pages"] == 1 and result["reviewed_notices"] == 0
    assert result["directory_authority_authentication"] == "unknown"
    assert result["workflow_association"] == "not_checked"


def test_missing_or_damaged_directory_and_scope_are_unknown(completed):
    session, buy, scope, ref = completed
    for refs in ([], [ref, ref]):
        assert (
            inspect_reviewed_batch(session, buy_order_id=buy, scope=scope, capture_refs=refs)[
                "status"
            ]
            == "unknown"
        )
    earlier = {**scope, "through_date": "2026-11-05"}
    assert (
        inspect_reviewed_batch(session, buy_order_id=buy, scope=earlier, capture_refs=[ref])[
            "status"
        ]
        == "unknown"
    )
    assert (
        inspect_reviewed_batch(
            session, buy_order_id=buy, scope={**scope, "account_id": "shadow"}, capture_refs=[ref]
        )["status"]
        == "unknown"
    )


def test_reviewed_dividend_requires_registration_and_payment(completed, tmp_path):
    session, buy, scope, _ = completed
    payload = sample()
    payload["data"]["paginator"] = {"total": 1, "page": 1, "totalRecord": 1}
    payload["data"]["resultList"] = payload["data"]["resultList"][:1]
    payload["data"]["resultList"][0]["originalTime"] = "2026-11-10"
    raw = json.dumps(payload).encode()
    method, endpoint, params = _request("bosera", "023520", 1)
    capture = capture_sink(tmp_path)(
        {
            "page": 1,
            "method": method,
            "endpoint": endpoint,
            "parameters": params,
            "fetch": {
                "worker_status": "completed",
                "result": {
                    "complete": True,
                    "raw_bytes": raw,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "observed_at": "2026-11-11T11:00:00+00:00",
                },
            },
        }
    )
    capture_ref = {
        "path": str(capture.resolve()),
        "sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
    }
    body = tmp_path / "dividend.pdf"
    body.write_bytes(b"synthetic dividend announcement")
    body_hash = hashlib.sha256(body.read_bytes()).hexdigest()
    url = "https://www.bosera.com" + payload["data"]["resultList"][0]["url"]
    event = {
        "type": "cash_dividend",
        "event_id": "d1",
        "record_date": "2026-11-05",
        "ex_date": "2026-11-06",
        "payment_date": "2026-11-09",
        "amount_per_unit": "0.1",
    }
    review_content = {
        "scope": scope,
        "directory": {"capture": capture_ref, "position": 0},
        "announcement": {
            "url": url,
            "file": {"path": str(body.resolve()), "sha256": body_hash},
            "location": "synthetic page 1",
            "observed_at": "2026-11-11T11:10:00+00:00",
        },
        "event": event,
        "verified_at": "2026-11-11T11:20:00+00:00",
    }
    before_review = inspect_reviewed_batch(
        session, buy_order_id=buy, scope=scope, capture_refs=[capture_ref]
    )
    assert before_review["status"] == "unknown"
    assert "announcement review incomplete" in before_review["detail"]
    reviews.append_review(session.ledger, review_content)
    assert (
        inspect_reviewed_batch(session, buy_order_id=buy, scope=scope, capture_refs=[capture_ref])[
            "status"
        ]
        == "unknown"
    )
    session.paper.register_cash_dividend(
        "sentiment",
        {
            **{key: value for key, value in event.items() if key != "type"},
            "fund_code": "023520",
            "source_url": url,
            "source_sha256": body_hash,
            "observed_at": "2026-11-11T11:10:00+00:00",
            "entitlement_basis": "confirmation_date_no_share_conversions",
            "payment_basis": "simulated_payment_date_close",
            "rounding_basis": "exact_decimal_no_channel_rounding",
        },
    )
    assert (
        inspect_reviewed_batch(session, buy_order_id=buy, scope=scope, capture_refs=[capture_ref])[
            "status"
        ]
        == "unknown"
    )
    session.paper.advance([])
    result = inspect_reviewed_batch(
        session, buy_order_id=buy, scope=scope, capture_refs=[capture_ref]
    )
    assert result["status"] == "locally_reviewed", json.dumps(result)
    assert result["profit_exact"] == "18.900"
    reviews.append_review(
        session.ledger,
        {**review_content, "event": {"type": "share_conversion", "description": "synthetic"}},
    )
    assert (
        inspect_reviewed_batch(session, buy_order_id=buy, scope=scope, capture_refs=[capture_ref])[
            "status"
        ]
        == "unknown"
    )
    body.write_bytes(b"changed")
    assert (
        inspect_reviewed_batch(session, buy_order_id=buy, scope=scope, capture_refs=[capture_ref])[
            "status"
        ]
        == "unknown"
    )
