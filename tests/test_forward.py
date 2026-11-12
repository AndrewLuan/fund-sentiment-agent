"""离线验证前向频率登记的时间边界、幂等与结算。

使用固定时钟、合成净值和临时Ledger验证forward入口的日期校验与部分批次恢复。
中断替身透传可选reject_late参数，确认默认调用继续沿用允许记录迟到的契约；
LiveSession启用逐条截止拒绝的行为由test_live覆盖。全部写入局限于临时目录。
"""

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from fund_research.forward import issue_frequency, register_forward_method, settle_previous
from fund_research.ledger import Ledger


def test_forward_idempotent_and_settlement(tmp_path):
    now = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    book = Ledger(tmp_path / "forward", clock=lambda: now)
    method = register_forward_method(book, fund_codes=["000001"], lookback_dates=3)
    days = pd.date_range("2025-02-09", periods=20)
    frame = pd.DataFrame(
        {
            "fund_code": ["000001"] * len(days),
            "nav_date": days,
            "unit_nav": [1 + i * 0.01 for i in range(len(days))],
            "observed_at": [now.isoformat()] * len(days),
            "source": ["fixture"] * len(days),
        }
    )
    path = tmp_path / "nav.csv"
    frame.to_csv(path, index=False)
    args = dict(
        fund_codes=["000001"],
        target_nav_date=date(2025, 3, 2),
        information_cutoff=now,
        deadline=now,
        method_id=method.method_id,
        lookback_dates=3,
        expected_base_date=date(2025, 2, 28),
    )
    first = issue_frequency(book, path, **args)
    assert first[0].p_up == 1
    assert issue_frequency(book, path, **args)[0].prediction_id == first[0].prediction_id
    assert settle_previous(book, frame, before_target_date=date(2025, 3, 3))[0].status == "pending"
    book.clock = lambda: now + timedelta(days=2)
    later = pd.concat(
        [
            frame,
            pd.DataFrame(
                [
                    {
                        "fund_code": "000001",
                        "nav_date": "2025-03-02",
                        "unit_nav": 1.3,
                        "observed_at": (now + timedelta(days=2)).isoformat(),
                        "source": "fixture",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    outcome = settle_previous(book, later, before_target_date=date(2025, 3, 3))[0]
    assert outcome.status == "settled"
    assert outcome.actual_return == pytest.approx(1.3 / 1.19 - 1)
    assert (
        settle_previous(book, later, before_target_date=date(2025, 3, 3))[0].outcome_id
        == outcome.outcome_id
    )


def test_future_cutoff_rejected(tmp_path):
    now = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    book = Ledger(tmp_path / "forward", clock=lambda: now)
    with pytest.raises(ValueError, match="截止时间"):
        issue_frequency(
            book,
            tmp_path / "missing.csv",
            fund_codes=["000001"],
            target_nav_date=date(2025, 3, 2),
            information_cutoff=now + timedelta(seconds=1),
            deadline=now + timedelta(seconds=1),
            method_id="x",
            expected_base_date=date(2025, 2, 28),
        )


def test_protocol_and_time_boundaries(tmp_path):
    now = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    book = Ledger(tmp_path / "forward", clock=lambda: now)
    method = register_forward_method(book, fund_codes=["000001", "000002"], lookback_dates=3)
    rows = [
        {
            "fund_code": f,
            "nav_date": d,
            "unit_nav": 1 + i * 0.01,
            "observed_at": now.isoformat(),
            "source": "fixture",
        }
        for f in ("000001", "000002")
        for i, d in enumerate(pd.date_range("2025-02-09", periods=20))
    ]
    path = tmp_path / "nav.csv"
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    args = dict(
        fund_codes=["000001", "000002"],
        target_nav_date=date(2025, 3, 2),
        information_cutoff=now,
        deadline=now,
        method_id=method.method_id,
        lookback_dates=3,
        expected_base_date=date(2025, 2, 28),
    )
    for change in (
        {"lookback_dates": 4},
        {"fund_codes": ["000001"]},
        {"expected_base_date": date(2025, 2, 27)},
        {"target_nav_date": date(2025, 3, 1)},
        {"information_cutoff": now - timedelta(seconds=1)},
    ):
        with pytest.raises(ValueError):
            issue_frequency(book, path, **(args | change))
    frame[frame.fund_code == "000001"].to_csv(path, index=False)
    with pytest.raises(ValueError, match="基金"):
        issue_frequency(book, path, **args)
    frame.loc[0, "observed_at"] = (now + timedelta(seconds=1)).isoformat()
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="未来"):
        issue_frequency(book, path, **args)
    frame.loc[0, "observed_at"] = now.isoformat()
    frame.loc[0, "nav_date"] = "2025-03-02"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        issue_frequency(book, path, **args)
    assert not book.records("predictions")


def test_partial_batch_retry(tmp_path, monkeypatch):
    now = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    book = Ledger(tmp_path / "forward", clock=lambda: now)
    funds = ["000001", "000002"]
    method = register_forward_method(book, fund_codes=funds, lookback_dates=3)
    rows = [
        {
            "fund_code": f,
            "nav_date": d,
            "unit_nav": 1 + i * 0.01,
            "observed_at": now.isoformat(),
            "source": "fixture",
        }
        for f in funds
        for i, d in enumerate(pd.date_range("2025-02-09", periods=20))
    ]
    path = tmp_path / "nav.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    args = dict(
        fund_codes=funds,
        target_nav_date=date(2025, 3, 2),
        information_cutoff=now,
        deadline=now,
        method_id=method.method_id,
        lookback_dates=3,
        expected_base_date=date(2025, 2, 28),
    )
    original = book.add_forecast
    calls = []

    def fail_second(request, *, snapshot, reject_late=False):
        assert reject_late is False
        calls.append(request.fund_code)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return original(request, snapshot=snapshot, reject_late=reject_late)

    monkeypatch.setattr(book, "add_forecast", fail_second)
    with pytest.raises(RuntimeError):
        issue_frequency(book, path, **args)
    first_id = book.records("predictions")[0]["prediction_id"]
    monkeypatch.setattr(book, "add_forecast", original)
    result = issue_frequency(book, path, **args)
    assert result[0].prediction_id == first_id
    assert len(book.records("predictions")) == 2
    path.unlink()
    assert issue_frequency(book, path, **args)[0].prediction_id == first_id
    with pytest.raises(ValueError, match="协议"):
        issue_frequency(book, path, **(args | {"lookback_dates": 4}))


@pytest.fixture
def source_batch(tmp_path):
    """用两个基金与固定时钟构造可恢复批次。"""
    now = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    book = Ledger(tmp_path / "ledger", clock=lambda: now)
    funds = ["000001", "000002"]
    method = register_forward_method(book, fund_codes=funds, lookback_dates=3)
    path = tmp_path / "nav.csv"
    pd.DataFrame(
        [
            dict(
                fund_code=f,
                nav_date=d,
                unit_nav=1 + i * 0.01,
                observed_at=now.isoformat(),
                source="fixture",
            )
            for f in funds
            for i, d in enumerate(pd.date_range("2025-02-09", periods=20))
        ]
    ).to_csv(path, index=False)
    book.clock = lambda: now + timedelta(seconds=5)
    args = dict(
        fund_codes=funds,
        target_nav_date=date(2025, 3, 2),
        information_cutoff=now,
        deadline=now + timedelta(seconds=30),
        method_id=method.method_id,
        lookback_dates=3,
        expected_base_date=date(2025, 2, 28),
    )
    return book, path, args


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("source", ["frequency.py", "experiment.py", "ledger.py", "forward.py"])
def test_source_drift_rejects_new_predictions(source_batch, monkeypatch, partial, source):
    from fund_research import forward

    book, path, args = source_batch
    if partial:
        original_add = book.add_forecast

        def interrupt(request, **kwargs):
            if book.records("predictions"):
                raise RuntimeError("interrupted")
            return original_add(request, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(book, "add_forecast", interrupt)
            with pytest.raises(RuntimeError, match="interrupted"):
                issue_frequency(book, path, **args)
    before = {p.name: p.read_bytes() for p in book.root.glob("*.jsonl")}
    original_read = forward.Path.read_text

    def changed_read(file, *pos, **kw):
        text = original_read(file, *pos, **kw)
        return text + "\n# source revision\n" if file.name == source else text

    def forbidden(*pos, **kw):
        pytest.fail("来源漂移应在计算或追加前拒绝")

    monkeypatch.setattr(forward.Path, "read_text", changed_read)
    monkeypatch.setattr(forward.frequency, "predict_frequency", forbidden)
    monkeypatch.setattr(book, "add_forecast", forbidden)
    with pytest.raises(ValueError, match="当前源码与登记方法不一致"):
        issue_frequency(book, path, **args)
    assert {p.name: p.read_bytes() for p in book.root.glob("*.jsonl")} == before


@pytest.mark.parametrize("field", ["snapshot", "information_cutoff", "deadline"])
def test_partial_context_drift_preserves_batch(source_batch, monkeypatch, field):
    book, path, args = source_batch
    original = book.add_forecast

    def interrupt(request, **kwargs):
        if book.records("predictions"):
            raise RuntimeError("interrupted")
        return original(request, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(book, "add_forecast", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            issue_frequency(book, path, **args)
    before = {p.name: p.read_bytes() for p in book.root.glob("*.jsonl")}
    if field == "snapshot":
        with path.open("a") as stream:
            stream.write("\n")
    else:
        args[field] += timedelta(seconds=1)
    from fund_research import frequency

    def forbidden(*pos, **kw):
        pytest.fail("上下文漂移应在计算或追加前拒绝")

    monkeypatch.setattr(frequency, "predict_frequency", forbidden)
    monkeypatch.setattr(book, "add_forecast", forbidden)
    with pytest.raises(ValueError, match="与已有预测不一致"):
        issue_frequency(book, path, **args)
    assert {p.name: p.read_bytes() for p in book.root.glob("*.jsonl")} == before


def test_complete_batch_returns_original_after_source_change(source_batch, monkeypatch):
    from fund_research import forward

    book, path, args = source_batch
    original = issue_frequency(book, path, **args)
    path.unlink()

    def forbidden(*pos, **kw):
        pytest.fail("完整批次应直接返回已登记记录")

    monkeypatch.setattr(forward, "_method_definition", forbidden)
    monkeypatch.setattr(forward.frequency, "predict_frequency", forbidden)
    monkeypatch.setattr(book, "add_forecast", forbidden)
    assert issue_frequency(book, path, **args) == original


def test_corrupt_method_identity_rejected(source_batch):
    import json

    book, path, args = source_batch
    methods = book.root / "methods.jsonl"
    row = json.loads(methods.read_text())
    row["hypothesis"] = "changed hypothesis"
    methods.write_text(json.dumps(row) + "\n")
    before = methods.read_bytes()
    with pytest.raises(ValueError, match="方法内容与身份哈希不一致"):
        issue_frequency(book, path, **args)
    assert methods.read_bytes() == before
    assert book.records("predictions") == []


def test_method_identity_legacy_encoding():
    from hashlib import sha256

    from fund_research.models import method_content_id

    legacy = (
        '{"files": {"a.py": "中文\\n", "z.py": "pass"}, '
        '"hypothesis": "假设", "name": "方法", "parent_method_id": null}'
    )
    assert (
        method_content_id(name="方法", hypothesis="假设", files={"z.py": "pass", "a.py": "中文\n"})
        == sha256(legacy.encode("utf-8")).hexdigest()
    )
