# 功能概述：使用 Typer CliRunner 验证命令之间的离线交接和研究账本闭环。
# 主要职责：完整演练方法登记、重复证据保留、带哈希的 replay 预测、结算和隔离评分；
# 可选特征集贯穿导出及失败实验；同方法不同特征集拒绝混合，不隐式补列。
# 另验证空基金配置在触网前失败，以及样本不足的实验仍保存失败记录。
# 代码库关系：调用 fund_research.cli.app，fixture 独立提供空名单与关闭日程配置；
# 每次命令显式覆盖 --data-dir，全部样例 JSON、CSV、方法和账本只写 pytest 临时目录。
# 输入输出与副作用：输入固定历史样例而非真实基金预测；通过 monkeypatch 禁用行情
# 网络入口，不训练可用模型、不改变配置、不启动定时任务或任何额外 LLM。

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fund_research import market
from fund_research.cli import app

CONFIG = Path(__file__).resolve().parents[1] / "config" / "project.toml"


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    """隔离命令输出目录；任何意外数据请求立即使测试失败。"""

    def forbid_network(*args, **kwargs):
        raise AssertionError("CLI offline smoke test must not fetch market data")

    monkeypatch.setattr(market, "fetch_nav_history", forbid_network)
    runner = CliRunner()
    config = tmp_path / "config" / "project.toml"
    config.parent.mkdir()
    config.write_text(
        '[project]\nname = "offline fixture"\n[targets]\nfund_codes = []\n[schedule]\nenabled = false\n'
    )

    def call(*arguments):
        return runner.invoke(
            app,
            ["--config", str(config), "--data-dir", str(tmp_path / "data"), *arguments],
        )

    return call


def _successful_json(result):
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _write_history(path, *, include_target):
    rows = [
        {
            "fund_code": "000001",
            "nav_date": "2020-01-02",
            "unit_nav": 1.0,
            "observed_at": "2020-01-02T15:00:00+00:00",
            "source": "offline-cli-fixture",
        }
    ]
    if include_target:
        rows.append(
            {
                "fund_code": "000001",
                "nav_date": "2020-01-03",
                "unit_nav": 1.1,
                "observed_at": "2020-01-03T15:00:00+00:00",
                "source": "offline-cli-fixture",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_cli_replay_round_trip_keeps_repeats_and_excludes_forward_score(tmp_path, invoke):
    status = _successful_json(invoke("status"))
    assert status["fund_codes"] == []
    assert status["runtime"]["additional_llm_calls"] is False
    assert status["schedule_enabled"] is False
    assert status["data_dir"] == str(tmp_path / "data")

    method_file = tmp_path / "method.md"
    method_file.write_text("仅用于 CLI 回放测试的固定概率方法。", encoding="utf-8")
    method = _successful_json(
        invoke(
            "method",
            "offline-smoke",
            "--file",
            str(method_file),
            "--hypothesis",
            "检查回放能登记和结算；不主张任何预测效果。",
        )
    )
    assert method["files"] == {"method.md": method_file.read_text(encoding="utf-8")}

    evidence_path = _write_json(
        tmp_path / "evidence.json",
        {
            "url": "https://example.com/offline-fixture",
            "content": "快跑（离线测试文字）",
            "query": "离线测试",
            "observed_at": "2020-01-02T14:00:00+00:00",
            "related_funds": ["000001"],
        },
    )
    evidence = [_successful_json(invoke("evidence", evidence_path)) for _ in range(2)]
    assert evidence[0]["evidence_id"] != evidence[1]["evidence_id"]
    stored_evidence = _successful_json(invoke("records", "evidence"))
    assert len(stored_evidence) == 2
    assert stored_evidence[0]["content"] == stored_evidence[1]["content"]

    snapshot = tmp_path / "input.csv"
    _write_history(snapshot, include_target=False)
    digest = sha256(snapshot.read_bytes()).hexdigest()
    forecast_path = _write_json(
        tmp_path / "forecast.json",
        {
            "fund_code": "000001",
            "base_nav_date": "2020-01-02",
            "target_nav_date": "2020-01-03",
            "information_cutoff": "2020-01-02T15:30:00+00:00",
            "deadline": "2020-01-02T16:00:00+00:00",
            "p_up": 0.75,
            "predicted_return": 0.08,
            "method_id": method["method_id"],
            "evidence_ids": [item["evidence_id"] for item in evidence],
            "data_snapshot_sha256": digest,
            "rationale": "固定历史样例，只验证 CLI 接口。",
            "mode": "replay",
        },
    )
    prediction = _successful_json(invoke("forecast", forecast_path, "--snapshot", str(snapshot)))
    assert prediction["mode"] == "replay"
    assert prediction["data_snapshot_sha256"] == digest
    assert (tmp_path / "data" / "snapshots" / f"{digest}.csv").read_bytes() == snapshot.read_bytes()

    pending = _successful_json(
        invoke("settle", prediction["prediction_id"], "--nav", str(snapshot))
    )
    assert pending["status"] == "pending"
    actual_path = _write_history(tmp_path / "actual.csv", include_target=True)
    outcome = _successful_json(
        invoke("settle", prediction["prediction_id"], "--nav", actual_path, "--events-checked")
    )
    assert outcome["status"] == "settled"
    assert outcome["actual_return"] == pytest.approx(0.1)
    assert outcome["previous_outcome_id"] == pending["outcome_id"]

    score = _successful_json(invoke("score"))
    assert list(score["groups"]) == [f"replay/{method['method_id']}"]
    result = score["groups"][f"replay/{method['method_id']}"]
    assert (result["issued"], result["settled"], result["pending"]) == (1, 1, 0)
    assert result["brier_score"] == pytest.approx(0.0625)
    assert result["return_mae"] == pytest.approx(0.02)
    assert score["forecast_coverage"] is None


def test_empty_config_fetch_fails_before_network_and_does_not_write(tmp_path, invoke):
    destination = tmp_path / "must-not-exist.csv"
    result = invoke("fetch-nav", "--destination", str(destination))
    assert result.exit_code != 0
    assert "基金配置为空" in result.output
    assert not destination.exists()


def test_experiment_with_insufficient_history_keeps_failure_record(tmp_path, invoke):
    history = _write_history(tmp_path / "short-history.csv", include_target=True)
    result = invoke("experiment", history, "--hypothesis", "样本不足时仍保存失败记录")
    assert result.exit_code == 1
    reported = json.loads(result.stdout)
    assert reported["result"]["status"] == "failed"
    assert "日期不足" in reported["result"]["error"]["message"]
    records = _successful_json(invoke("records", "experiments"))
    assert records == [reported]
    assert _successful_json(invoke("records", "predictions")) == []


def test_unusable_ledger_fails_before_training(tmp_path, monkeypatch):
    from fund_research import experiment as research

    def forbidden(*args, **kwargs):
        raise AssertionError("unwritable ledger must be detected before training")

    monkeypatch.setattr(research, "run_experiment", forbidden)
    blocked = tmp_path / "file-instead-of-directory"
    blocked.write_text("occupied")
    result = CliRunner().invoke(
        app,
        [
            "--config",
            str(CONFIG),
            "--data-dir",
            str(blocked),
            "experiment",
            "missing.csv",
            "--hypothesis",
            "preflight",
        ],
    )
    assert result.exit_code != 0
    assert not isinstance(result.exception, AssertionError)


def test_save_failure_still_returns_complete_result(tmp_path, invoke, monkeypatch):
    from fund_research.ledger import Ledger

    def fail_save(*args, **kwargs):
        raise OSError("simulated disk error")

    monkeypatch.setattr(Ledger, "add_experiment", fail_save)
    history = _write_history(tmp_path / "short.csv", include_target=True)
    result = invoke("experiment", history, "--hypothesis", "保留失败上下文")
    assert result.exit_code == 1
    reported = json.loads(result.stdout)
    assert reported["persistence_status"] == "failed"
    assert reported["result"]["status"] == "failed"
    assert "error" in reported["result"]


def test_compare_accepts_saved_wrapper_and_rejects_non_object(tmp_path, invoke):
    """复用账本输出包装；CLI 不需要手工提取内部 result。"""
    rows = [
        {"fund_code": "000001", "target_nav_date": str(day.date()), "y_up": i % 2, "p_up": 0.5}
        for i, day in enumerate(pd.date_range("2020-01-01", periods=40))
    ]
    result_file = _write_json(
        tmp_path / "result.json",
        {
            "result": {
                "status": "completed",
                "test_predictions": rows,
                "test_metrics": {"baseline_p_up": 0.5},
            }
        },
    )
    report = _successful_json(invoke("compare", result_file, "--reps", "100"))
    assert report["n_dates"] == 40
    assert report["point_estimates"]["brier_improvement"] == 0
    assert report["purpose"] == "descriptive_comparison_no_model_selection"
    bad_file = _write_json(tmp_path / "invalid-result.json", [])
    failure = invoke("compare", bad_file)
    assert failure.exit_code != 0
    assert "JSON 对象" in failure.output


@pytest.mark.parametrize("feature_set", ["basic", "dispersion"])
def test_cli_annotations_export_and_experiment_provenance(tmp_path, invoke, feature_set):
    """证据到特征的命令交接保留实际登记时间和账本引用，失败实验也可追溯。"""
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    import fund_research.sentiment as sentiment_module

    annotation_method_file = tmp_path / "annotation-method.md"
    annotation_method_file.write_text("合成测试：负面=-1，中性=0，正面=1；恐慌和相关性在0到1。")
    annotation_method = _successful_json(
        invoke(
            "method",
            "annotation-test",
            "--file",
            str(annotation_method_file),
            "--hypothesis",
            "仅验证标注接口。",
        )
    )
    feature_method = _successful_json(
        invoke(
            "method",
            "feature-test",
            "--file",
            sentiment_module.__file__,
            "--hypothesis",
            "仅验证聚合来源。",
        )
    )
    annotations = []
    for index in range(2):
        evidence_file = _write_json(
            tmp_path / f"source-{index}.json",
            {
                "url": "https://example.com/repeated",
                "content": "快跑（合成样例）",
                "query": "测试情绪",
                "observed_at": datetime.now(timezone.utc).isoformat(),
                "related_funds": ["000001"],
            },
        )
        source = _successful_json(invoke("evidence", evidence_file))
        annotation_file = _write_json(
            tmp_path / f"annotation-{index}.json",
            {
                "evidence_id": source["evidence_id"],
                "fund_code": "000001",
                "method_id": annotation_method["method_id"],
                "polarity": -1,
                "panic_level": 0.8,
                "relevance": 0.5,
                "rationale": "合成接口样例。",
            },
        )
        annotations.append(_successful_json(invoke("annotate", annotation_file)))
    cutoff = datetime.now(timezone.utc)
    request_file = _write_json(
        tmp_path / "feature-request.json",
        {
            "annotation_ids": [x["annotation_id"] for x in annotations],
            "fund_code": "000001",
            "base_nav_date": cutoff.astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat(),
            "cutoff_at": cutoff.isoformat(),
            "annotation_method_id": annotation_method["method_id"],
            "feature_method_id": feature_method["method_id"],
            "feature_set": feature_set,
        },
    )
    destination = tmp_path / "feature-export"
    snapshot = _successful_json(
        invoke("build-sentiment", request_file, "--destination", str(destination))
    )
    manifest = snapshot["result"]["manifest"]
    assert manifest["diagnostics"]["evidence_count"] == 2
    assert sha256((destination / "features.csv").read_bytes()).hexdigest() == manifest["csv_sha256"]
    assert json.loads((destination / "manifest.json").read_text()) == manifest
    schema = _successful_json(invoke("schema", "annotation"))
    assert "recorded_at" not in schema["properties"]
    assert "polarity" in schema["properties"]
    assert len(_successful_json(invoke("records", "annotations"))) == 2
    assert len(_successful_json(invoke("records", "sentiment_snapshots"))) == 1
    # 故意给不足的行情，确认训练失败时也保留输入快照来源，而非静默丢失。
    nav = _write_history(tmp_path / "short-history.csv", include_target=True)
    failure = invoke(
        "experiment",
        nav,
        "--hypothesis",
        "合成失败交接。",
        "--sentiment-snapshot",
        snapshot["snapshot_id"],
    )
    assert failure.exit_code == 1
    saved = _successful_json(invoke("records", "experiments"))[-1]["result"]
    assert saved["status"] == "failed"
    assert saved["sentiment_provenance"]["kind"] == "ledger_snapshots"
    assert saved["sentiment_provenance"]["snapshots"][0]["manifest"] == manifest
    overwrite = invoke("build-sentiment", request_file, "--destination", str(destination))
    assert overwrite.exit_code != 0
    assert len(_successful_json(invoke("records", "sentiment_snapshots"))) == 1

    # 同一方法代码支持两组选项，但同一训练输入不能静默补出缺失列。
    alternate_request = json.loads(Path(request_file).read_text())
    alternate_request["feature_set"] = "dispersion" if feature_set == "basic" else "basic"
    alternate_file = _write_json(tmp_path / "alternate-feature-request.json", alternate_request)
    alternate = _successful_json(invoke("build-sentiment", alternate_file))
    before = _successful_json(invoke("records", "experiments"))
    mixed = invoke(
        "experiment",
        nav,
        "--hypothesis",
        "合成混合拒绝",
        "--sentiment-snapshot",
        snapshot["snapshot_id"],
        "--sentiment-snapshot",
        alternate["snapshot_id"],
    )
    assert mixed.exit_code == 2
    assert "不能混合不同特征集" in mixed.output
    assert _successful_json(invoke("records", "experiments")) == before
