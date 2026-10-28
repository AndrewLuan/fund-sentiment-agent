"""功能：用30份临时合成XLSX与合成净值验证CMIN薄入口，不读真实研究数据。
fixture 生成原顺序标题、重复、零标题日、旧来源审计和新方法冻结；测试覆盖逐源身份、
时间阻断、开发边界、同案例评估、失败保留与禁止重跑。无网络或额外LLM调用。
"""

from __future__ import annotations

import importlib.util
import json
import time
import tomllib
from hashlib import sha1, sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from fund_research import experiment, models, titles

SPEC = importlib.util.spec_from_file_location(
    "cmin_text_research_tests", Path(__file__).with_name("run_cmin_text_research.py")
)
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)
PROJECT = Path(__file__).resolve().parents[2]


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(driver.prior.json_bytes(value))
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(
        requests.sessions.Session, "request", lambda *a, **kw: pytest.fail("no network")
    )


@pytest.fixture
def frozen(tmp_path):
    run = tmp_path / driver.RUN_REL
    run.mkdir(parents=True)
    for rel in driver.CODE_PATHS:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((PROJECT / rel).read_bytes())
    protocol_text = (PROJECT / driver.PROTOCOL_REL).read_text()
    protocol = tomllib.loads(protocol_text)
    all_days = pd.bdate_range("2018-01-09", "2021-03-16")
    bases = all_days[np.linspace(0, len(all_days) - 1, 775).astype(int)]
    days = (
        pd.bdate_range(end="2018-01-08", periods=6)
        .append(bases)
        .append(pd.DatetimeIndex(["2021-03-17", "2021-03-18", "2021-03-19"]))
    )
    nav_rows = []
    for number, fund in enumerate(driver.generic.FUNDS):
        navs = np.cumprod(1 + 0.004 * np.sin(np.arange(len(days)) / (3.1 + number)))
        nav_rows.extend(
            {"fund_code": fund, "nav_date": day, "unit_nav": float(nav)}
            for day, nav in zip(days, navs, strict=True)
        )
    nav_path = tmp_path / protocol["cohort"]["nav"]
    nav_path.parent.mkdir(parents=True)
    pd.DataFrame(nav_rows).to_csv(nav_path, index=False)
    nav_hash = sha256(nav_path.read_bytes()).hexdigest()
    nav = pd.read_csv(nav_path, dtype={"fund_code": str})
    nav = nav.loc[pd.to_datetime(nav.nav_date) <= pd.Timestamp("2021-03-17")]
    prices = experiment.build_features(nav)
    prices = (
        prices.loc[prices.base_nav_date >= pd.Timestamp("2018-01-09")].copy().reset_index(drop=True)
    )
    folds = driver.generic.prototype.make_folds(
        prices.assign(daily_text="", source_row_present=True), min_train_dates=120
    )
    preflight = {
        "experiment_code_sha256": driver.RUNTIME_HASHES[Path("src/fund_research/experiment.py")],
        "nav_sha256": nav_hash,
        "samples_sha256": experiment._frame_hash(prices),
        "sample_range": experiment._range(prices),
        "fit_executed": False,
        "outcome_metrics_calculated": False,
        "folds": [
            {
                "fold_id": index,
                "train": experiment._range(train),
                "validation": experiment._range(val),
                "train_sha256": experiment._frame_hash(
                    prices.loc[train.index, driver.generic.PRICE_COLUMNS]
                ),
                "validation_sha256": experiment._frame_hash(
                    prices.loc[val.index, driver.generic.PRICE_COLUMNS]
                ),
            }
            for index, (train, val) in enumerate(folds, 1)
        ],
    }
    preflight_ref = put_json(tmp_path / driver.PREFLIGHT_REL, preflight)
    sources = []
    for index in range(30):
        # 文件名逆序；清单及Excel原行序才是约定顺序。
        path = run / "synthetic-titles" / f"{29 - index:02d}.xlsx"
        path.parent.mkdir(exist_ok=True)
        text = f"  合成{index} 重复标题😀  "
        data = [["2018-01-08", text, "DO_NOT_LEARN_SOURCE"], ["2018-01-08", text, "--"]]
        data.extend(
            [day.date().isoformat(), f"合成{index} 成长展望", "DO_NOT_LEARN_SOURCE"]
            for day in pd.date_range("2018-01-10", periods=20, freq="55D")
        )
        pd.DataFrame(data).to_excel(path, index=False, header=False)
        raw = path.read_bytes()
        sources.append(
            {
                "xlsx_path": str(path),
                "repository_path": f"CMIN-CN/news/raw/{path.name}",
                "commit_sha": protocol["source"]["commit_sha"],
                "git_blob_sha": sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
                "sha256": sha256(raw).hexdigest(),
                "bytes": len(raw),
                "retrieved_at": "2024-01-01T00:00:00Z",
                "url": f"https://example.org/{path.name}",
            }
        )
    archive = titles.read_cmin_titles(sources)
    original_collection = put_json(
        run / "original-collection.json", {"status": "completed", "synthetic": True}
    )
    source_manifest = {
        "format": "fund-research-cmin-source-manifest",
        "status": "completed",
        "sources": sources,
        "collection_manifest_path": original_collection["path"],
        "collection_manifest_sha256": original_collection["sha256"],
    }
    source_ref = put_json(tmp_path / protocol["source"]["source_manifest_path"], source_manifest)
    source_ref["path"] = protocol["source"]["source_manifest_path"]
    previous = {
        "kind": "historical_archive",
        "retrieved_at": "2024-01-01T00:00:00Z",
        "availability_assumption": {
            "lag_calendar_days": 1,
            "available_hour": 12,
            "timezone": "Asia/Shanghai",
        },
        "manifest": {
            "title_archive_audit": archive["audit"],
            "collection_manifest": source_manifest,
        },
    }
    previous_ref = put_json(tmp_path / protocol["source"]["prior_provenance_path"], previous)
    previous_ref["path"] = protocol["source"]["prior_provenance_path"]
    replacements = [
        (protocol["cohort"]["nav_sha256"], nav_hash),
        (protocol["cohort"]["prefit_sample_sha256"], preflight["samples_sha256"]),
        (protocol["source"]["source_manifest_sha256"], source_ref["sha256"]),
        (protocol["source"]["prior_provenance_sha256"], previous_ref["sha256"]),
        (protocol["source"]["expected_rows_sha256"], archive["audit"]["rows_sha256"]),
        (
            f"expected_rows = {protocol['source']['expected_rows']}",
            f"expected_rows = {archive['audit']['row_count']}",
        ),
    ]
    for old, new in replacements:
        protocol_text = protocol_text.replace(old, new)
    protocol_path = tmp_path / driver.PROTOCOL_REL
    protocol_path.parent.mkdir(parents=True)
    protocol_path.write_text(protocol_text)
    paths = [driver.PROTOCOL_REL, driver.PREFLIGHT_REL, *driver.CODE_PATHS]
    identity = {
        "name": "synthetic CMIN",
        "hypothesis": "synthetic only",
        "files": {path.as_posix(): (tmp_path / path).read_text() for path in paths},
        "parent_method_id": None,
    }
    method_id = sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    method = models.Method(method_id=method_id, recorded_at="2024-01-02T00:00:00Z", **identity)
    ledger = tmp_path / "data/research/ledger/methods.jsonl"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(json.dumps(method.model_dump(mode="json"), ensure_ascii=False) + "\n")
    freeze = {
        "kind": "cmin-text-research-freeze",
        "status": "frozen",
        "frozen_at": "2024-01-03T00:00:00Z",
        "protocol_path": driver.PROTOCOL_REL.as_posix(),
        "preflight_path": driver.PREFLIGHT_REL.as_posix(),
        "protocol_sha256": sha256(protocol_path.read_bytes()).hexdigest(),
        "preflight_sha256": preflight_ref["sha256"],
        "method_id": method_id,
        "method_snapshot_sha256": sha256(
            driver.prior.json_bytes(method.model_dump(mode="json"))
        ).hexdigest(),
        **{
            key: sha256((tmp_path / path).read_bytes()).hexdigest()
            for path, key in driver.CODE_PATHS.items()
        },
        "artifacts": {"source_manifest": source_ref, "prior_provenance": previous_ref},
    }
    put_json(tmp_path / driver.FREEZE_REL, freeze)
    return tmp_path, freeze, prices


def loaded(frozen):
    project, _, _ = frozen
    return project, driver.load_frozen_contract(project)


def test_source_order_duplicates_raw_whitespace_and_explicit_calendar_empty(frozen):
    project, contract = loaded(frozen)
    contract["source_manifest"]["temporal_integrity"] = {"status": "unverified"}
    prepared = driver.load_daily_text(
        project,
        contract,
        pd.Series(pd.to_datetime(["2018-01-09", "2018-01-10"])),
        time.monotonic() + 60,
    )
    expected = "\n".join(
        text for index in range(30) for text in [f"  合成{index} 重复标题😀  "] * 2
    )
    assert prepared["daily"] == {"2018-01-08": expected, "2018-01-09": ""}
    assert "DO_NOT_LEARN_SOURCE" not in expected
    assert [item["title_count"] for item in prepared["summary"]["days"]] == [60, 0]
    assert prepared["summary"]["days"][1]["day_status"] == "calendar_empty_after_complete_archive"
    assert prepared["summary"]["source_order"][0].endswith("29.xlsx")
    subset = frozen[2].loc[
        frozen[2].base_nav_date.isin(pd.to_datetime(["2018-01-09", "2018-01-10"]))
    ]
    attached = driver.generic.attach_text(subset, prepared["daily"], contract["provenance"])
    assert attached.source_row_present.all() and len(attached) == len(subset)


def test_synthetic_main_reuses_folds_and_never_builds_heldout_labels(frozen, monkeypatch):
    project, _, _ = frozen
    seen = []
    original = experiment.build_features

    def capture(nav):
        seen.append(pd.to_datetime(nav.nav_date).max())
        return original(nav)

    monkeypatch.setattr(experiment, "build_features", capture)
    result = driver.main(project)
    assert seen == [pd.Timestamp("2021-03-17")]
    assert result["status"] == "completed" and result["split"]["development"]["n_rows"] == 3100
    assert result["split"]["test"] == {"first_base_date": "2021-03-18"}
    assert result["split"]["new_test_split"] is False
    assert [len(candidate["oof_predictions"]) for candidate in result["candidates"]] == [2316, 2316]
    a, b = [candidate["oof_predictions"] for candidate in result["candidates"]]
    keys = ("fund_code", "base_nav_date", "target_nav_date", "y_up", "target_return", "fold_id")
    assert [[row[key] for key in keys] for row in a] == [[row[key] for key in keys] for row in b]
    assert all("daily_text" not in row for row in a + b)
    assert result["usage_restriction"] == "archival_research_only"
    assert (
        result["provenance"]["manifest"]["daily_title_text"]["title_archive_audit"]["row_count"]
        == 660
    )
    with pytest.raises(ValueError, match="运行痕迹"):
        driver.main(project)


@pytest.mark.parametrize(
    "change",
    [
        "missing_file",
        "changed_bytes",
        "reordered_sources",
        "missing_source",
        "changed_row_identity",
    ],
)
def test_source_failure_never_becomes_empty_day(frozen, change):
    project, contract = loaded(frozen)
    source = contract["source_manifest"]["sources"][0]
    if change == "missing_file":
        Path(source["xlsx_path"]).unlink()
    elif change == "changed_bytes":
        Path(source["xlsx_path"]).write_bytes(b"changed")
    elif change == "reordered_sources":
        contract["source_manifest"]["sources"].reverse()
    elif change == "missing_source":
        contract["source_manifest"]["sources"].pop()
    else:
        contract["protocol"]["source"]["expected_rows_sha256"] = "a" * 64
    with pytest.raises((ValueError, FileNotFoundError)):
        driver.load_daily_text(
            project, contract, pd.Series(pd.to_datetime(["2018-01-09"])), time.monotonic() + 60
        )


@pytest.mark.parametrize("location", ["collection", "source", "old_provenance"])
def test_challenged_blocks_source_preparation(frozen, location, monkeypatch):
    project, contract = loaded(frozen)
    target = (
        contract["source_manifest"]
        if location == "collection"
        else (
            contract["source_manifest"]["sources"][0]
            if location == "source"
            else contract["prior_provenance"]
        )
    )
    target["temporal_integrity"] = {
        "status": "challenged",
        "reason": "synthetic",
        "evidence_refs": ["synthetic"],
    }
    monkeypatch.setattr(titles, "read_cmin_titles", lambda _: pytest.fail("must stop before rows"))
    with pytest.raises(ValueError, match="challenged"):
        driver.load_daily_text(
            project, contract, pd.Series(pd.to_datetime(["2018-01-09"])), time.monotonic() + 60
        )


@pytest.mark.parametrize("base", ["2018-01-01", "2022-01-02"])
def test_outside_calendar_not_dropped_or_filled(frozen, base):
    project, contract = loaded(frozen)
    with pytest.raises(ValueError, match="归档日历"):
        driver.load_daily_text(
            project, contract, pd.Series(pd.to_datetime([base])), time.monotonic() + 60
        )


@pytest.mark.parametrize("target", ["code", "preflight", "source", "method", "future_freeze"])
def test_freeze_rejects_identity_drift(frozen, target):
    project, freeze, _ = frozen
    if target == "code":
        (project / driver.SCRIPT_REL).write_text("changed")
    elif target == "preflight":
        (project / driver.PREFLIGHT_REL).write_text("{}")
    elif target == "source":
        (project / freeze["artifacts"]["source_manifest"]["path"]).write_text("{}")
    elif target == "method":
        (project / "data/research/ledger/methods.jsonl").write_text("")
    else:
        freeze["frozen_at"] = "2099-01-01T00:00:00Z"
        put_json(project / driver.FREEZE_REL, freeze)
    with pytest.raises(ValueError):
        driver.load_frozen_contract(project)


def test_main_source_failure_keeps_provenance_without_fit(frozen, monkeypatch):
    project, contract = loaded(frozen)
    Path(contract["source_manifest"]["sources"][0]["xlsx_path"]).unlink()
    monkeypatch.setattr(driver.generic, "evaluate", lambda *a, **kw: pytest.fail("must not fit"))
    with pytest.raises(FileNotFoundError):
        driver.main(project)
    failed = json.loads((project / driver.RUN_REL / "cmin-text-failure.json").read_bytes())
    assert failed["provenance"]["method_id"] == contract["provenance"]["method_id"]
    assert failed["partial_result"] is None
    assert failed["stage"] == "all30_titles_and_archive_join"
    with pytest.raises(ValueError, match="运行痕迹"):
        driver.main(project)


@pytest.mark.parametrize("failure_mode", ["runtime", "timeout", "persistence"])
def test_outer_failure_retains_existing_oof(frozen, monkeypatch, failure_mode):
    project, _, _ = frozen
    saved_case = {"synthetic_case": True}

    def fake_evaluate(samples, contract, deadline, *, result_state):
        result_state.update(
            status="completed",
            comparison={"synthetic": True},
            candidates=[{"oof_predictions": [saved_case]}],
            development_feedback={"status": "completed"},
            error=None,
        )
        if failure_mode == "runtime":
            raise RuntimeError("synthetic after OOF")
        if failure_mode == "timeout":
            raise TimeoutError("synthetic budget after OOF")
        return result_state

    monkeypatch.setattr(driver.generic, "evaluate", fake_evaluate)
    if failure_mode == "persistence":
        original = driver.prior.write_exclusive

        def fail_output(path, value):
            if path.name == "cmin-text-development.json":
                raise OSError("synthetic save failure")
            return original(path, value)

        monkeypatch.setattr(driver.prior, "write_exclusive", fail_output)
    with pytest.raises((RuntimeError, TimeoutError, OSError)):
        driver.main(project)
    failed = json.loads((project / driver.RUN_REL / "cmin-text-failure.json").read_bytes())
    assert failed["partial_result"]["comparison"] is None
    assert failed["partial_result"]["candidates"][0]["oof_predictions"] == [saved_case]
    assert failed["partial_result"]["development_feedback"]["status"] == "partial"
