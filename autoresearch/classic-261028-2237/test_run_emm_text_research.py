"""EMM来源交接的同步合成测试，复用论坛样本构造与运行管理。

sandbox创建五个日期、两基金的临时净值和冻结文件，不读取真实资料。
核验完整交接、原表/准备/日期折身份变动拒绝，以及注入来源核验器后仍保留失败
案例且阻止重复运行。测试只用同步文件，无网络、异步等待或真实研究训练。
"""

import json
import tomllib
from hashlib import sha1, sha256

import pandas as pd
import pytest
import run_emm_text_research as driver


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver.forum, "ROOT", tmp_path)
    data = tmp_path / "run"
    data.mkdir()

    def put(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        return sha256(path.read_bytes()).hexdigest()

    for name in driver.SHARED_FILES:
        put(name, "synthetic frozen code")
    raw = b"synthetic source bytes"
    put("raw.xls", raw.decode())
    source_file = dict(
        path="000001.xls",
        sha256=sha256(raw).hexdigest(),
        git_blob_sha1=sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest(),
        bytes=len(raw),
        rows=5,
    )
    source_hash = put(
        "source.toml",
        '[source]\nhistorical_version_status="unverified_archive_assumption"\n[[files]]\n'
        + "\n".join(f"{k} = {json.dumps(v)}" for k, v in source_file.items()),
    )
    put("manifest.json", {"files": [{**source_file, "local_path": "raw.xls"}]})
    put("assessment.json", {"temporal_integrity": {"status": "unverified"}})
    dates = ["2020-01-08", "2020-01-10", "2020-01-12", "2020-01-14", "2020-01-16"]
    counts_hash = put("counts.json", [{"proposed_base_date": d, "stocks": 1} for d in dates])
    nav = pd.DataFrame(
        [
            {"fund_code": f, "nav_date": d, "unit_nav": 1 + i / 100}
            for f in ("000001", "000002")
            for i, d in enumerate(pd.date_range("2020-01-01", periods=20))
        ]
    )
    nav.to_csv(tmp_path / "nav.csv", index=False)
    nav_hash = sha256((tmp_path / "nav.csv").read_bytes()).hexdigest()
    protocol_text = f'''
[source]
contract="source.toml"
contract_sha256="{source_hash}"
local_manifest="manifest.json"
assessment="assessment.json"
calendar_counts="counts.json"
calendar_counts_sha256="{counts_hash}"
temporal_integrity="unverified"
stocks=["000001"]
expected_base_dates=5
[availability]
mode="archive_assumption"
[cohort]
nav="nav.csv"
nav_sha256="{nav_hash}"
fund_codes=["000001","000002"]
first_base_date="2020-01-08"
last_base_date="2020-01-16"
last_target_date="2020-01-17"
reserved_from="2026-01-01"
[evaluation]
mode="development_only"
n_splits=2
min_train_dates=1
validation_dates=1
'''
    protocol_hash = put("protocol.toml", protocol_text)
    daily = [
        dict(
            base_nav_date=d,
            assumed_available_at=d + "T12:00:00+08:00",
            daily_text="合成原文",
            source_row_present=True,
        )
        for d in dates
    ]
    outputs = {
        "daily.jsonl": put("run/daily.jsonl", "\n".join(json.dumps(row) for row in daily)),
        "events.jsonl": put("run/events.jsonl", "synthetic events"),
        "dates.json": put("run/dates.json", dates),
    }
    put("run/preparation-freeze.json", {"synthetic": True})
    put(
        "run/preparation-result.json",
        dict(
            status="prepared_no_fit",
            audit=dict(complete_stream=True, files=[source_file]),
            protocol_sha256=protocol_hash,
            source_contract_sha256=source_hash,
            outputs=outputs,
        ),
    )
    protocol = tomllib.loads(protocol_text)
    protocol["cohort"]["existing_reserved_first_base_date"] = "2026-01-01"
    samples = driver.forum.build_samples(data, protocol)
    hash_frame = driver.forum.shared.experiment._frame_hash
    folds = driver.forum.shared.prototype.make_folds(
        samples, n_splits=2, min_train_dates=1, validation_dates=1
    )
    freeze = dict(
        protocol=protocol,
        model_samples_sha256=hash_frame(samples),
        preflight={
            "folds": [
                {"train_sha256": hash_frame(tr), "validation_sha256": hash_frame(va)}
                for tr, va in folds
            ]
        },
        frozen_sha256={
            str(p.relative_to(tmp_path)): sha256(p.read_bytes()).hexdigest()
            for p in tmp_path.rglob("*")
            if p.is_file()
        },
    )
    put("run/run-freeze.json", freeze)
    return data, freeze, put


def test_exact_frozen_handoff(sandbox):
    data, freeze, _ = sandbox
    samples, actual = driver.load_contract(data, protocol_path="protocol.toml")
    assert len(samples) == 10 and actual == freeze
    assert samples.target_nav_date.max() == pd.Timestamp("2020-01-17")


@pytest.mark.parametrize(
    "mutation",
    [
        "raw_bytes",
        "missing_code",
        "incomplete_audit",
        "missing_output",
        "wrong_sources",
        "challenged",
        "dates",
        "model_hash",
        "fold_hash",
    ],
)
def test_changed_or_incomplete_handoff_rejected(sandbox, mutation):
    data, freeze, put = sandbox
    if mutation == "raw_bytes":
        put("raw.xls", "changed")
    elif mutation == "missing_code":
        freeze["frozen_sha256"].pop("src/fund_research/emm_archive.py")
    elif mutation in ("incomplete_audit", "missing_output", "wrong_sources"):
        prepared = json.loads((data / "preparation-result.json").read_text())
        if mutation == "incomplete_audit":
            prepared["audit"]["complete_stream"] = False
        elif mutation == "missing_output":
            prepared["outputs"].pop("events.jsonl")
        else:
            prepared["audit"]["files"] = []
        freeze["frozen_sha256"]["run/preparation-result.json"] = put(
            "run/preparation-result.json", prepared
        )
    elif mutation == "challenged":
        freeze["frozen_sha256"]["assessment.json"] = put(
            "assessment.json", {"temporal_integrity": {"status": "challenged"}}
        )
    elif mutation == "dates":
        put("run/dates.json", ["2020-01-08"])
    elif mutation == "model_hash":
        freeze["model_samples_sha256"] = "wrong"
    else:
        freeze["preflight"]["folds"][0]["train_sha256"] = "wrong"
    put("run/run-freeze.json", freeze)
    with pytest.raises(ValueError):
        driver.load_contract(data, protocol_path="protocol.toml")


def test_injected_loader_preserves_partial_failure_and_prevents_rerun(sandbox, monkeypatch):
    data, _, _ = sandbox

    def fail(samples, contract, deadline, *, result_state):
        assert len(samples) == 10
        result_state.update(status="failed", candidates=[{"oof_predictions": [{"p_up": 0.4}]}])
        raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(driver.forum.shared, "evaluate", fail)
    with pytest.raises(RuntimeError, match="synthetic"):
        driver.main(data, protocol_path="protocol.toml")
    failure = json.loads((data / "failure.json").read_text())
    assert failure["partial_result"]["candidates"][0]["oof_predictions"] == [{"p_up": 0.4}]
    assert not (data / "result.json").exists()
    with pytest.raises(ValueError, match="已有运行"):
        driver.main(data, protocol_path="protocol.toml")
