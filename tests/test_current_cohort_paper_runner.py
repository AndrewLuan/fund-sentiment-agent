"""以冻结的临时合成来源验证当前基金模拟回放驱动的加载边界。

动态加载研究驱动并替换协议及输出路径；fixture 保存合成概率、净值、设置和代码
哈希，验证冻结身份与协议绑定、日期裁剪及禁止创建结果。参数化用例调整声明后
重冻，检验来源哈希、样本数、日期、基金、候选列和运行预算的独立拒绝条件。
测试只调用 load_inputs，使用临时目录，不执行回放、读取真实金融数据或联网。
"""

import importlib.util
import json
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "autoresearch/classic-261028-2237/run_current_cohort_paper_research.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("synthetic_cohort_paper_driver", SCRIPT)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    data = tmp_path / "run"
    data.mkdir()
    protocol = tmp_path / "protocol.toml"
    prob = tmp_path / "prob.json"
    nav = tmp_path / "nav.csv"
    settings = tmp_path / "settings.json"
    cases = [
        {
            "fund_code": "000001",
            "base_nav_date": "2025-03-03",
            "target_nav_date": "2025-03-04",
            "pooled_p_up": 0.7,
            "fund_p_up": 0.6,
            "constant_half": 0.5,
        }
    ]
    prob.write_text(json.dumps({"paired_cases": cases}))
    nav.write_text(
        "fund_code,nav_date,unit_nav,observed_at,source\n000001,2025-03-03,1,2026-01-02T00:00:00Z,synthetic\n000001,2025-03-04,2,2026-01-02T00:00:00Z,synthetic\n000001,2025-03-05,NOT_A_NUMBER,NOT_A_TIME,synthetic\n"
    )
    cfg = {
        "enabled": True,
        "initial_cash": 1000,
        "forecast_time": "20:30",
        "fund_codes": [
            {
                "code": "000001",
                "name": "fixture",
                "user_code": "000001",
                "rule_sources": ["synthetic"],
                "assumptions": [],
                "rules": {
                    "calendar": "XSHG",
                    "purchase_fee_rate": 0,
                    "redemption_fee_bands": [{"max_days": None, "fee_rate": 0}],
                    "confirmation_sessions": 1,
                    "redemption_available_sessions": 2,
                    "redemption_payment_sessions": 2,
                },
            }
        ],
    }
    settings.write_text(json.dumps(cfg))
    state = {
        "expected_cases": 1,
        "expected_target_dates": 1,
        "base_start": "2025-03-03",
        "last_target": "2025-03-04",
        "fund_codes": ["000001"],
        "cash": 1000,
        "max_seconds": 120,
        "pooled_column": "pooled_p_up",
        "prob_sha_override": None,
    }

    def freeze():
        def j(x):
            return json.dumps(x, ensure_ascii=False)

        fundcodes = ", ".join(j(c) for c in state["fund_codes"])
        protocol.write_text(
            f"""[source]\nprobabilities = {j(str(prob))}\nprobabilities_sha256 = {j(state["prob_sha_override"] or digest(prob))}\nnav = {j(str(nav))}\nnav_sha256 = {j(digest(nav))}\nsettings = {j(str(settings))}\nsettings_sha256 = {j(digest(settings))}\nfund_codes = [{fundcodes}]\nexpected_cases = {state["expected_cases"]}\nexpected_target_dates = {state["expected_target_dates"]}\nbase_start = {j(state["base_start"])}\nlast_target = {j(state["last_target"])}\ndevelopment_target_before = "2026-10-01"\n[simulation]\noutput = {j(str(data))}\nstarting_cash_each = {state["cash"]}\ncontrols = ["cash", "buy_hold"]\n[execution]\nmax_seconds = {state["max_seconds"]}\n[columns]\npooled_frequency = {j(state["pooled_column"])}\nfund_frequency = "fund_p_up"\nconstant_half = "constant_half"\n"""
        )
        required = [
            protocol,
            ROOT / "uv.lock",
            *list((ROOT / "src/fund_research").glob("*.py")),
            *list(SCRIPT.parent.rglob("*.py")),
        ]
        required = [p for p in required if "__pycache__" not in p.parts]
        files = {
            str(p if p.is_absolute() and p == protocol else p.relative_to(ROOT)): digest(p)
            for p in required
        }
        files.update({str(p): digest(p) for p in (prob, nav, settings)})
        payload = {
            "files": files,
            "method_id": sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        }
        (data / "run-freeze.json").write_text(json.dumps(payload))

    monkeypatch.setattr(driver, "DATA", data)
    monkeypatch.setattr(driver, "PROTOCOL", protocol)
    freeze()
    return driver, data, protocol, prob, nav, settings, state, freeze


def test_valid_load_preserves_probabilities_and_filters_future_before_numeric(rig):
    driver, data, _, _, nav, _, _, _ = rig
    before = nav.read_bytes()
    (history, rows, settings, protocol), freeze = driver.load_inputs()
    assert rows[0].probabilities == {
        "pooled_frequency": 0.7,
        "fund_frequency": 0.6,
        "constant_half": 0.5,
    }
    assert history["nav_date"].tolist() == ["2025-03-03", "2025-03-04"]
    assert (
        history["unit_nav"].tolist() == ["1", "2"]
        and history["observed_at"].tolist() == ["2026-01-02T00:00:00Z"] * 2
    )
    assert (
        nav.read_bytes() == before
        and settings.initial_cash == 1000
        and not (data / "replay").exists()
    )
    assert set(data.iterdir()) == {data / "run-freeze.json"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("expected_cases", 2),
        ("expected_target_dates", 2),
        ("base_start", "2025-03-02"),
        ("last_target", "2025-03-05"),
        ("fund_codes", ["000002"]),
        ("cash", 999),
        ("pooled_column", "wrong"),
        ("max_seconds", 119),
    ],
)
def test_frozen_protocol_mismatch_rejected_before_output(rig, field, value):
    driver, data, _, _, _, _, state, freeze = rig
    state[field] = value
    freeze()
    with pytest.raises((ValueError, KeyError)):
        driver.load_inputs()
    assert set(data.iterdir()) == {data / "run-freeze.json"}


def test_source_hash_disagrees_with_protocol(rig):
    driver, data, _, _, _, _, state, freeze = rig
    state["prob_sha_override"] = "a" * 64
    freeze()
    with pytest.raises(ValueError):
        driver.load_inputs()
    assert set(data.iterdir()) == {data / "run-freeze.json"}


def test_source_changed_after_freeze_rejected(rig):
    driver, data, _, prob, _, _, _, _ = rig
    prob.write_text('{"paired_cases":[]}')
    with pytest.raises(ValueError):
        driver.load_inputs()
    assert set(data.iterdir()) == {data / "run-freeze.json"}


def test_missing_frozen_code_rejected_even_if_identity_recomputed(rig):
    driver, data, _, _, _, _, _, _ = rig
    p = data / "run-freeze.json"
    d = json.loads(p.read_text())
    del d["files"]["src/fund_research/paper_replay.py"]
    d["method_id"] = sha256(json.dumps(d["files"], sort_keys=True).encode()).hexdigest()
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        driver.load_inputs()
    assert set(data.iterdir()) == {p}
