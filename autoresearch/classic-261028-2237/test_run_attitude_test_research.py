"""官方测试适配入口的同步合成验证；不下载或读取真实测试集。

fixture 构造已绑定的最小来源、回执和协议；验证有效交接，以及冻结重建后仍不能
用另一下载来源或另一模型参数冒充原方案。main 的运行保护复用开发入口已有测试。
"""

import json
from hashlib import sha256
from pathlib import Path

import pytest
import run_attitude_test_research as driver


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    original = Path(driver.ROOT / driver.PROTOCOL).read_text()
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    data = tmp_path / "data/research/attitude-official-test"
    monkeypatch.setattr(driver, "DATA", data)
    train = b"title,label\ndown,0\nup,1\nquestion,2\n"
    test = b"title,label\nother,1\n"
    protocol = original.replace(
        "77a0620866ac74014cb016aca311fce94dd1fb0962f7f3e8a131bb4268da33cb",
        sha256(train).hexdigest(),
    )
    prefix = "data/research/attitude-official-test"
    files = {
        driver.PROTOCOL: protocol.encode(),
        "src/fund_research/attitude.py": b"synthetic code",
        "autoresearch/classic-261028-2237/run_attitude_research.py": b"synthetic code",
        "autoresearch/classic-261028-2237/run_attitude_test_research.py": b"synthetic code",
        "data/research/investor-dataset-discovery/guba-title/train.csv": train,
        f"{prefix}/test.csv": test,
    }

    def save(*, wrong_url=False, changed_parameter=False):
        text = protocol.replace("min_df = 2", "min_df = 3") if changed_parameter else protocol
        files[driver.PROTOCOL] = text.encode()
        values = {
            "protocol-before-download.json": {
                "protocol_sha256": sha256(text.encode()).hexdigest(),
                "protocol_text": text,
                "official_test_downloaded_or_read": False,
            },
            "source-receipt.json": {
                "url": "https://wrong.example/test.csv"
                if wrong_url
                else (
                    "https://huggingface.co/datasets/HikasaHana/eastmoney_guba_title/resolve/"
                    "78db6595a14181fa6a8ab6c2902f2de719c61ca0/test.csv"
                ),
                "http_status": 200,
                "sha256": sha256(test).hexdigest(),
                "bytes": len(test),
            },
            "preflight.json": {"train_rows": 3, "test_rows": 1},
        }
        for name, value in values.items():
            files[f"{prefix}/{name}"] = json.dumps(value).encode()
        for name, raw in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        (data / "run-freeze.json").write_text(
            json.dumps(
                {
                    "method_id": "synthetic",
                    "files": {name: sha256(raw).hexdigest() for name, raw in files.items()},
                }
            )
        )

    save()
    return save


def test_valid_source_handoff(frozen):
    (train, test), freeze = driver.load_samples()
    assert train.title.tolist() == ["down", "up", "question"]
    assert test.title.tolist() == ["other"]
    assert freeze["method_id"] == "synthetic"


def test_other_download_source_rejected_even_if_refrozen(frozen):
    frozen(wrong_url=True)
    with pytest.raises(ValueError, match="回执"):
        driver.load_samples()


def test_retuned_parameter_rejected_even_if_refrozen(frozen):
    frozen(changed_parameter=True)
    with pytest.raises(ValueError, match="参数"):
        driver.load_samples()
