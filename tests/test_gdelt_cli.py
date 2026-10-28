"""验证本地归档审计的 CLI 失败语义与输出交接。

使用临时合成 ZIP 和 Typer runner，检查坏行导致非零退出但诊断仍完整落盘，
重复新闻不被删除，已有目录不能覆盖；不访问网络、不读取行情或训练模型。
"""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from typer.testing import CliRunner

from fund_research.cli import app


def test_partial_audit_exports_valid_duplicates_and_rejects_without_overwrite(tmp_path):
    archive = tmp_path / "sample.zip"
    row = "\t".join(["20150701120000-T1", *(["value"] * 26)]) + "\n"
    with ZipFile(archive, "w") as handle:
        handle.writestr("20150701120000.translation.gkg.csv", row + "short\trow\n" + row)
    destination = tmp_path / "audit"
    config = Path(__file__).resolve().parents[1] / "config" / "project.toml"
    arguments = [
        "--config",
        str(config),
        "audit-gdelt",
        str(archive),
        "--destination",
        str(destination),
    ]
    response = CliRunner().invoke(app, arguments)
    assert response.exit_code == 1, response.output
    output = json.loads(response.stdout)
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest == output["manifest"]
    assert manifest["status"] == "partial"
    assert manifest["valid_record_count"] == 2
    assert manifest["rejected_physical_line_count"] == 1
    rows = pd.read_csv(destination / "valid-records.csv")
    assert len(rows) == 2 and rows.iloc[0].equals(rows.iloc[1])
    rejects = json.loads((destination / "rejects.json").read_text())
    assert rejects[0]["line"] == 2
    assert "short\trow" in rejects[0]["csv_line"]
    for name, digest in manifest["exports_sha256"].items():
        assert sha256((destination / name).read_bytes()).hexdigest() == digest
    before = {path.name: path.read_bytes() for path in destination.iterdir()}
    retry = CliRunner().invoke(app, arguments)
    assert retry.exit_code != 0
    assert {path.name: path.read_bytes() for path in destination.iterdir()} == before
