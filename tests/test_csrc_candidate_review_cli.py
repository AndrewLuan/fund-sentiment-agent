"""核验证监会候选审阅离线 CLI 的 schema 与错误输出。"""

import json

from fund_research.csrc_candidate_review_cli import main


def test_schema_and_errors(tmp_path, capsys):
    assert main(["--schema"]) == 0
    assert "manifest_args" in json.loads(capsys.readouterr().out)["required"]
    path = tmp_path / "input.json"
    for content in ("[1]", "{}", "invalid"):
        path.write_text(content)
        assert main([str(path)]) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert json.loads(captured.err)["status"] == "failed"
