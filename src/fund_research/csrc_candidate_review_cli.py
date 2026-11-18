"""从 JSON 输入离线核对证监会候选的人工审阅准备情况。

main 读取调用方控制的 JSON，交给 csrc_candidate_review 检查并输出结果；
--schema 输出输入结构。该入口不联网、不写账本或结果文件，错误输出到 stderr。
原件路径及哈希、时间声明和语义边界由底层核对函数处理。
"""

import argparse
import json
import sys
from pathlib import Path

from .csrc_candidate_review import inspect_candidate_review

_REF = {
    "type": "object",
    "required": ["path", "sha256"],
    "properties": {"path": {"type": "string"}, "sha256": {"type": "string"}},
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "required": ["manifest_args", "position", "reviewed_at"],
    "additionalProperties": False,
    "properties": {
        "manifest_args": {
            "type": "object",
            "required": ["capture", "query_code", "target_share", "mapping_evidence"],
            "additionalProperties": False,
            "properties": {
                "capture": {
                    "type": "object",
                    "required": ["metadata", "body"],
                    "additionalProperties": False,
                    "properties": {"metadata": _REF, "body": _REF},
                },
                "query_code": {"type": "string"},
                "target_share": {
                    "type": "object",
                    "required": ["fund_code", "share_class"],
                    "additionalProperties": False,
                    "properties": {
                        "fund_code": {"type": "string"},
                        "share_class": {"type": "string"},
                    },
                },
                "mapping_evidence": {"type": "array", "items": _REF, "minItems": 1},
            },
        },
        "position": {"type": "integer", "minimum": 0},
        "reviewed_at": {"type": "string"},
        "share_location": {"type": ["string", "null"]},
        "association": {"type": ["string", "null"]},
        "announcement": {
            "type": ["object", "null"],
            "required": ["file", "url", "observed_at", "location"],
            "additionalProperties": False,
            "properties": {
                "file": _REF,
                "url": {"type": "string"},
                "observed_at": {"type": "string"},
                "location": {"type": "string"},
            },
        },
        "correction": {
            "type": ["object", "null"],
            "required": ["file", "location", "basis"],
            "additionalProperties": False,
            "properties": {
                "file": _REF,
                "location": {"type": "string"},
                "basis": {"type": "string"},
            },
        },
    },
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="离线核对证监会候选的审阅准备情况")
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("--schema", action="store_true")
    args = parser.parse_args(argv)
    if args.schema:
        if args.input is not None:
            parser.error("--schema does not accept an input file")
        print(json.dumps(SCHEMA, ensure_ascii=False))
        return 0
    if args.input is None:
        parser.error("input file required")
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("input must be an object")
        result = inspect_candidate_review(**data)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(
            json.dumps(
                {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
