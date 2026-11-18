"""离线读取证监会已保存响应及请求元数据，输出公告解析结果。

main 接收原始 body、采集元数据 JSON 和显式请求基金代码，核对 HTTP 方法和状态，
再调用 csrc_discovery.parse_directory 验证哈希、查询身份并输出 JSON。
采集元数据沿用既存研究记录字段；该入口不发起网络请求、不写文件，失败返回 2。
来源真实性和覆盖状态由解析器保留为 unknown。
"""

import argparse
import json
import sys
from pathlib import Path

from .csrc_discovery import parse_directory


def main(argv=None):
    parser = argparse.ArgumentParser(description="离线解析已保存的证监会公告查询响应")
    parser.add_argument("body", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--fund-code", required=True)
    args = parser.parse_args(argv)
    try:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        if metadata["method"] != "GET" or metadata["status"] != 200:
            raise ValueError("a successful GET response is required")
        result = parse_directory(
            args.body.read_bytes(),
            requested_fund_code=args.fund_code,
            endpoint=metadata["url"],
            parameters=metadata["parameters"],
            observed_at=metadata["completed_at"],
            sha256=metadata["sha256"],
        )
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
