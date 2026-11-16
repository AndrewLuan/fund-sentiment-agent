"""官方公告开发发现入口：逐页持久化原件并输出状态。

输出目录及其全部祖先由调用者控制。覆盖与公告份额适用性保持 unknown。
明确执行命令才会发起请求；预算约束采集，解析与持久化的耗时另计。
"""

import argparse
import json
import sys
from pathlib import Path

from .official_announcement_discovery import discover
from .official_announcement_sink import capture_sink


def run(
    *,
    output_dir,
    site,
    fund_code,
    pages,
    max_pages,
    total_seconds,
    page_seconds,
    max_bytes,
    connect_timeout,
    read_timeout,
    user_agent,
):
    """执行显式配置的发现并返回逐页状态及已确认持久化路径。"""
    if not user_agent or any(ord(c) < 32 or ord(c) > 126 for c in user_agent):
        raise ValueError("a printable nonempty user agent is required")
    root = Path(output_dir)
    save = None
    paths = []

    def persist(record):
        nonlocal save
        try:
            if save is None:
                root.mkdir(parents=True, exist_ok=True)
                save = capture_sink(root)
            path = save(record)
        except Exception:
            paths.append(None)
            raise
        paths.append(str(path.resolve()))

    result = discover(
        site=site,
        fund_code=fund_code,
        pages=pages,
        max_pages=max_pages,
        total_seconds=total_seconds,
        page_seconds=page_seconds,
        max_bytes=max_bytes,
        timeout=(connect_timeout, read_timeout),
        user_agent=user_agent,
        capture_sink=persist,
    )
    captured = iter(paths)
    rows = []
    for page in result["pages"]:
        path = next(captured) if "fetch" in page else None
        rows.append(
            dict(
                page=page["page"],
                status=page["status"],
                reason=page.get("reason"),
                capture_path=path,
                capture_status=page.get("capture_status"),
                coverage_status="unknown",
            )
        )
    return dict(site=site, fund_code=fund_code, coverage_status="unknown", pages=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="发现官方公告目录并留存逐页原件")
    parser.add_argument("--site", required=True, choices=("huaan", "bosera", "zofund"))
    parser.add_argument("--fund-code", required=True)
    parser.add_argument("--page", type=int, action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-pages", type=int, required=True)
    parser.add_argument("--total-seconds", type=float, required=True)
    parser.add_argument("--page-seconds", type=float, required=True)
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument("--connect-timeout", type=float, required=True)
    parser.add_argument("--read-timeout", type=float, required=True)
    parser.add_argument("--user-agent", required=True)
    args = parser.parse_args(argv)
    options = vars(args)
    options["pages"] = options.pop("page")
    try:
        result = run(**options)
    except (ValueError, OSError) as exc:
        print(
            json.dumps(
                dict(
                    status="failed",
                    reason=f"{type(exc).__name__}: {exc}",
                    coverage_status="unknown",
                ),
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if all(page["status"] == "parsed" for page in result["pages"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
