# 功能概述：把已有净值快照投影为可追溯的仪表盘历史报告。
# 主要职责：build_market_history 复用规范 CSV 解析，按获取时间选择净值版本；
# history_window 展开自然日，保留缺失和冲突，给出相邻已保存净值的涨跌。
# 代码库关系：报告生成端提供原始快照 bytes；dashboard 页面只消费已保存 JSON。
# 输入输出与副作用：纯函数，返回 JSON 可序列化对象；不读写文件或请求行情。

from datetime import date, timedelta

from .nav_snapshot_csv import parse_nav_snapshot_csv

SCHEMA = "dashboard_market_history_v1"
WATCHED_FUNDS = ("003096", "022653", "023520")


def build_market_history(snapshots, *, now, fund_codes=WATCHED_FUNDS):
    """保留快照身份与全部版本；相同获取时刻的矛盾值保持冲突。"""
    versions, sources, errors = {}, [], []
    for payload, source_path in snapshots:
        try:
            parsed = parse_nav_snapshot_csv(payload, now=now)
        except (ValueError, TypeError, ArithmeticError) as exc:
            errors.append({"source_path": str(source_path), "error": str(exc)})
            continue
        identity = {
            "source_path": str(source_path),
            "snapshot_sha256": parsed["snapshot_sha256"],
            "parser_id": parsed["parser_id"],
            "pandas_version": parsed["pandas_version"],
        }
        sources.append(identity)
        for row in parsed["history"].itertuples(index=False):
            if row.fund_code not in fund_codes:
                continue
            key = (row.fund_code, row.nav_date.isoformat())
            versions.setdefault(key, []).append(
                {
                    **identity,
                    "unit_nav": float(row.unit_nav),
                    "observed_at": row.observed_at.isoformat(),
                    "source": row.source,
                }
            )
    points = []
    for (fund_code, nav_date), rows in sorted(versions.items()):
        rows.sort(key=lambda row: (row["observed_at"], row["snapshot_sha256"], row["source_path"]))
        latest = [row for row in rows if row["observed_at"] == rows[-1]["observed_at"]]
        conflict = len({row["unit_nav"] for row in latest}) > 1
        points.append(
            {
                "fund_code": fund_code,
                "nav_date": nav_date,
                **rows[-1],
                "unit_nav": None if conflict else rows[-1]["unit_nav"],
                "status": "conflict" if conflict else "available",
                "versions": rows,
            }
        )
    return {
        "schema": SCHEMA,
        "generated_at": now.isoformat(),
        "status": "partial" if errors else "available",
        "unit": "CNY_per_fund_unit",
        "return_basis": "current_unit_nav / previous_saved_unit_nav - 1",
        "sources": sources,
        "errors": errors,
        "points": points,
    }


def history_window(history, fund_code, start, end):
    """窗口首日保留窗口之前的比较基准；自然日缺口保持空值。"""
    if start > end:
        raise ValueError("开始日期须早于或等于结束日期")
    if (end - start).days > 36525:
        raise ValueError("日期范围最多为100年")
    if not isinstance(history, dict) or history.get("schema") != SCHEMA:
        raise ValueError("历史净值报告格式待更新")
    rows = history.get("points")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("历史净值记录格式错误")
    selected = sorted(
        (row for row in rows if row.get("fund_code") == fund_code),
        key=lambda row: row.get("nav_date", ""),
    )
    lookup, previous = {}, None
    for row in selected:
        day = date.fromisoformat(row["nav_date"])
        if day in lookup:
            raise ValueError("历史净值日期重复")
        value = row.get("unit_nav")
        if row.get("status") == "available":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 < value < float("inf")
            ):
                raise ValueError("历史单位净值必须为正的有限数")
            current = dict(row)
            current["previous_nav_date"] = previous["nav_date"] if previous else None
            current["daily_return"] = value / previous["unit_nav"] - 1 if previous else None
            previous = row
        else:
            current = {**row, "unit_nav": None, "daily_return": None, "previous_nav_date": None}
            previous = None
        lookup[day] = current
    result = []
    day = start
    while day <= end:
        result.append(
            lookup.get(day)
            or dict(
                fund_code=fund_code,
                nav_date=day.isoformat(),
                status="missing",
                unit_nav=None,
                daily_return=None,
                previous_nav_date=None,
                observed_at=None,
            )
        )
        day += timedelta(days=1)
    return result
