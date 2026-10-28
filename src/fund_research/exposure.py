"""按基金及信息截止时间选择调用者给定的整份持仓快照，不解析持仓内容。

ExposureRequest 固定基金、基础净值日期与带时区的截止时间；HoldingsSnapshot
保存报告期、可用时刻、版本身份和稳定字符串引用，并检查报告期不晚于可用日。
select_holdings_snapshots 复用 models 的契约和时间守卫，再用 pandas 连接、筛选、
排序与分组：先选最新报告期，再选该期最新可用版本，最后原样返回持仓引用。
请求键、版本身份及同报告期同可用时刻的冲突均拒绝，所有输入的时间质疑均阻断。
返回按请求原顺序的 JSON 兼容字典列表；没有可用快照时保留 unknown 和 None。
selected_snapshot 仅表示选择成功，不认证公告版本、披露范围或实体映射。
来源清单仍负责公告精度、可用时间假设、真实获取时间和报告绑定；本模块不读取
引用、不合并证券行、不制造空文本，也没有文件、网络、训练、账本或配置副作用。
"""

from datetime import date
from typing import Self
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import AwareDatetime, Field, TypeAdapter, model_validator

from .models import FundCode, Nonempty, Record, TemporalIntegrity, check_temporal_integrity


class ExposureRequest(Record):
    """一条基金日期查询；截止时刻必须带时区，基础日期仅用于保留样本键。"""

    fund_code: FundCode
    base_nav_date: date
    cutoff_at: AwareDatetime


class HoldingsSnapshot(Record):
    """整份已给定版本的最小选择字段；引用不被打开，缺时间核验保持 unverified。"""

    snapshot_id: Nonempty
    fund_code: FundCode
    report_period_end: date
    available_at: AwareDatetime
    holdings_ref: Nonempty
    temporal_integrity: TemporalIntegrity = Field(default_factory=TemporalIntegrity)

    @model_validator(mode="after")
    def period_not_after_availability(self) -> Self:
        if self.report_period_end > self.available_at.astimezone(ZoneInfo("Asia/Shanghai")).date():
            raise ValueError("report_period_end 不能晚于 available_at 的上海日期")
        return self


def select_holdings_snapshots(
    requests: list[ExposureRequest | dict],
    snapshots: list[HoldingsSnapshot | dict],
) -> list[dict]:
    """返回整快照身份及引用；先按报告期、再按可用时刻选择，不回填旧证券行。"""
    queries = TypeAdapter(list[ExposureRequest]).validate_python(requests)
    versions = TypeAdapter(list[HoldingsSnapshot]).validate_python(snapshots)
    check_temporal_integrity(
        [item.model_dump(mode="json") for item in versions], location="snapshots"
    )

    results = [
        {
            **item.model_dump(mode="json"),
            "snapshot_id": None,
            "selection_status": "unknown",
            "holdings_ref": None,
        }
        for item in queries
    ]
    left = pd.DataFrame([item.model_dump() for item in queries])
    right = pd.DataFrame([item.model_dump(exclude={"temporal_integrity"}) for item in versions])
    if queries:
        if left.duplicated(["fund_code", "base_nav_date"]).any():
            raise ValueError("请求键 fund_code/base_nav_date 不能重复")
        left["cutoff_at"] = pd.to_datetime(left["cutoff_at"], utc=True)
        left["_request_position"] = range(len(queries))
    if versions:
        if right["snapshot_id"].duplicated().any():
            raise ValueError("snapshot_id 不能重复")
        right["available_at"] = pd.to_datetime(right["available_at"], utc=True)
        if right.duplicated(["fund_code", "report_period_end", "available_at"]).any():
            raise ValueError("同基金、报告期和 available_at 存在不同快照版本")
    if not queries or not versions:
        return results

    candidates = left.merge(right, on="fund_code", how="inner", sort=False)
    eligible = candidates.loc[candidates["available_at"] <= candidates["cutoff_at"]]
    selected = (
        eligible.sort_values(["_request_position", "report_period_end", "available_at"])
        .groupby("_request_position", sort=False)
        .tail(1)
    )
    for position, identity, reference in selected[
        ["_request_position", "snapshot_id", "holdings_ref"]
    ].itertuples(index=False, name=None):
        results[position].update(
            snapshot_id=identity, selection_status="selected_snapshot", holdings_ref=reference
        )
    return results
