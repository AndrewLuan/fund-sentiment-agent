"""定义基金研究的数据契约，由 Pydantic 负责解析、字段约束和 JSON 序列化。

SearchResult/SearchRunInput 描述调用者看到的检索结果、执行时间、状态与可选方法；
重复查询与 URL 原样保留，结果列表不声明全网数量或完整召回，SearchRun 增加账本身份与登记时间。
raw_response 可保存不改写的工具返回字符串，按严格 UTF-8 限制为 1 MiB；空字符串不等于未提供。
MAX_RAW_RESPONSE_BYTES 固定该上限；SearchRun 复核文本、SHA256 和字节数一致，旧记录缺字段为 None。
这些指纹只描述工具返回文本，不是网页或 HTTP 原始响应体；不解析文本或自动生成结果列表。
EvidenceInput 保存来源与显式提供的原文，可选检索 UUID/结果序号必须成对填写；关联本身不证明
正文已阅读，摘要证据须由调用者明确标明。ForecastInput 固定目标、截止时间、方法和可选舆情快照引用；
sentiment_snapshot_ids 默认空列表兼容旧预测，指定后由 Ledger 校验来源，不能重复。
ContextAdjustment 显式保存有界候选的基线预测、概率调整和方向支持声明；ForecastInput
可选 context_adjustment 由 context_adjustment 模块按登记的方法策略核验，旧记录沿用空值。
Evidence、Forecast、Method、Outcome 增加由账本生成的时间和身份，调用者不能回写历史。
新前向 Forecast 固定净值解析器、依赖源码及运行环境；旧预测缺字段时保持未知。
Outcome 可选结算输入绑定保留登记身份与幂等请求；旧记录缺字段沿用 None。
EvidenceProvenance通过可选字段保存SourceAuthor、SourceTime、源帖子ID、正文范围、
引用文字和来源指纹，旧证据缺字段时为None。SourceTime仅保留源端日期文字及角色，
SourceRepresentation保留工具明确声明的重写摘要及其原URL，不将摘要认证为原页正文。
不转为published_at或observed_at；引用文字必须在content中出现，但不认证其作者或
每次出现的位置。指纹由调用者提供，不表示账本自行下载或核验了原文件。
method_content_id 统一计算方法内容身份，供登记、事前计划和前向来源校验复用。
ArchiveCaseWindow 固定单例档案开发的基准日、目标日及显式目标上限；默认2026年前，
扩展上限为2026-10-01，供案例运行与累计回顾共同保护已声明的留出范围。
Settings/load_settings 读取项目 TOML，限制工具只在当前 Codex 内使用非 LLM 能力。
Schedule 允许记录已授权的Codex日程状态；该字段本身不启动任何后台任务。
所有时间必须有时区；净值日期与公布时间分开，日期相邻性由结算模块依据输入行情检查。
本文件无网络和持久化副作用；ledger/cli 使用这些类型，实验结果采用 JSON 字典存档。
TemporalIntegrity 记录显式的来源时间质疑；check_temporal_integrity 检查嵌套清单中
同名字段，阻断 challenged/rejected，不改写原文、不访问证据引用。缺字段只表示未验证，
不是认可来源；Method 仍可登记问题，登记本身不能解除来源状态。
"""

import json
import tomllib
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    JsonValue,
    PositiveFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

FundCode = Annotated[str, Field(pattern=r"^\d{6}$")]
Nonempty = Annotated[str, Field(min_length=1)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
MAX_RAW_RESPONSE_BYTES = 1024 * 1024


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TemporalIntegrity(Record):
    """显式的来源时间判断；没有可信状态，也不自动判定内容与日期是否相符。"""

    status: Literal["unverified", "challenged", "rejected"] = "unverified"
    reason: StrictStr = ""
    evidence_refs: list[StrictStr] = Field(default_factory=list)

    @field_validator("evidence_refs")
    @classmethod
    def nonblank_references(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("temporal_integrity.evidence_refs 不能包含空白引用")
        return values

    @model_validator(mode="after")
    def blocked_status_has_evidence(self) -> Self:
        if self.status != "unverified" and (not self.reason.strip() or not self.evidence_refs):
            raise ValueError("challenged/rejected 必须提供非空 reason 和 evidence_refs")
        return self


def check_temporal_integrity(value: object, *, location: str = "source") -> None:
    """检查 dict/list 中显式 temporal_integrity 字段；原始声明保留，不读取引用。"""
    if isinstance(value, dict):
        if "temporal_integrity" in value:
            try:
                state = TemporalIntegrity.model_validate(value["temporal_integrity"], strict=True)
            except ValueError as exc:
                raise ValueError(f"{location}.temporal_integrity 无效: {exc}") from exc
            if state.status != "unverified":
                raise ValueError(
                    f"{location}.temporal_integrity={state.status}，来源时间判断阻止研究: "
                    f"{state.reason}; evidence_refs={state.evidence_refs}"
                )
        for key, child in value.items():
            if key != "temporal_integrity":
                check_temporal_integrity(child, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            check_temporal_integrity(child, location=f"{location}[{index}]")


class SearchResult(Record):
    url: HttpUrl
    title: str = ""
    snippet: str = ""


class SearchRunInput(Record):
    provider: Nonempty
    query: Nonempty
    started_at: AwareDatetime
    completed_at: AwareDatetime
    outcome: Literal["completed", "partial", "failed"]
    results: list[SearchResult]
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    error: str | None = None
    method_id: Nonempty | None = None
    raw_response: StrictStr | None = Field(
        default=None,
        description="工具返回的完整字符串；严格 UTF-8 最多 1 MiB，不是网页或 HTTP 原始响应体",
    )

    @field_validator("raw_response")
    @classmethod
    def raw_response_utf8(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                raw = value.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "raw_response 必须能严格编码为 UTF-8，不能包含非法 surrogate"
                ) from exc
            if len(raw) > MAX_RAW_RESPONSE_BYTES:
                raise ValueError("raw_response UTF-8 字节数不能超过 1 MiB")
        return value

    @model_validator(mode="after")
    def execution_contract(self) -> Self:
        if not self.provider.strip() or not self.query.strip():
            raise ValueError("检索 provider 和 query 不能仅为空白")
        if self.started_at > self.completed_at:
            raise ValueError("检索开始时间不能晚于完成时间")
        if self.outcome == "completed":
            if self.error is not None:
                raise ValueError("completed 检索不能带 error")
        elif not self.error or not self.error.strip():
            raise ValueError("partial/failed 检索必须提供非空 error 或说明")
        if self.outcome == "failed" and self.results:
            raise ValueError("failed 检索不能包含结果；部分输出应使用 partial")
        return self


class SearchRun(SearchRunInput):
    search_run_id: UUID
    recorded_at: AwareDatetime
    raw_response_sha256: Annotated[StrictStr, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    raw_response_bytes: Annotated[StrictInt, Field(ge=0, le=MAX_RAW_RESPONSE_BYTES)] | None = None

    @model_validator(mode="after")
    def recording_order(self) -> Self:
        if self.completed_at > self.recorded_at:
            raise ValueError("检索完成时间不能晚于账本登记时间")
        if self.raw_response is None:
            if self.raw_response_sha256 is not None or self.raw_response_bytes is not None:
                raise ValueError("未提供 raw_response 时，文本指纹和字节数必须为 None")
        else:
            raw = self.raw_response.encode("utf-8", errors="strict")
            if self.raw_response_sha256 != sha256(
                raw
            ).hexdigest() or self.raw_response_bytes != len(raw):
                raise ValueError("raw_response 与文本 SHA256 或字节数不一致")
        return self


class SourceAuthor(Record):
    name: StrictStr | None = None
    source_id: StrictStr | None = None
    href: StrictStr | None = None


class SourceTime(Record):
    role: Literal["publication", "modification", "unspecified", "unknown"]
    text: StrictStr
    title: StrictStr | None = None


class SourceRepresentation(Record):
    kind: Literal["rewritten_summary"]
    original_url: HttpUrl


class EvidenceProvenance(Record):
    source_record_id: StrictStr | None = None
    author: SourceAuthor | None = None
    source_times: list[SourceTime] = Field(default_factory=list)
    content_scope: Literal["body", "excerpt", "search_snippet", "metadata", "unknown"] = "unknown"
    source_representation: SourceRepresentation | None = None
    quoted_texts: list[Annotated[StrictStr, Field(min_length=1)]] = Field(default_factory=list)
    source_bytes_sha256: Annotated[StrictStr, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    serialized_fragment_sha256: Annotated[StrictStr, Field(pattern=r"^[a-f0-9]{64}$")] | None = None


class EvidenceInput(Record):
    url: HttpUrl
    content: Nonempty
    observed_at: AwareDatetime
    published_at: AwareDatetime | None = None
    title: str = ""
    query: Nonempty
    related_funds: list[FundCode] = Field(default_factory=list)
    source_kind: str = "web"
    search_run_id: UUID | None = None
    search_result_index: Annotated[StrictInt, Field(ge=0)] | None = None
    provenance: EvidenceProvenance | None = None

    @model_validator(mode="after")
    def publication_order(self) -> Self:
        if self.published_at and self.published_at > self.observed_at:
            raise ValueError("发布时间不能晚于获取时间；无法确认时保留 null")
        if (self.search_run_id is None) != (self.search_result_index is None):
            raise ValueError("search_run_id 与 search_result_index 必须同时提供或同时为空")
        if self.provenance and any(
            text not in self.content for text in self.provenance.quoted_texts
        ):
            raise ValueError("provenance.quoted_texts 必须逐字出现在证据 content 中")
        return self


class Evidence(EvidenceInput):
    evidence_id: str
    recorded_at: AwareDatetime


def method_content_id(
    *, name: str, hypothesis: str, files: dict[str, str], parent_method_id: str | None = None
) -> str:
    """保持既有 UTF-8 JSON 编码与内容哈希，兼容已登记方法。"""
    identity = dict(
        name=name, hypothesis=hypothesis, files=files, parent_method_id=parent_method_id
    )
    return sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class ArchiveCaseWindow(Record):
    base_date: date
    target_date: date
    development_target_before: date = date(2026, 1, 1)

    @model_validator(mode="after")
    def bounded_development(self) -> Self:
        if not (
            self.base_date < self.target_date < self.development_target_before
            and self.development_target_before <= date(2026, 10, 1)
        ):
            raise ValueError("目标日期范围非法：须在声明的开发上限之前，上限最多为2026-10-01")
        return self


class Method(Record):
    method_id: str
    name: Nonempty
    hypothesis: Nonempty
    parent_method_id: str | None = None
    files: dict[str, str]
    recorded_at: AwareDatetime


class ContextAdjustment(Record):
    baseline_prediction_id: Nonempty
    delta: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False, strict=True)]
    support: Literal["directional", "insufficient"]


class ForecastInput(Record):
    fund_code: FundCode
    base_nav_date: date
    target_nav_date: date
    information_cutoff: AwareDatetime
    deadline: AwareDatetime
    p_up: Probability
    predicted_return: float | None = None
    method_id: Nonempty
    evidence_ids: list[str] = Field(default_factory=list)
    sentiment_snapshot_ids: list[Nonempty] = Field(default_factory=list)
    context_adjustment: ContextAdjustment | None = None
    data_snapshot_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    rationale: Nonempty
    mode: Literal["forward", "replay"] = "forward"

    @model_validator(mode="after")
    def dates(self) -> Self:
        if self.target_nav_date <= self.base_nav_date:
            raise ValueError("目标净值日期必须晚于基准日期")
        if self.information_cutoff > self.deadline:
            raise ValueError("信息截止时间不能晚于预测截止时间")
        if len(set(self.sentiment_snapshot_ids)) != len(self.sentiment_snapshot_ids):
            raise ValueError("sentiment_snapshot_ids 不能重复")
        return self


class ForecastSnapshotParser(Record):
    """登记时观察到的解析器身份；磁盘源码与已加载函数的对应关系未知。"""

    parser_id: Nonempty
    source_sha256: dict[str, Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]]
    pandas_version: Nonempty
    numpy_version: Nonempty
    python_version: Nonempty
    runtime_source_equivalence: Literal["unknown"] = "unknown"


class Forecast(ForecastInput):
    prediction_id: str
    issued_at: AwareDatetime
    late: bool
    snapshot_parser: ForecastSnapshotParser | None = None


class SettlementProvenance(Record):
    """已登记结算输入的同条结果绑定，不认证上游来源或运行时代码。"""

    request_id: Annotated[str, Field(min_length=1, max_length=200)]
    request_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    registration_id: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    registration_event_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    snapshot_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    parser_id: Nonempty
    input_persisted_at: AwareDatetime
    source_authentication: Literal["unknown"] = "unknown"
    runtime_source_equivalence: Literal["unknown"] = "unknown"
    registration_order_status: Literal["unknown"] = "unknown"
    change_reason: Literal["initial", "first_settlement", "observed_input_change", "event_update"]
    event_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Outcome(Record):
    outcome_id: str
    prediction_id: str
    recorded_at: AwareDatetime
    status: Literal["pending", "settled"]
    previous_outcome_id: str | None = None
    base_nav: PositiveFloat | None = None
    target_nav: PositiveFloat | None = None
    actual_return: float | None = None
    observed_at: AwareDatetime
    source: Nonempty
    event_flags: list[str] = Field(default_factory=list)
    event_status: Literal["not_checked", "checked"] = "not_checked"
    settlement_provenance: SettlementProvenance | None = None


class SettlementObservation(Record):
    """与旧结果或不同解析器的单次比较，不自动进入预测评分。"""

    observation_id: Nonempty
    request_id: Annotated[str, Field(min_length=1, max_length=200)]
    request_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    prediction_id: Nonempty
    prior_outcome_id: Nonempty
    registration_id: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    registration_event_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    reason: Literal[
        "legacy_comparison_unknown",
        "parser_reevaluation",
        "unchanged_values_new_input",
        "nav_version_order_unknown",
        "missing_target",
        "pending_no_change",
    ]
    candidate: dict[str, JsonValue]
    recorded_at: AwareDatetime
    event_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Runtime(Record):
    host: Literal["codex", "dot"] = "codex"
    llm_execution: Literal["current_codex_session", "current_dot_session"] = "current_codex_session"
    additional_llm_calls: Literal[False] = False
    nested_agent_cli: Literal[False] = False
    local_non_llm_training: bool = True


class Targets(Record):
    fund_codes: list[FundCode] = Field(default_factory=list)
    horizon: Literal["next_fund_valuation_date"] = "next_fund_valuation_date"
    target: Literal["official_unit_nav_return"] = "official_unit_nav_return"


class Schedule(Record):
    enabled: bool = False
    forecast_time: str = ""
    evidence_cutoff_time: str = ""


class Research(Record):
    collection: Literal["broad_web"] = "broad_web"
    deduplication_required: Literal[False] = False
    retain_repeated_mentions: Literal[True] = True
    max_candidates_per_run: Annotated[int, Field(ge=1)] = 3
    max_local_experiment_seconds: Annotated[int, Field(ge=1)] = 1200
    primary_metric: Literal["brier_score"] = "brier_score"
    secondary_metrics: list[str] = ["direction_accuracy", "return_mae", "forecast_coverage"]


class Storage(Record):
    root: str = "data"


class Settings(Record):
    project: dict
    runtime: Runtime = Field(default_factory=Runtime)
    targets: Targets = Field(default_factory=Targets)
    schedule: Schedule = Field(default_factory=Schedule)
    research: Research = Field(default_factory=Research)
    evaluation: dict = Field(default_factory=dict)
    adapters: dict = Field(default_factory=dict)
    storage: Storage = Field(default_factory=Storage)


def load_settings(path: Path) -> Settings:
    """解析 TOML；配置错误直接报错，不静默替换基金或运行模式。"""
    with path.open("rb") as handle:
        return Settings.model_validate(tomllib.load(handle))
