"""保存可追溯的研究记录，并使用 pandas/scikit-learn 结算与评分。

Ledger 通过 filelock 序列化本地写入，通过 jsonlines 读取和追加检索、证据、方法、预测、
结果及实验；不实现数据库、调度器或模型。add_annotation 留存语义标注及修订，
可选 contexts 复用标注模型校验原句与绑定证据，保留未知字段及重复；只读报告亦核对
该引用，不自动补齐说话者、期限或条件，语境不参与已有数值特征计算。
experiment_report 在同一锁内读取实验与方法，调用 experiment_overview 生成只读索引，
不展开逐例预测、不跨任务排名、不将未自动采用解释为拒绝。
build_sentiment 固化显式标注生成的 CSV 与来源清单，不推断网页真实性。
sentiment_report 在同一锁内展开固定快照的原标注、理由与证据，复用 coverage 汇总
材料范围；核对 CSV、引用和所选输入截止，不重新聚合或替换为最新标注，不写账本。
快照可显式选择离散度特征；读取旧快照时，缺少可选选择字段沿用SnapshotInput默认值，
不回写旧清单，未知选择或缺少必填引用仍由同一模型拒绝。
add_search_run 追加每次调用者报告的检索，不去重或声称完整召回；可选方法须在执行前登记。
原始工具字符串 raw_response 原样保存，账本按严格 UTF-8 自行派生 SHA256/字节数并由存储模型
复核，不接受调用者填入派生值，不把该字符串称为网页原始响应；旧缺字段记录不回填。
add_evidence 在同一锁内核对检索 UUID、结果序号、URL、原查询和完成时间再追加，旧无引用
证据保持兼容；内容仍由调用者显式提供，检索结果存在不能证明其正文已阅读。
add_method 复用models.method_content_id固化方法文本身份；add_forecast 固化行情与显式舆情快照 ID，要求舆情所用证据
已列入请求，_validate_forecast_sentiment 核对账本关联、CSV 与有效时间，不自动改写请求。
消费快照时复核引用原文与标注/特征方法内容身份；历史预测的幂等返回保持原记录。
validate_forecast_dependencies 为应用模拟订单前在账本锁内只读复查预测方法、直接证据及快照依赖；
检查是调用时的本地记录核验，无法阻止不遵循账本锁的外部文件修改。
直接引用证据的非空基金标签须包含预测基金；空列表保留为调用者未声明关联。
add_forecast 可选 reject_late 在持锁追加前复核当前时钟，供有严格截止的批次使用。
新前向预测冻结净值解析器身份，结算与评分以同一契约读取预测快照；旧记录沿用旧读取。
显式有界候选在追加前调用context_adjustment核验基线引用、步长与概率；通用旧方法沿用原输入。
截止后完成确定性聚合可以使用，但前向预测的证据、标注和方法须在截止前可用。
settle 只追加净值结算/更正，缺失数据保持 pending；settle_registered 使用已登记的
不可变净值字节，在同一结果行绑定来源与请求；旧已结算结果比较另存，保持旧评分。
旧 settle(history) 保持原显式入口；它不会把调用者 DataFrame 认证为登记来源。
score 按方法和目标日期加权，分别报告准时、迟到、回放及事件状态，未给计划数量时
不声称预测覆盖率。账本损坏时读取报错，不跳过坏行、不自动修复或覆盖历史。
forecast_report 在同一文件锁内读取预测、最新结算与 score，输出原始依据、引用和
逐例对错／平方误差；未结算项保留未知，结算更正只改变新报告，不改写历史记录。
CLI 调用本模块；models 定义领域约束，market 生成规范历史行情，experiment 返回
可存档研究结果。validate_history 复用 experiment._date_column 的日期契约，拒绝
日内时间、时区与解析后的空日期，再转为 date；预测和结算不静默截断日期字段。
本地文件锁要求使用同一数据根目录；它不提供远端多主写入支持。
add_evaluation_plan/evaluation_review复用evaluation_plan完成事前登记和只读规则评审，
计划沿用同一锁、jsonlines及flush/fsync追加；相同内容返回原登记，规则满足后仍保留方法。
采集计划与覆盖审阅通过collection_review复用同锁追加账本；只读比较检查预测对齐。
"""

import os
import re
import stat
from collections.abc import Callable
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryFile
from uuid import uuid4
from zoneinfo import ZoneInfo

import jsonlines
import numpy as np
import pandas as pd
from filelock import FileLock
from pydantic import AwareDatetime, TypeAdapter
from sklearn.metrics import accuracy_score, brier_score_loss, mean_absolute_error

from .evaluation_plan import EvaluationPlanInput
from .experiment import _date_column
from .models import (
    Evidence,
    EvidenceInput,
    Forecast,
    ForecastInput,
    Method,
    Outcome,
    SearchRun,
    SearchRunInput,
    SettlementObservation,
    SettlementProvenance,
    method_content_id,
)
from .sentiment import Annotation, AnnotationInput, SnapshotInput, _index, build_snapshot


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def validate_history(history: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """校验已标准化的行情快照；不补缺失净值、不推测公告时间。"""
    columns = {"fund_code", "nav_date", "unit_nav", "observed_at", "source"}
    if not columns.issubset(history.columns):
        raise ValueError(f"行情缺少列：{sorted(columns - set(history.columns))}")
    data = history.copy()
    if data.empty:
        return data
    if (
        not data["fund_code"]
        .map(lambda x: isinstance(x, str) and len(x) == 6 and x.isdecimal())
        .all()
    ):
        raise ValueError("基金代码必须是六位字符串，读 CSV 时保留前导零")
    if data[list(columns)].isna().any().any():
        raise ValueError("行情必要字段不能缺失")
    data["nav_date"] = _date_column(data["nav_date"], "nav_date").dt.date
    # pandas 的 utc=True 会把无时区输入当 UTC，先逐项拒绝该歧义。
    stamps = data["observed_at"].map(pd.Timestamp)
    if any(x.tzinfo is None for x in stamps):
        raise ValueError("行情获取时间必须带时区")
    data["observed_at"] = pd.to_datetime(data["observed_at"], utc=True)
    data["unit_nav"] = pd.to_numeric(data["unit_nav"], errors="raise")
    if not np.isfinite(data["unit_nav"]).all() or (data["unit_nav"] <= 0).any():
        raise ValueError("单位净值必须是正的有限数")
    if (data["observed_at"] > now).any():
        raise ValueError("行情获取时间不能在未来")
    if (data["nav_date"] > data["observed_at"].dt.tz_convert("Asia/Shanghai").dt.date).any():
        raise ValueError("净值日期不能晚于获取日期")
    if data.duplicated(["fund_code", "nav_date"]).any():
        raise ValueError("同一快照内的基金净值日期不能重复；更正应提供新的快照")
    if not data["source"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("行情必须有来源")
    return data.sort_values(["fund_code", "nav_date"]).reset_index(drop=True)


class ForecastParserUnavailable(ValueError):
    """预测登记时冻结的解析环境当前不可用。"""


def _validate_forecast_parser_method(method, identity):
    definition = method.model_dump(include={"name", "hypothesis", "files", "parent_method_id"})
    if method_content_id(**definition) != method.method_id:
        raise ValueError("预测方法内容与身份哈希不一致")
    if method.name == "pooled_recent_up_frequency":
        for name, digest in identity["source_sha256"].items():
            content = method.files.get(name)
            if content is None or sha256(content.encode()).hexdigest() != digest:
                raise ValueError("预测方法与净值解析依赖不一致")


def _forecast_snapshot_history(ledger, prediction, now):
    """按预测已冻结的契约读取同一原字节；历史缺字段使用旧解析规则。"""
    payload = (ledger.root / "snapshots" / f"{prediction.data_snapshot_sha256}.csv").read_bytes()
    if sha256(payload).hexdigest() != prediction.data_snapshot_sha256:
        raise ValueError("归档快照哈希不符")
    if prediction.snapshot_parser is None:
        return validate_history(pd.read_csv(BytesIO(payload), dtype={"fund_code": str}), now)
    from . import nav_snapshot_csv
    from .settlement_input_registry import _source_material

    methods = [
        Method.model_validate(m)
        for m in ledger._read("methods")
        if m.get("method_id") == prediction.method_id
    ]
    if len(methods) != 1:
        raise ValueError("预测方法缺失或重复")
    frozen = prediction.snapshot_parser.model_dump(mode="json")
    _validate_forecast_parser_method(methods[0], frozen)
    try:
        _, current = _source_material()
    except (OSError, ValueError, AttributeError) as exc:
        raise ForecastParserUnavailable("预测快照解析环境不可用") from exc
    if current != frozen:
        raise ForecastParserUnavailable("预测快照解析环境与冻结身份不一致")
    parsed = nav_snapshot_csv.parse_nav_snapshot_csv(payload, now=now)
    if parsed["snapshot_sha256"] != prediction.data_snapshot_sha256:
        raise ValueError("归档快照哈希不符")
    return parsed["history"]


def _settlement_values(prediction, prior, data, known, event_flags, events_checked):
    """复用旧净值结算规则；缺少已结算目标时保留既有结果。"""
    rows = data[data.fund_code == prediction.fund_code]
    if rows.empty:
        raise ValueError("行情缺少目标基金，无法确认数据来源")
    known_dates = pd.concat([rows, known[known.fund_code == prediction.fund_code]])
    between = known_dates[
        (known_dates.nav_date > prediction.base_nav_date)
        & (known_dates.nav_date < prediction.target_nav_date)
    ]
    if not between.empty:
        raise ValueError("基准与目标之间存在其他净值日期，不是下一估值日")
    by_date = rows.set_index("nav_date")
    settled = (
        prediction.base_nav_date in by_date.index and prediction.target_nav_date in by_date.index
    )
    if not settled and prior and prior.status == "settled":
        return None
    used = (
        rows if not settled else by_date.loc[[prediction.base_nav_date, prediction.target_nav_date]]
    )
    base = float(by_date.loc[prediction.base_nav_date, "unit_nav"]) if settled else None
    target = float(by_date.loc[prediction.target_nav_date, "unit_nav"]) if settled else None
    flags = (
        prior.event_flags
        if prior and event_flags is None and not events_checked
        else event_flags or []
    )
    event_status = (
        prior.event_status
        if prior and event_flags is None and not events_checked
        else "checked"
        if events_checked
        else "not_checked"
    )
    return dict(
        prediction_id=prediction.prediction_id,
        status="settled" if settled else "pending",
        base_nav=base,
        target_nav=target,
        actual_return=target / base - 1 if settled else None,
        observed_at=used.observed_at.max().to_pydatetime(),
        source="; ".join(sorted(set(used.source))),
        event_flags=flags,
        event_status=event_status,
    )


def _sync_registered_settlement_logs(ledger, check_root):
    """同步现有结果和观察账本；保留半截、非普通文件及替换证据。"""
    from . import paired_portfolio_protocol as directories

    for name in ("outcomes", "settlement_observations", "settlement_observation_anchors"):
        path = ledger.root / f"{name}.jsonl"
        try:
            original = os.lstat(path)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(original.st_mode):
            raise ValueError("settlement log must be a regular file")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        try:
            before = os.fstat(fd)
            os.fsync(fd)
            if before.st_size:
                os.lseek(fd, -1, os.SEEK_END)
                if os.read(fd, 1) != b"\n":
                    raise ValueError("incomplete settlement log line")
            after, current = os.fstat(fd), os.lstat(path)

            def identity(item):
                return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns

            if not identity(original) == identity(before) == identity(after) == identity(current):
                raise ValueError("settlement log changed")
        finally:
            os.close(fd)
    directories._sync_ledger_directory(ledger)
    check_root()


def _registered_outcome_sha256(raw):
    """计算绑定结果自身的规范哈希，排除哈希字段本身。"""
    from . import paired_portfolio_protocol as directories

    body = dict(raw)
    body["settlement_provenance"] = {
        key: value for key, value in raw["settlement_provenance"].items() if key != "event_sha256"
    }
    return directories._digest(body)


def _observation_anchor_status(ledger, *, allow_pending=False):
    """核对观察及独立准备链；旧前缀与整份回滚的真实性保持未知。"""
    from . import paired_portfolio_protocol as directories

    rows = ledger._read("settlement_observations")
    anchors = ledger._read("settlement_observation_anchors")
    if not anchors:
        return {"status": "legacy_unknown", "legacy_count": len(rows), "anchors": [], "rows": rows}
    first = anchors[0]
    if not isinstance(first, dict):
        raise ValueError("invalid settlement observation anchor")
    legacy_count = first.get("legacy_count")
    if type(legacy_count) is not int or legacy_count < 0 or len(rows) < legacy_count:
        raise ValueError("settlement observation anchor legacy prefix mismatch")
    legacy_hash = directories._digest(rows[:legacy_count])
    previous = None
    previous_prepared = None
    now = ledger.clock()
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("settlement observation anchor clock must be timezone-aware")
    for index, anchor in enumerate(anchors):
        if not isinstance(anchor, dict) or set(anchor) != {
            "schema",
            "sequence",
            "legacy_count",
            "legacy_sha256",
            "previous_anchor_sha256",
            "observation",
            "prepared_at",
            "anchor_sha256",
        }:
            raise ValueError("invalid settlement observation anchor")
        try:
            prepared = datetime.fromisoformat(anchor["prepared_at"])
            observation = SettlementObservation.model_validate(anchor["observation"])
            valid_time = (
                prepared.utcoffset() is not None and observation.recorded_at <= prepared <= now
            )
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("invalid settlement observation anchor") from exc
        if (
            anchor["schema"] != "settlement_observation_anchor_v1"
            or type(anchor["sequence"]) is not int
            or anchor["sequence"] != index
            or type(anchor["legacy_count"]) is not int
            or anchor["legacy_count"] != legacy_count
            or anchor["legacy_sha256"] != legacy_hash
            or anchor["previous_anchor_sha256"] != previous
            or not valid_time
            or (previous_prepared is not None and prepared < previous_prepared)
            or anchor["anchor_sha256"]
            != directories._digest(
                {key: value for key, value in anchor.items() if key != "anchor_sha256"}
            )
        ):
            raise ValueError("invalid settlement observation anchor chain")
        previous = anchor["anchor_sha256"]
        previous_prepared = prepared
    expected = [anchor["observation"] for anchor in anchors]
    current = rows[legacy_count:]
    if current != expected:
        if allow_pending and len(expected) == len(current) + 1 and current == expected[:-1]:
            return {
                "status": "pending_unknown",
                "legacy_count": legacy_count,
                "anchors": anchors,
                "rows": rows,
            }
        raise ValueError("settlement observation and anchor mismatch")
    return {
        "status": "anchored" if legacy_count == 0 else "legacy_unknown",
        "legacy_count": legacy_count,
        "anchors": anchors,
        "rows": rows,
    }


def _registered_settlement_logs(ledger, now):
    """复核结果链、观察完整性和跨两个账本的请求身份。"""
    from . import paired_portfolio_protocol as directories

    outcomes, outcome_ids, latest, requests = [], set(), {}, {}
    for raw in ledger._read("outcomes"):
        outcome = Outcome.model_validate(raw)
        prior = latest.get(outcome.prediction_id)
        if (
            outcome.outcome_id in outcome_ids
            or outcome.previous_outcome_id != (prior.outcome_id if prior else None)
            or outcome.recorded_at > now
            or (prior and outcome.recorded_at < prior.recorded_at)
            or (
                prior
                and prior.settlement_provenance is not None
                and outcome.settlement_provenance is None
            )
        ):
            raise ValueError("invalid settlement outcome chain")
        provenance = outcome.settlement_provenance
        if provenance:
            if (
                provenance.request_id in requests
                or provenance.input_persisted_at > outcome.recorded_at
                or outcome.observed_at > outcome.recorded_at
                or provenance.event_sha256 != _registered_outcome_sha256(raw)
            ):
                raise ValueError("invalid settlement outcome provenance")
            requests[provenance.request_id] = ("outcome", outcome)
        outcome_ids.add(outcome.outcome_id)
        latest[outcome.prediction_id] = outcome
        outcomes.append(outcome)
    observations, observation_ids = [], set()
    for raw in ledger._read("settlement_observations"):
        observation = SettlementObservation.model_validate(raw)
        if (
            observation.observation_id in observation_ids
            or observation.request_id in requests
            or observation.recorded_at > now
            or observation.event_sha256
            != directories._digest({k: v for k, v in raw.items() if k != "event_sha256"})
            or not any(
                item.outcome_id == observation.prior_outcome_id
                and item.prediction_id == observation.prediction_id
                for item in outcomes
            )
        ):
            raise ValueError("invalid settlement comparison observation")
        requests[observation.request_id] = ("observation", observation)
        observation_ids.add(observation.observation_id)
        observations.append(observation)
    return outcomes, observations, latest, requests


class Ledger:
    """一个项目的追加账本；clock 仅供测试注入，CLI 总使用真实系统时间。"""

    def __init__(self, root: Path, *, clock: Callable[[], datetime] = utc_now):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(self.root / ".ledger.lock", timeout=10)
        self.clock = clock

    def _read(self, name: str) -> list[dict]:
        path = self.root / f"{name}.jsonl"
        if not path.exists():
            return []
        with jsonlines.open(path) as reader:
            return list(reader)

    def _append(self, name: str, item: dict) -> dict:
        # 调用方持有根目录锁；flush/fsync 后才向调用方报告成功。
        with (self.root / f"{name}.jsonl").open("a", encoding="utf-8") as handle:
            with jsonlines.Writer(handle, flush=True) as writer:
                writer.write(item)
                os.fsync(handle.fileno())
        return item

    def records(self, name: str) -> list[dict]:
        if name not in {
            "evidence",
            "search_runs",
            "methods",
            "predictions",
            "outcomes",
            "settlement_observations",
            "experiments",
            "annotations",
            "sentiment_snapshots",
            "evaluation_plans",
            "collection_plans",
            "collection_reviews",
        }:
            raise ValueError("未知账本类型")
        with self.lock:
            if name == "outcomes":
                return self._verified_outcome_rows()
            if name == "settlement_observations":
                return self._verified_settlement_observation_rows()
            return self._read(name)

    def add_evaluation_plan(self, request: EvaluationPlanInput):
        """登记事前方法评估计划，使用原账本锁和追加入口。"""
        from .evaluation_plan import register_plan

        return register_plan(self, request)

    def add_collection_plan(self, request):
        """按评价计划预先冻结逐基金日采集范围。"""
        from .collection_review import register_collection_plan

        return register_collection_plan(self, request)

    def add_collection_review(self, request):
        """追加逐基金日的来源审阅声明及校验结果。"""
        from .collection_review import register_collection_review

        return register_collection_review(self, request)

    def compare_collection_forecast(self, review_id, prediction_id):
        """只读核对覆盖审阅和已登记预测。"""
        from .collection_review import compare_collection_forecast

        return compare_collection_forecast(self, review_id, prediction_id)

    def evaluation_review(self, plan_id: str) -> dict:
        """在同一读取边界核查计划并评审最新结算。"""
        from .evaluation_plan import review_plan

        return review_plan(self, plan_id)

    def add_search_run(self, request: SearchRunInput) -> SearchRun:
        """追加一次自报检索执行；相同输入也分配新 UUID，不自动查询或读取网页。"""
        with self.lock:
            request = SearchRunInput.model_validate(request.model_dump())
            now = self.clock()
            if request.completed_at > now:
                raise ValueError("检索完成时间不能在未来")
            if request.method_id is not None:
                methods = {x["method_id"]: Method.model_validate(x) for x in self._read("methods")}
                if request.method_id not in methods:
                    raise ValueError("检索引用的方法不存在")
                if methods[request.method_id].recorded_at > request.started_at:
                    raise ValueError("检索方法必须在开始时间之前或同时登记")
            raw = (
                request.raw_response.encode("utf-8", errors="strict")
                if request.raw_response is not None
                else None
            )
            item = SearchRun(
                **request.model_dump(),
                search_run_id=uuid4(),
                recorded_at=now,
                raw_response_sha256=sha256(raw).hexdigest() if raw is not None else None,
                raw_response_bytes=len(raw) if raw is not None else None,
            )
            self._append("search_runs", item.model_dump(mode="json"))
            return item

    def add_evidence(self, request: EvidenceInput) -> Evidence:
        with self.lock:
            now = self.clock()
            if request.observed_at > now:
                raise ValueError("证据获取时间不能在未来")
            if request.search_run_id is not None:
                runs = {
                    item.search_run_id: item
                    for item in (SearchRun.model_validate(x) for x in self._read("search_runs"))
                }
                if request.search_run_id not in runs:
                    raise ValueError("证据引用的检索记录不存在")
                run = runs[request.search_run_id]
                if run.recorded_at > now:
                    raise ValueError("引用的检索记录登记时间不能在未来")
                index = request.search_result_index
                if index is None or index >= len(run.results):
                    raise ValueError("证据引用的检索结果序号不存在")
                if request.url != run.results[index].url:
                    raise ValueError("证据 URL 与引用的检索结果不一致")
                if request.query != run.query:
                    raise ValueError("证据 query 与引用的检索查询不一致")
                if request.observed_at < run.completed_at:
                    raise ValueError("证据获取时间不能早于引用的检索完成时间")
            item = Evidence(**request.model_dump(), evidence_id=str(uuid4()), recorded_at=now)
            self._append("evidence", item.model_dump(mode="json"))
            return item

    def add_method(
        self,
        *,
        name: str,
        hypothesis: str,
        files: dict[str, str],
        parent_method_id: str | None = None,
    ) -> Method:
        if not files or not all(files.values()):
            raise ValueError("方法至少包含一个非空源文件或提示词快照")
        identity = dict(
            name=name, hypothesis=hypothesis, files=files, parent_method_id=parent_method_id
        )
        method_id = method_content_id(**identity)
        with self.lock:
            existing = {x["method_id"]: x for x in self._read("methods")}
            if method_id in existing:
                return Method.model_validate(existing[method_id])
            if parent_method_id and parent_method_id not in existing:
                raise ValueError("父方法不存在")
            method = Method(**identity, method_id=method_id, recorded_at=self.clock())
            self._append("methods", method.model_dump(mode="json"))
            return method

    def add_annotation(self, request: AnnotationInput) -> Annotation:
        """登记 Codex 语义判断；相同请求可重试，修订必须显式关联旧记录。"""
        with self.lock:
            existing = [Annotation.model_validate(x) for x in self._read("annotations")]
            for item in existing:
                if (
                    AnnotationInput.model_validate(
                        item.model_dump(exclude={"annotation_id", "recorded_at"})
                    )
                    == request
                ):
                    return item
            evidence = {
                x["evidence_id"]: Evidence.model_validate(x) for x in self._read("evidence")
            }
            methods = {x["method_id"]: Method.model_validate(x) for x in self._read("methods")}
            if request.evidence_id not in evidence or request.method_id not in methods:
                raise ValueError("标注须引用已登记的证据和方法")
            source = evidence[request.evidence_id]
            request.validate_contexts(source.content)
            if source.related_funds and request.fund_code not in source.related_funds:
                raise ValueError("标注基金与证据已登记的相关基金不一致")
            now = self.clock()
            if (
                max(source.observed_at, source.recorded_at, methods[request.method_id].recorded_at)
                > now
            ):
                raise ValueError("标注所用证据或方法的登记时间在未来")
            if request.supersedes_id:
                previous = next(
                    (x for x in existing if x.annotation_id == request.supersedes_id), None
                )
                if previous is None:
                    raise ValueError("被修订标注不存在")
                if (previous.evidence_id, previous.fund_code) != (
                    request.evidence_id,
                    request.fund_code,
                ):
                    raise ValueError("修订不能改换证据或基金")
                if previous.recorded_at > now:
                    raise ValueError("修订不能早于旧标注")
                if any(x.supersedes_id == previous.annotation_id for x in existing):
                    raise ValueError("该标注已有修订，请显式关联后续版本")
            elif any(
                (x.evidence_id, x.fund_code, x.method_id)
                == (request.evidence_id, request.fund_code, request.method_id)
                for x in existing
            ):
                raise ValueError("已有同方法标注；修改须提供 supersedes_id")
            item = Annotation(**request.model_dump(), annotation_id=str(uuid4()), recorded_at=now)
            self._append("annotations", item.model_dump(mode="json"))
            return item

    def build_sentiment(self, request: SnapshotInput) -> dict:
        """在锁内读取引用并保存 CSV 和清单；导出文件失败仍可从账本恢复。"""
        with self.lock:
            now = self.clock()
            result = build_snapshot(
                [Annotation.model_validate(x) for x in self._read("annotations")],
                [Evidence.model_validate(x) for x in self._read("evidence")],
                [Method.model_validate(x) for x in self._read("methods")],
                **request.model_dump(),
                generated_at=now,
            )
            return self._append(
                "sentiment_snapshots",
                {
                    "snapshot_id": str(uuid4()),
                    "recorded_at": now.isoformat(),
                    "result": result,
                },
            )

    def sentiment_snapshot(self, snapshot_id: str) -> dict:
        """从当前账本读取确切快照并核对 CSV 内容，供实验直接引用。"""
        with self.lock:
            record = next(
                (x for x in self._read("sentiment_snapshots") if x["snapshot_id"] == snapshot_id),
                None,
            )
            if record is None:
                raise ValueError("舆情特征快照不存在")
            result = record["result"]
            if sha256(result["csv"].encode()).hexdigest() != result["manifest"]["csv_sha256"]:
                raise ValueError("账本舆情特征 CSV 与清单哈希不一致")
            return record

    def sentiment_report(self, snapshot_id: str) -> dict:
        """展开固定快照的材料与理由；不认证语义、重放旧方法或重新计算特征。"""
        from .coverage import summarize_evidence_coverage

        with self.lock:
            saved = self.sentiment_snapshot(snapshot_id)
            manifest = saved["result"]["manifest"]
            selection = SnapshotInput.model_validate(
                {key: manifest[key] for key in SnapshotInput.model_fields if key in manifest}
            )
            annotations = _index(
                [Annotation.model_validate(x) for x in self._read("annotations")],
                "annotation_id",
            )
            evidence = _index(
                [Evidence.model_validate(x) for x in self._read("evidence")], "evidence_id"
            )
            selected, sources = [], []
            for identity in selection.annotation_ids:
                if identity not in annotations:
                    raise ValueError(f"舆情快照引用的标注不存在：{identity}")
                annotation = annotations[identity]
                if (annotation.fund_code, annotation.method_id) != (
                    selection.fund_code,
                    selection.annotation_method_id,
                ):
                    raise ValueError("舆情快照的标注基金或方法与账本不一致")
                if annotation.recorded_at > selection.cutoff_at:
                    raise ValueError("舆情快照引用的标注晚于 cutoff_at")
                if annotation.evidence_id not in evidence:
                    raise ValueError(f"舆情快照引用的证据不存在：{annotation.evidence_id}")
                source = evidence[annotation.evidence_id]
                annotation.validate_contexts(source.content)
                if source.related_funds and selection.fund_code not in source.related_funds:
                    raise ValueError("舆情快照的证据相关基金与请求不一致")
                if annotation.recorded_at < max(source.observed_at, source.recorded_at):
                    raise ValueError("舆情标注登记时间早于所用证据")
                selected.append(annotation)
                sources.append(source)
            source_ids = [source.evidence_id for source in sources]
            if (
                len(set(source_ids)) != len(source_ids)
                or manifest.get("evidence_ids") != source_ids
            ):
                raise ValueError("舆情快照的证据引用与已登记标注不一致")
            coverage = summarize_evidence_coverage(sources, as_of=selection.cutoff_at)
            if coverage["selected_evidence_ids"] != source_ids:
                raise ValueError("舆情快照引用的证据晚于 cutoff_at")
            return {
                "snapshot_id": snapshot_id,
                "snapshot_recorded_at": saved["recorded_at"],
                "manifest": manifest,
                "source_coverage": coverage,
                "cases": [
                    {
                        "annotation": annotation.model_dump(mode="json"),
                        "evidence": source.model_dump(mode="json"),
                    }
                    for annotation, source in zip(selected, sources, strict=True)
                ],
                "interpretation": [
                    "固定快照的原标注与证据，不自动替换为最新修订；重复内容保留。",
                    "核验CSV哈希、所选引用及输入截止，不重算特征或重放旧方法。",
                    "来源类型、发布时间与标注理由是原记录，不认证语义、原网页真实性或独立人数。",
                ],
            }

    def _validate_forecast_sentiment(
        self,
        request: ForecastInput,
        *,
        evidence: dict[str, Evidence],
        methods: dict[str, Method],
        now: datetime,
    ) -> None:
        """调用方持锁；沿固定快照追溯原标注，不隐式选择新 revision 或补入证据。"""
        if not request.sentiment_snapshot_ids:
            return
        annotations = {
            x["annotation_id"]: Annotation.model_validate(x) for x in self._read("annotations")
        }
        parse_time = TypeAdapter(AwareDatetime).validate_python
        for identity in request.sentiment_snapshot_ids:
            saved = self.sentiment_snapshot(identity)
            manifest = saved["result"]["manifest"]
            selection = SnapshotInput.model_validate(
                {key: manifest[key] for key in SnapshotInput.model_fields if key in manifest}
            )
            if (selection.fund_code, selection.base_nav_date) != (
                request.fund_code,
                request.base_nav_date,
            ):
                raise ValueError("舆情快照的基金或基础净值日期与预测不一致")
            selected = []
            for key in selection.annotation_ids:
                if key not in annotations:
                    raise ValueError(f"舆情快照引用的标注不存在：{key}")
                annotation = annotations[key]
                if (annotation.fund_code, annotation.method_id) != (
                    selection.fund_code,
                    selection.annotation_method_id,
                ):
                    raise ValueError("舆情快照的标注基金或方法与账本不一致")
                selected.append(annotation)
            source_ids = [item.evidence_id for item in selected]
            if (
                len(set(source_ids)) != len(source_ids)
                or manifest.get("evidence_ids") != source_ids
            ):
                raise ValueError("舆情快照的证据引用与已登记标注不一致")
            if not set(source_ids).issubset(request.evidence_ids):
                raise ValueError("舆情快照的 evidence_ids 必须全部列入预测 evidence_ids")
            if any(key not in evidence for key in source_ids):
                raise ValueError("舆情快照引用的证据未登记")
            sources = [evidence[key] for key in source_ids]
            if any(x.related_funds and request.fund_code not in x.related_funds for x in sources):
                raise ValueError("舆情快照的证据相关基金与预测不一致")
            method_ids = (selection.annotation_method_id, selection.feature_method_id)
            if any(key not in methods for key in method_ids):
                raise ValueError("舆情快照引用的标注或特征方法未登记")
            for key in method_ids:
                definition = methods[key].model_dump(
                    include={"name", "hypothesis", "files", "parent_method_id"}
                )
                if method_content_id(**definition) != key:
                    raise ValueError("舆情快照方法内容与身份哈希不一致")
            for annotation, source in zip(selected, sources, strict=True):
                annotation.validate_contexts(source.content)
                if annotation.recorded_at < max(
                    source.observed_at,
                    source.recorded_at,
                    methods[selection.annotation_method_id].recorded_at,
                ):
                    raise ValueError("舆情标注登记时间早于所用证据或方法")
            effective_time = max(
                *(max(x.observed_at, x.recorded_at) for x in sources),
                *(x.recorded_at for x in selected),
                *(methods[key].recorded_at for key in method_ids),
            )
            observed_at = parse_time(manifest.get("observed_at"))
            generated_at = parse_time(manifest.get("generated_at"))
            recorded_at = parse_time(saved.get("recorded_at"))
            if observed_at != effective_time or effective_time > selection.cutoff_at:
                raise ValueError("舆情快照的有效可用时间与账本依赖不一致")
            if not selection.cutoff_at <= generated_at <= recorded_at <= now:
                raise ValueError("舆情快照生成或登记时间顺序无效，不能晚于实际登记时间")
            frame = pd.read_csv(StringIO(saved["result"]["csv"]), dtype={"fund_code": str})
            required = {"fund_code", "base_nav_date", "observed_at", "cutoff_at"}
            if len(frame) != 1 or not required.issubset(frame.columns):
                raise ValueError("舆情快照 CSV 必须包含一个基金日期及完整时间字段")
            row = frame.iloc[0]
            if (
                row["fund_code"] != selection.fund_code
                or row["base_nav_date"] != selection.base_nav_date.isoformat()
                or parse_time(row["observed_at"]) != observed_at
                or parse_time(row["cutoff_at"]) != selection.cutoff_at
            ):
                raise ValueError("舆情快照 CSV 的基金、日期或时间与清单不一致")
            if request.mode == "forward" and (
                effective_time > request.information_cutoff
                or selection.cutoff_at > request.information_cutoff
            ):
                raise ValueError("前向预测使用了截止时间之后的舆情快照或标注、方法")

    def validate_forecast_dependencies(self, predictions: list[Forecast]) -> None:
        """在同一账本锁内复核已登记预测依赖；不追加或改写记录。"""
        with self.lock:
            methods = {x["method_id"]: Method.model_validate(x) for x in self._read("methods")}
            evidence = {
                x["evidence_id"]: Evidence.model_validate(x) for x in self._read("evidence")
            }
            now = self.clock()
            for prediction in predictions:
                if prediction.method_id not in methods:
                    raise ValueError("预测方法不存在")
                method = methods[prediction.method_id]
                identity = method.model_dump(
                    include={"name", "hypothesis", "files", "parent_method_id"}
                )
                if method_content_id(**identity) != prediction.method_id:
                    raise ValueError("预测方法内容与身份哈希不一致")
                if method.recorded_at > prediction.information_cutoff:
                    raise ValueError("预测方法晚于信息截止")
                for key in prediction.evidence_ids:
                    if key not in evidence:
                        raise ValueError(f"证据不存在：{key}")
                    source = evidence[key]
                    if source.related_funds and prediction.fund_code not in source.related_funds:
                        raise ValueError("证据相关基金列表不包含预测基金")
                    if max(source.observed_at, source.recorded_at) > prediction.information_cutoff:
                        raise ValueError("预测证据晚于信息截止")
                self._validate_forecast_sentiment(
                    prediction, evidence=evidence, methods=methods, now=now
                )

    def add_forecast(
        self, request: ForecastInput, *, snapshot: Path, reject_late: bool = False
    ) -> Forecast:
        with self.lock:
            prior = self._existing_forecast(request)
            if prior is not None:
                return prior
        now = self.clock()
        payload = snapshot.read_bytes()
        if sha256(payload).hexdigest() != request.data_snapshot_sha256:
            raise ValueError("输入快照哈希与预测声明不一致")
        parser_identity = None
        if request.mode == "forward":
            # 本次哈希和规范解析均使用同一份已读取的不可变字节。
            from .nav_snapshot_csv import parse_nav_snapshot_csv
            from .settlement_input_registry import _source_material

            _, parser_identity = _source_material()
            parsed = parse_nav_snapshot_csv(payload, now=now)
            if parsed["snapshot_sha256"] != request.data_snapshot_sha256:
                raise ValueError("输入快照哈希与预测声明不一致")
            history = parsed["history"]
        else:
            history = validate_history(pd.read_csv(BytesIO(payload), dtype={"fund_code": str}), now)
        if history.empty or request.fund_code not in set(history.fund_code):
            raise ValueError("输入快照缺少目标基金行情")
        if request.information_cutoff > now:
            raise ValueError("信息截止时间不能晚于实际登记时间")
        known = history[history.fund_code == request.fund_code]
        if (
            (known.nav_date > request.base_nav_date) & (known.nav_date < request.target_nav_date)
        ).any():
            raise ValueError("输入已包含中间净值日期，不是下一估值日预测")
        if request.mode == "forward":
            if request.target_nav_date <= now.astimezone(ZoneInfo("Asia/Shanghai")).date():
                raise ValueError("前向预测目标须晚于登记日期；历史演练请显式使用 replay")
            if (history.nav_date >= request.target_nav_date).any():
                raise ValueError("前向预测输入含目标日或未来净值")
            if (history.observed_at > request.information_cutoff).any():
                raise ValueError("前向预测输入包含截止时间之后取得的数据")
        with self.lock:
            prior = self._existing_forecast(request)
            if prior is not None:
                return prior
            methods = {x["method_id"]: Method.model_validate(x) for x in self._read("methods")}
            if request.method_id not in methods:
                raise ValueError("请先登记方法快照")
            if parser_identity is not None:
                _, current_parser = _source_material()
                if current_parser != parser_identity:
                    raise ForecastParserUnavailable("预测期间净值解析环境发生变化")
                _validate_forecast_parser_method(methods[request.method_id], parser_identity)
            method_time = methods[request.method_id].recorded_at
            if method_time > now:
                raise ValueError("预测方法登记时间不能晚于实际登记时间")
            if request.mode == "forward" and method_time > request.information_cutoff:
                raise ValueError("前向预测使用了截止时间之后登记的方法")
            evidence = {
                x["evidence_id"]: Evidence.model_validate(x) for x in self._read("evidence")
            }
            for key in request.evidence_ids:
                if key not in evidence:
                    raise ValueError(f"证据不存在：{key}")
                if (
                    request.mode == "forward"
                    and max(evidence[key].observed_at, evidence[key].recorded_at)
                    > request.information_cutoff
                ):
                    raise ValueError("前向预测使用了截止时间之后登记或取得的证据")
            self._validate_forecast_sentiment(request, evidence=evidence, methods=methods, now=now)
            for key in request.evidence_ids:
                if (
                    evidence[key].related_funds
                    and request.fund_code not in evidence[key].related_funds
                ):
                    raise ValueError("证据相关基金列表不包含预测基金")
            from .context_adjustment import validate_adjustment

            validate_adjustment(
                request,
                methods=methods,
                baselines=[Forecast.model_validate(x) for x in self._read("predictions")],
            )
            archive = self.root / "snapshots" / f"{request.data_snapshot_sha256}.csv"
            archive.parent.mkdir(parents=True, exist_ok=True)
            if archive.exists():
                if archive.read_bytes() != payload:
                    raise ValueError("已有快照内容与哈希不符")
            else:
                with archive.open("xb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            if reject_late:
                now = self.clock()
                if now > request.deadline:
                    raise ValueError("已超过预测截止时间，不能追加迟到预测")
                if (
                    request.mode == "forward"
                    and request.target_nav_date <= now.astimezone(ZoneInfo("Asia/Shanghai")).date()
                ):
                    raise ValueError("前向预测目标须晚于登记日期")
            item = Forecast(
                **request.model_dump(),
                prediction_id=str(uuid4()),
                issued_at=now,
                late=now > request.deadline,
                snapshot_parser=parser_identity,
            )
            self._append(
                "predictions",
                item.model_dump(
                    mode="json", exclude={"snapshot_parser"} if parser_identity is None else set()
                ),
            )
            return item

    def _existing_forecast(self, request: ForecastInput) -> Forecast | None:
        """持锁查询逻辑预测身份；跨日重复请求仍返回第一次登记的结果。"""
        for existing in self._read("predictions"):
            prior = Forecast.model_validate(existing)
            if (prior.fund_code, prior.target_nav_date, prior.method_id, prior.mode) == (
                request.fund_code,
                request.target_nav_date,
                request.method_id,
                request.mode,
            ):
                prior_input = ForecastInput.model_validate(
                    prior.model_dump(include=set(ForecastInput.model_fields))
                )
                if prior_input == request:
                    return prior
                raise ValueError(
                    "该方法/基金/目标日期已有预测；修改方法后登记新候选，不能覆盖或重复计分"
                )
        return None

    def settle(
        self,
        prediction_id: str,
        history: pd.DataFrame,
        *,
        event_flags: list[str] | None = None,
        events_checked: bool = False,
    ) -> Outcome:
        now = self.clock()
        data = validate_history(history, now)
        with self.lock:
            matching = [x for x in self._read("predictions") if x["prediction_id"] == prediction_id]
            if not matching:
                raise ValueError("预测不存在")
            prediction = Forecast.model_validate(matching[0])
            known = _forecast_snapshot_history(self, prediction, now)
            previous = [
                Outcome.model_validate(x)
                for x in self._read("outcomes")
                if x["prediction_id"] == prediction_id
            ]
            prior = previous[-1] if previous else None
            if any(item.settlement_provenance is not None for item in previous):
                raise ValueError("已绑定来源的结算须使用 settle_registered 更新")
            values = _settlement_values(prediction, prior, data, known, event_flags, events_checked)
            if values is None:
                return prior  # 暂时缺数据不撤销已取得的官方结果。
            if prior:
                comparable = {k: v for k, v in values.items() if k != "observed_at"}
                if all(getattr(prior, k) == v for k, v in comparable.items()):
                    return prior
            outcome = Outcome(
                **values,
                outcome_id=str(uuid4()),
                recorded_at=now,
                previous_outcome_id=prior.outcome_id if prior else None,
            )
            self._append(
                "outcomes", outcome.model_dump(mode="json", exclude={"settlement_provenance"})
            )
            return outcome

    def settle_registered(
        self,
        prediction_id: str,
        registration_id: str,
        *,
        request_id: str,
        event_flags: list[str] | None = None,
        events_checked: bool = False,
    ) -> dict:
        """使用已登记字节结算；旧已结算或不同解析器结果只追加独立比较观察。"""
        from . import nav_snapshot_csv
        from . import paired_portfolio_protocol as directories
        from .settlement_input_registry import _source_material, read_settlement_input

        if (
            not isinstance(prediction_id, str)
            or not prediction_id.strip()
            or not isinstance(registration_id, str)
            or re.fullmatch(r"[0-9a-f]{64}", registration_id) is None
            or not isinstance(request_id, str)
            or re.fullmatch(r"\S{1,200}", request_id) is None
            or type(events_checked) is not bool
            or (
                event_flags is not None
                and (
                    not isinstance(event_flags, list)
                    or any(not isinstance(flag, str) for flag in event_flags)
                )
            )
        ):
            raise ValueError("invalid registered settlement request")
        request_hash = directories._digest(
            dict(
                prediction_id=prediction_id,
                registration_id=registration_id,
                event_flags=event_flags,
                events_checked=events_checked,
            )
        )
        with self.lock, directories._pinned_root(self) as check_root:
            _sync_registered_settlement_logs(self, check_root)
            _observation_anchor_status(self)
            now = self.clock()
            if not isinstance(now, datetime) or now.utcoffset() is None:
                raise ValueError("settlement clock must be timezone-aware")
            outcomes, _, latest, requests = _registered_settlement_logs(self, now)
            source = read_settlement_input(self, registration_id)
            registration = source["registration"]
            identity = registration["identity"]
            if datetime.fromisoformat(registration["input_persisted_at"]) > now:
                raise ValueError("settlement input was persisted after settlement time")
            existing = requests.get(request_id)
            if existing:
                kind, item = existing
                proof = item.settlement_provenance if kind == "outcome" else item
                if (
                    proof.request_sha256 != request_hash
                    or proof.registration_id != registration_id
                    or proof.registration_event_sha256 != registration["event_sha256"]
                    or item.prediction_id != prediction_id
                ):
                    raise ValueError("registered settlement request identity conflict")
                if kind == "outcome":
                    if (
                        proof.snapshot_sha256 != identity["snapshot_sha256"]
                        or proof.parser_id != identity["parser_id"]
                        or proof.source_authentication != identity["source_authentication"]
                        or proof.runtime_source_equivalence
                        != identity["runtime_source_equivalence"]
                        or proof.input_persisted_at
                        != datetime.fromisoformat(registration["input_persisted_at"])
                    ):
                        raise ValueError("settlement input provenance mismatch")
                    _, verification = self._verified_outcome_rows(with_status=True)
                    return dict(
                        kind="outcome",
                        outcome=item,
                        observation=None,
                        created=False,
                        verification_status=verification.get(item.outcome_id, "unknown"),
                    )
                prior = next((o for o in outcomes if o.outcome_id == item.prior_outcome_id), None)
                if prior is None:
                    raise ValueError("settlement observation prior outcome missing")
                return dict(kind="observation", outcome=prior, observation=item, created=False)

            _, environment = _source_material()
            if any(identity[key] != value for key, value in environment.items()):
                raise ValueError("registered parser environment differs from current environment")
            parsed = nav_snapshot_csv.parse_nav_snapshot_csv(source["snapshot_bytes"], now=now)
            if (
                parsed["snapshot_sha256"] != identity["snapshot_sha256"]
                or parsed["parser_id"] != identity["parser_id"]
                or parsed["pandas_version"] != identity["pandas_version"]
                or parsed["numeric_precision"] != identity["numeric_precision"]
                or sorted(set(parsed["history"].fund_code)) != identity["fund_codes"]
            ):
                raise ValueError("registered settlement input identity mismatch")
            predictions = [
                Forecast.model_validate(x)
                for x in self._read("predictions")
                if x["prediction_id"] == prediction_id
            ]
            if len(predictions) != 1:
                raise ValueError("prediction identity missing or duplicated")
            prediction = predictions[0]
            if prediction.issued_at > now:
                raise ValueError("prediction occurs after settlement time")
            known = _forecast_snapshot_history(self, prediction, now)
            prior = latest.get(prediction_id)
            values = _settlement_values(
                prediction, prior, parsed["history"], known, event_flags, events_checked
            )
            reason = None
            change_reason = "initial" if prior is None else "first_settlement"
            same_values = False
            if prior and prior.settlement_provenance is not None:
                previous_source = read_settlement_input(
                    self, prior.settlement_provenance.registration_id
                )
                previous_registration = previous_source["registration"]
                if (
                    previous_registration["event_sha256"]
                    != prior.settlement_provenance.registration_event_sha256
                    or previous_registration["identity"]["snapshot_sha256"]
                    != prior.settlement_provenance.snapshot_sha256
                    or previous_registration["identity"]["parser_id"]
                    != prior.settlement_provenance.parser_id
                    or datetime.fromisoformat(previous_registration["input_persisted_at"])
                    != prior.settlement_provenance.input_persisted_at
                ):
                    raise ValueError("previous settlement input identity mismatch")
                previous_identity = previous_registration["identity"]
                parser_fields = (
                    "parser_id",
                    "source_sha256",
                    "pandas_version",
                    "numpy_version",
                    "python_version",
                    "numeric_precision",
                    "runtime_source_equivalence",
                )
                same_parser = all(identity[k] == previous_identity[k] for k in parser_fields)
                numeric_fields = ("status", "base_nav", "target_nav", "actual_return")
                same_values = values is not None and all(
                    values[k] == getattr(prior, k) for k in numeric_fields
                )
                if not same_parser:
                    reason = "parser_reevaluation"
                elif (
                    identity["snapshot_sha256"] == previous_identity["snapshot_sha256"]
                    and not same_values
                ):
                    raise ValueError("same settlement bytes produced different values")
            if prior and reason is None:
                if values is None:
                    reason = "missing_target"
                elif prior.status == "pending" and values["status"] == "pending":
                    reason = "pending_no_change"
                elif prior.status == "settled":
                    if prior.settlement_provenance is None:
                        reason = "legacy_comparison_unknown"
                    else:
                        same_events = (
                            values["event_flags"] == prior.event_flags
                            and values["event_status"] == prior.event_status
                        )
                        if same_values and same_events:
                            reason = "unchanged_values_new_input"
                        elif same_values:
                            if identity["snapshot_sha256"] == previous_identity["snapshot_sha256"]:
                                change_reason = "event_update"
                            else:
                                reason = "nav_version_order_unknown"
                        else:
                            # 输入登记尚无逐基金、逐净值日的可核验版本链。
                            reason = "nav_version_order_unknown"

            if prior and prior.settlement_provenance and reason is None:
                _, verification = self._verified_outcome_rows(with_status=True)
                if verification.get(prior.outcome_id) != "recomputed_current_environment":
                    raise ValueError("previous settlement parser environment unavailable")

            recorded = self.clock()
            if not isinstance(recorded, datetime) or recorded.utcoffset() is None or recorded < now:
                raise ValueError("settlement clock moved backwards")
            if _source_material()[1] != environment:
                raise ValueError("parser dependencies changed during settlement")
            if reason:
                candidate = (
                    {"status": "missing_target"}
                    if values is None
                    else dict(values, observed_at=values["observed_at"].isoformat())
                )
                body = dict(
                    observation_id=uuid4().hex,
                    request_id=request_id,
                    request_sha256=request_hash,
                    prediction_id=prediction_id,
                    prior_outcome_id=prior.outcome_id,
                    registration_id=registration_id,
                    registration_event_sha256=registration["event_sha256"],
                    reason=reason,
                    candidate=candidate,
                    recorded_at=recorded.isoformat(),
                )
                body["event_sha256"] = directories._digest(body)
                observation = SettlementObservation.model_validate(body)
                raw, name = observation.model_dump(mode="json"), "settlement_observations"
                # Pydantic 可能标准化时间；哈希必须对应实际写入值。
                raw["event_sha256"] = directories._digest(
                    {k: v for k, v in raw.items() if k != "event_sha256"}
                )
                observation = SettlementObservation.model_validate(raw)
                kind, outcome = "observation", prior
            else:
                provenance = SettlementProvenance(
                    request_id=request_id,
                    request_sha256=request_hash,
                    registration_id=registration_id,
                    registration_event_sha256=registration["event_sha256"],
                    snapshot_sha256=identity["snapshot_sha256"],
                    parser_id=identity["parser_id"],
                    input_persisted_at=registration["input_persisted_at"],
                    change_reason=change_reason,
                    event_sha256="0" * 64,
                )
                outcome = Outcome(
                    **values,
                    outcome_id=str(uuid4()),
                    recorded_at=recorded,
                    previous_outcome_id=prior.outcome_id if prior else None,
                    settlement_provenance=provenance,
                )
                raw = outcome.model_dump(mode="json")
                raw["settlement_provenance"]["event_sha256"] = _registered_outcome_sha256(raw)
                outcome = Outcome.model_validate(raw)
                kind, name, observation = "outcome", "outcomes", None
            if kind == "observation":
                anchor_state = _observation_anchor_status(self)
                anchors = anchor_state["anchors"]
                legacy_count = anchor_state["legacy_count"]
                prepared_at = self.clock()
                if prepared_at.utcoffset() is None or prepared_at < recorded:
                    raise ValueError("settlement observation anchor clock moved backwards")
                anchor = dict(
                    schema="settlement_observation_anchor_v1",
                    sequence=len(anchors),
                    legacy_count=legacy_count,
                    legacy_sha256=directories._digest(anchor_state["rows"][:legacy_count]),
                    previous_anchor_sha256=anchors[-1]["anchor_sha256"] if anchors else None,
                    observation=raw,
                    prepared_at=prepared_at.isoformat(),
                )
                anchor["anchor_sha256"] = directories._digest(anchor)
                self._append("settlement_observation_anchors", anchor)
                _sync_registered_settlement_logs(self, check_root)
                state = _observation_anchor_status(self, allow_pending=True)
                if state["status"] != "pending_unknown" or state["anchors"][-1] != anchor:
                    raise ValueError("settlement observation anchor changed")
            self._append(name, raw)
            _sync_registered_settlement_logs(self, check_root)
            _observation_anchor_status(self)
            after = self.clock()
            if not isinstance(after, datetime) or after.utcoffset() is None or after < recorded:
                raise ValueError("settlement clock moved backwards after append")
            _, _, _, replayed = _registered_settlement_logs(self, after)
            actual = replayed.get(request_id)
            if actual is None or actual[0] != kind or actual[1].model_dump(mode="json") != raw:
                raise ValueError("registered settlement result changed")
            verified = read_settlement_input(self, registration_id)
            if (
                verified["registration"] != registration
                or verified["snapshot_bytes"] != source["snapshot_bytes"]
            ):
                raise ValueError("settlement input changed after append")
            if kind == "outcome":
                _, verification = self._verified_outcome_rows(with_status=True)
                if verification.get(outcome.outcome_id) != "recomputed_current_environment":
                    raise ValueError("new settlement parser environment unavailable")
            check_root()
            return dict(kind=kind, outcome=outcome, observation=observation, created=True)

    def add_experiment(self, result: dict) -> dict:
        with self.lock:
            result = dict(result)
            previous_test_cases = {
                (p["fund_code"], p["target_nav_date"])
                for item in self._read("experiments")
                for p in item["result"].get(
                    "evaluated_test_cases", item["result"].get("test_predictions", [])
                )
            }
            current_cases = {
                (p["fund_code"], p["target_nav_date"])
                for p in result.get("evaluated_test_cases", result.get("test_predictions", []))
            }
            if current_cases:
                overlap = current_cases & previous_test_cases
                result["previously_evaluated_cases"] = len(overlap)
                result["evaluation_status"] = (
                    "development_reuse" if overlap else "first_recorded_historical_holdout"
                )
            return self._append(
                "experiments",
                {
                    "experiment_id": str(uuid4()),
                    "recorded_at": self.clock().isoformat(),
                    "result": result,
                },
            )

    def prepare_experiments(self) -> None:
        """训练前确认账本可读、根目录可写；不改动已有实验记录。"""
        with self.lock:
            self._read("experiments")
            with TemporaryFile(dir=self.root) as handle:
                handle.write(b"ledger-write-check")
                handle.flush()
                os.fsync(handle.fileno())

    def experiment_report(self, *, experiment_ids: list[str] | None = None) -> dict:
        """原账本摘要；一次持锁读取保证实验及方法来自同一读取边界。"""
        from .experiment_overview import summarize_experiments

        with self.lock:
            return summarize_experiments(
                self._read("experiments"), self._read("methods"), experiment_ids=experiment_ids
            )

    def _verified_settlement_observation_rows(self):
        """复核独立比较观察及其输入登记；调用者持锁。"""
        from . import paired_portfolio_protocol as directories
        from .settlement_input_registry import read_settlement_input

        with directories._pinned_root(self) as check_root:
            _sync_registered_settlement_logs(self, check_root)
            now = self.clock()
            outcomes, observations, _, _ = _registered_settlement_logs(self, now)
            _observation_anchor_status(self)
            by_id = {outcome.outcome_id: outcome for outcome in outcomes}
            for observation in observations:
                registration = read_settlement_input(self, observation.registration_id)[
                    "registration"
                ]
                if (
                    registration["event_sha256"] != observation.registration_event_sha256
                    or datetime.fromisoformat(registration["input_persisted_at"])
                    > observation.recorded_at
                    or by_id[observation.prior_outcome_id].recorded_at > observation.recorded_at
                ):
                    raise ValueError("settlement observation provenance mismatch")
            check_root()
            return self._read("settlement_observations")

    def settlement_observation_integrity(self):
        """报告本地观察锚的核验范围；旧记录与双侧回滚的来源真实性未知。"""
        from . import paired_portfolio_protocol as directories

        with self.lock, directories._pinned_root(self) as check_root:
            _sync_registered_settlement_logs(self, check_root)
            status = _observation_anchor_status(self)
            self._verified_settlement_observation_rows()
            check_root()
            return {
                "status": status["status"],
                "legacy_count": status["legacy_count"],
                "anchored_count": len(status["anchors"]),
                "whole_ledger_rollback": "unknown",
                "source_authentication": "unknown",
            }

    def recover_settlement_observation(self, request_id):
        """显式补齐唯一准备尾行；原始持久化先后与单侧删除保持无法区分。"""
        from . import paired_portfolio_protocol as directories
        from .settlement_input_registry import read_settlement_input

        with self.lock, directories._pinned_root(self) as check_root:
            _sync_registered_settlement_logs(self, check_root)
            state = _observation_anchor_status(self, allow_pending=True)
            if not state["anchors"]:
                raise ValueError("no uniquely pending settlement observation anchor")
            anchor = state["anchors"][-1]
            raw = anchor["observation"]
            item = SettlementObservation.model_validate(raw)
            if item.request_id != request_id:
                raise ValueError("settlement observation recovery request mismatch")
            if item.event_sha256 != directories._digest(
                {key: value for key, value in raw.items() if key != "event_sha256"}
            ):
                raise ValueError("invalid settlement observation recovery payload")
            now = self.clock()
            outcomes, _, _, requests = _registered_settlement_logs(self, now)
            existing = requests.get(request_id)
            if (state["status"] == "pending_unknown" and existing is not None) or not any(
                outcome.outcome_id == item.prior_outcome_id
                and outcome.prediction_id == item.prediction_id
                and outcome.recorded_at <= item.recorded_at
                for outcome in outcomes
            ):
                raise ValueError("settlement observation recovery chain mismatch")
            registration = read_settlement_input(self, item.registration_id)["registration"]
            if (
                registration["event_sha256"] != item.registration_event_sha256
                or datetime.fromisoformat(registration["input_persisted_at"]) > item.recorded_at
            ):
                raise ValueError("settlement observation recovery provenance mismatch")
            created = state["status"] == "pending_unknown"
            if created:
                self._append("settlement_observations", raw)
            elif (
                existing is None
                or existing[0] != "observation"
                or existing[1].model_dump(mode="json") != raw
            ):
                raise ValueError("settlement observation recovery chain mismatch")
            _sync_registered_settlement_logs(self, check_root)
            _observation_anchor_status(self)
            self._verified_settlement_observation_rows()
            after = self.clock()
            if after < now:
                raise ValueError("settlement observation recovery clock moved backwards")
            check_root()
            return {
                "observation_id": item.observation_id,
                "recovered_at": after.isoformat(),
                "created": created,
                "original_persistence_order": "unknown",
            }

    def _verified_outcome_rows(self, *, with_status=False):
        """复核绑定及可用解析环境；环境漂移时将该结果标为未知。调用者持锁。"""
        from . import nav_snapshot_csv
        from . import paired_portfolio_protocol as directories
        from .settlement_input_registry import _source_material, read_settlement_input

        rows = self._read("outcomes")
        if not any(isinstance(row, dict) and row.get("settlement_provenance") for row in rows):
            return (rows, {}) if with_status else rows
        with directories._pinned_root(self) as check_root:
            _sync_registered_settlement_logs(self, check_root)
            rows = self._read("outcomes")
            predictions = {}
            for raw_prediction in self._read("predictions"):
                prediction = Forecast.model_validate(raw_prediction)
                if prediction.prediction_id in predictions:
                    raise ValueError("duplicate prediction identity")
                predictions[prediction.prediction_id] = prediction
            try:
                _, environment = _source_material()
            except (OSError, ValueError, AttributeError):
                environment = None
            latest, seen, requests, verification = {}, set(), set(), {}
            for raw in rows:
                outcome = Outcome.model_validate(raw)
                prior = latest.get(outcome.prediction_id)
                if (
                    outcome.outcome_id in seen
                    or outcome.previous_outcome_id != (prior.outcome_id if prior else None)
                    or (prior and outcome.recorded_at < prior.recorded_at)
                    or (
                        prior
                        and prior.settlement_provenance is not None
                        and outcome.settlement_provenance is None
                    )
                ):
                    raise ValueError("invalid settlement outcome chain")
                provenance = outcome.settlement_provenance
                if provenance:
                    if (
                        provenance.request_id in requests
                        or provenance.input_persisted_at > outcome.recorded_at
                        or outcome.observed_at > outcome.recorded_at
                        or outcome.recorded_at > self.clock()
                        or provenance.event_sha256 != _registered_outcome_sha256(raw)
                    ):
                        raise ValueError("invalid settlement outcome provenance")
                    source = read_settlement_input(self, provenance.registration_id)
                    registered = source["registration"]
                    identity = registered["identity"]
                    if (
                        registered["event_sha256"] != provenance.registration_event_sha256
                        or identity["snapshot_sha256"] != provenance.snapshot_sha256
                        or identity["parser_id"] != provenance.parser_id
                        or identity["source_authentication"] != provenance.source_authentication
                        or identity["runtime_source_equivalence"]
                        != provenance.runtime_source_equivalence
                        or datetime.fromisoformat(registered["input_persisted_at"])
                        != provenance.input_persisted_at
                    ):
                        raise ValueError("settlement input provenance mismatch")
                    requests.add(provenance.request_id)
                    if environment is None or any(
                        identity[key] != value for key, value in environment.items()
                    ):
                        verification[outcome.outcome_id] = "parser_environment_unavailable"
                    else:
                        prediction = predictions.get(outcome.prediction_id)
                        if prediction is None:
                            raise ValueError("bound settlement prediction missing")
                        try:
                            known = _forecast_snapshot_history(
                                self, prediction, outcome.recorded_at
                            )
                        except ForecastParserUnavailable:
                            verification[outcome.outcome_id] = (
                                "forecast_parser_environment_unavailable"
                            )
                            latest[outcome.prediction_id] = outcome
                            seen.add(outcome.outcome_id)
                            continue
                        parsed = nav_snapshot_csv.parse_nav_snapshot_csv(
                            source["snapshot_bytes"], now=outcome.recorded_at
                        )
                        computed = _settlement_values(
                            prediction,
                            None,
                            parsed["history"],
                            known,
                            outcome.event_flags,
                            outcome.event_status == "checked",
                        )
                        fields = (
                            "status",
                            "base_nav",
                            "target_nav",
                            "actual_return",
                            "observed_at",
                            "source",
                        )
                        if computed is None or any(
                            computed[field] != getattr(outcome, field) for field in fields
                        ):
                            raise ValueError("bound settlement recomputation mismatch")
                        verification[outcome.outcome_id] = "recomputed_current_environment"
                latest[outcome.prediction_id] = outcome
                seen.add(outcome.outcome_id)
            check_root()
            return (rows, verification) if with_status else rows

    def forecast_report(self, *, expected_count: int | None = None) -> dict:
        """只读登记预测的成功、失败及待结算案例，复用现有评分口径。"""
        with self.lock:
            predictions = [Forecast.model_validate(x) for x in self._read("predictions")]
            outcome_rows, verification = self._verified_outcome_rows(with_status=True)
            latest = {x["prediction_id"]: Outcome.model_validate(x) for x in outcome_rows}
            # FileLock 可重入；汇总和逐例读取期间使用同一个锁，避免更正导致两者版本不同。
            scores = self.score(expected_count=expected_count)
            generated_at = self.clock().isoformat()
        cases = self._forecast_cases(predictions, latest, verification)
        return {
            "generated_at": generated_at,
            "direction_threshold": 0.5,
            "score": scores,
            "cases": cases,
            "note": (
                "逐例误差不加权，汇总沿用 score 的目标日期等权；采用最新追加结算，"
                "保留前向准时、迟到和回放分组。依据是预测时记录的文本，不是事后因果解释；"
                "本报告不训练、调整方法或晋升模型。账本可被改写；完整删除唯一来源绑定后，"
                "无法与本来就缺失绑定的旧结果区分。"
            ),
        }

    @staticmethod
    def _forecast_cases(predictions, latest, verification=None):
        """按既有预测与结算版本生成逐例反馈。"""
        cases = []
        for prediction in sorted(
            predictions, key=lambda p: (p.target_nav_date, p.fund_code, p.method_id, p.mode)
        ):
            outcome = latest.get(prediction.prediction_id)
            proof_status = (
                (verification or {}).get(outcome.outcome_id, "parser_environment_unavailable")
                if outcome and outcome.settlement_provenance
                else "legacy_unknown"
                if outcome
                else "not_applicable"
            )
            unknown = bool(
                outcome
                and outcome.settlement_provenance
                and proof_status != "recomputed_current_environment"
            )
            settled = outcome is not None and outcome.status == "settled" and not unknown
            group = (
                "replay"
                if prediction.mode == "replay"
                else "forward_late"
                if prediction.late
                else "forward_on_time"
            )
            label = int(outcome.actual_return > 0) if settled else None
            correct = (prediction.p_up >= 0.5) == bool(label) if settled else None
            cases.append(
                {
                    "group": f"{group}/{prediction.method_id}",
                    "forecast": prediction.model_dump(mode="json"),
                    "latest_outcome": outcome.model_dump(mode="json") if outcome else None,
                    "feedback_status": "correct"
                    if correct
                    else "incorrect"
                    if settled
                    else "unknown"
                    if unknown
                    else "pending",
                    "settlement_verification": dict(
                        status=proof_status,
                        registration_order_status="unknown",
                    ),
                    "predicted_direction": "up" if prediction.p_up >= 0.5 else "not_up",
                    "y_up": label,
                    "correct": correct,
                    "per_case_brier": (
                        float(brier_score_loss([label], [prediction.p_up])) if settled else None
                    ),
                    "absolute_return_error": (
                        float(
                            mean_absolute_error(
                                [outcome.actual_return], [prediction.predicted_return]
                            )
                        )
                        if settled and prediction.predicted_return is not None
                        else None
                    ),
                }
            )
        return cases

    def forecast_research_feedback(self, as_of: datetime) -> dict:
        """按账本声明时间重放研究案例；历史持久化时间保持未知。"""
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("as_of must have a timezone")
        with self.lock:
            now = self.clock()
            if as_of > now:
                raise ValueError("as_of cannot be in the future")
            predictions = [Forecast.model_validate(x) for x in self._read("predictions")]
            predictions = [p for p in predictions if p.issued_at <= as_of]
            ids = [p.prediction_id for p in predictions]
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate prediction identity")
            logical_ids = [
                (p.fund_code, p.target_nav_date, p.method_id, p.mode) for p in predictions
            ]
            if len(logical_ids) != len(set(logical_ids)):
                raise ValueError("duplicate logical prediction identity")
            outcome_rows, verification = self._verified_outcome_rows(with_status=True)
            outcomes = [Outcome.model_validate(x) for x in outcome_rows]
            latest, chain, outcome_ids, time_regressions = {}, {}, set(), set()
            for outcome in outcomes:
                if outcome.outcome_id in outcome_ids:
                    raise ValueError("duplicate outcome identity")
                prior = chain.get(outcome.prediction_id)
                if outcome.previous_outcome_id != (prior.outcome_id if prior else None):
                    raise ValueError("invalid outcome correction chain")
                if prior and outcome.recorded_at < prior.recorded_at:
                    time_regressions.add(outcome.prediction_id)
                outcome_ids.add(outcome.outcome_id)
                chain[outcome.prediction_id] = outcome
            for outcome in outcomes:
                if (
                    outcome.prediction_id in ids
                    and outcome.prediction_id not in time_regressions
                    and outcome.recorded_at <= as_of
                    and outcome.observed_at <= as_of
                ):
                    latest[outcome.prediction_id] = outcome
            method_rows = self._read("methods")
            evidence_rows = self._read("evidence")
            methods = {m["method_id"]: m for m in method_rows}
            evidence = {e["evidence_id"]: e for e in evidence_rows}
            if len(methods) != len(method_rows) or len(evidence) != len(evidence_rows):
                raise ValueError("duplicate method or evidence identity")
            cases = self._forecast_cases(predictions, latest, verification)
            summaries = {}
            for case in cases:
                case["outcome_time_order"] = (
                    "unknown"
                    if case["forecast"]["prediction_id"] in time_regressions
                    else "nondecreasing_declared_times"
                )
                forecast, outcome = case["forecast"], case["latest_outcome"]
                method = methods.get(forecast["method_id"])
                method_available = bool(
                    method and datetime.fromisoformat(method["recorded_at"]) <= as_of
                )
                evidence_missing = [
                    key
                    for key in forecast["evidence_ids"]
                    if key not in evidence
                    or datetime.fromisoformat(evidence[key]["recorded_at"]) > as_of
                    or datetime.fromisoformat(evidence[key]["observed_at"]) > as_of
                ]
                snapshot = self.root / "snapshots" / (forecast["data_snapshot_sha256"] + ".csv")
                try:
                    snapshot_status = (
                        "hash_matches"
                        if sha256(snapshot.read_bytes()).hexdigest()
                        == forecast["data_snapshot_sha256"]
                        else "hash_mismatch"
                    )
                except OSError:
                    snapshot_status = "missing"
                case["reference_status"] = dict(
                    current_snapshot_hash_status=snapshot_status,
                    method="available" if method_available else "missing",
                    missing_evidence_ids=evidence_missing,
                )
                event_status = (
                    "checked" if outcome and outcome["event_status"] == "checked" else "unknown"
                )
                key = (
                    forecast["fund_code"],
                    forecast["method_id"],
                    forecast["target_nav_date"],
                    case["group"].split("/", 1)[0],
                    event_status,
                )
                summary = summaries.setdefault(
                    key,
                    dict(
                        fund_code=key[0],
                        method_id=key[1],
                        target_nav_date=key[2],
                        group=key[3],
                        event_status=key[4],
                        correct=0,
                        incorrect=0,
                        zero_return=0,
                        pending=0,
                        unknown=0,
                        reference_missing=0,
                        settlement_source_missing=0,
                        current_snapshot_unavailable=0,
                        brier_sum=0.0,
                        brier_count=0,
                    ),
                )
                summary[case["feedback_status"]] += 1
                if (
                    outcome
                    and case["feedback_status"] != "unknown"
                    and outcome["status"] == "settled"
                    and outcome["actual_return"] == 0
                ):
                    summary["zero_return"] += 1
                if not method_available or evidence_missing:
                    summary["reference_missing"] += 1
                if outcome and not outcome.get("source"):
                    summary["settlement_source_missing"] += 1
                if snapshot_status != "hash_matches":
                    summary["current_snapshot_unavailable"] += 1
                if case["per_case_brier"] is not None:
                    summary["brier_sum"] += case["per_case_brier"]
                    summary["brier_count"] += 1
            for summary in summaries.values():
                summary["mean_brier"] = (
                    summary["brier_sum"] / summary["brier_count"]
                    if summary["brier_count"]
                    else None
                )
            return dict(
                as_of=as_of.isoformat(),
                replay_basis="declared_record_times",
                same_timestamp_order="jsonl_append_order",
                historical_persistence_status="unknown",
                cases=cases,
                summaries=list(summaries.values()),
                note="研究案例；保留原始单位净值目标，事件状态及来源可用性独立报告。",
            )

    def score(self, *, expected_count: int | None = None) -> dict:
        with self.lock:
            predictions = [Forecast.model_validate(x) for x in self._read("predictions")]
            outcome_rows, verification = self._verified_outcome_rows(with_status=True)
            latest = {x["prediction_id"]: Outcome.model_validate(x) for x in outcome_rows}
        timely = [p for p in predictions if p.mode == "forward" and not p.late]
        counts = {
            method: sum(p.method_id == method for p in timely)
            for method in {p.method_id for p in predictions if p.mode == "forward"}
        }
        if expected_count is not None and (
            expected_count <= 0 or any(count > expected_count for count in counts.values())
        ):
            raise ValueError("每个方法的计划预测数量应为正数且不少于该方法准时预测数")
        groups = {}
        for mode, subset in {
            "forward_on_time": timely,
            "forward_late": [p for p in predictions if p.mode == "forward" and p.late],
            "replay": [p for p in predictions if p.mode == "replay"],
        }.items():
            for method_id in sorted({p.method_id for p in subset}):
                members = [p for p in subset if p.method_id == method_id]
                unknown = {
                    p.prediction_id
                    for p in members
                    if p.prediction_id in latest
                    and latest[p.prediction_id].settlement_provenance is not None
                    and verification.get(latest[p.prediction_id].outcome_id)
                    != "recomputed_current_environment"
                }
                paired = [
                    (p, latest[p.prediction_id])
                    for p in members
                    if p.prediction_id in latest
                    and p.prediction_id not in unknown
                    and latest[p.prediction_id].status == "settled"
                ]
                result = {
                    "issued": len(members),
                    "settled": len(paired),
                    "pending": len(members) - len(paired) - len(unknown),
                    "settlement_coverage": len(paired) / len(members),
                    "brier_score": None,
                    "direction_accuracy": None,
                    "return_mae": None,
                }
                if unknown:
                    result["verification_unknown"] = len(unknown)
                if paired:
                    days = pd.Series([p.target_nav_date for p, _ in paired])
                    weights = 1 / days.map(days.value_counts()).to_numpy()
                    y = [int(o.actual_return > 0) for _, o in paired]
                    prob = [p.p_up for p, _ in paired]
                    result.update(
                        brier_score=float(brier_score_loss(y, prob, sample_weight=weights)),
                        direction_accuracy=float(
                            accuracy_score(y, np.asarray(prob) >= 0.5, sample_weight=weights)
                        ),
                        target_dates=int(days.nunique()),
                        event_flagged=sum(bool(o.event_flags) for _, o in paired),
                        events_not_checked=sum(o.event_status == "not_checked" for _, o in paired),
                    )
                    magnitudes = [(p, o) for p, o in paired if p.predicted_return is not None]
                    if magnitudes:
                        magnitude_days = pd.Series([p.target_nav_date for p, _ in magnitudes])
                        result["return_mae"] = float(
                            mean_absolute_error(
                                [o.actual_return for _, o in magnitudes],
                                [p.predicted_return for p, _ in magnitudes],
                                sample_weight=1
                                / magnitude_days.map(magnitude_days.value_counts()).to_numpy(),
                            )
                        )
                    result["return_prediction_count"] = len(magnitudes)
                groups[f"{mode}/{method_id}"] = result
        coverage = {
            method: count / expected_count if expected_count else None
            for method, count in counts.items()
        }
        return {
            "groups": groups,
            "expected_count_per_method": expected_count,
            "forecast_coverage": next(iter(coverage.values())) if len(coverage) == 1 else None,
            "forecast_coverage_by_method": coverage,
            "weighting": "equal_target_date",
            "target": "official_unit_nav_return",
            "settlement_integrity_scope": (
                "本地绑定可复核；账本可改写，完整删除唯一绑定后无法与旧无绑定结果区分。"
            ),
        }
