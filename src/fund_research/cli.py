"""Typer 命令入口，将 Codex 的研究判断连接到现成数据和数值工具。

callback 读取 config/project.toml；status/schema 展示状态与 Pydantic 输入格式；
fund-risk-coverage只读逐消息基金关系，复用fund_risk检查引用与范围，不写特征或账本。
forward-cycle/refresh/apply 通过 LiveSession 读显式前向配置，分别登记基线与模拟申请、
更新真实净值和结算、应用当前Codex已登记舆情预测；独立前向账本不混入历史研究。
forward-apply 可显式选择单只基金，同轮清单保留方法及行情身份并支持幂等恢复。
forward-sentiment-input/intent/predict 使用显式 JSON 请求和既有账户、前向账本，
分别冻结舆情材料、完整预测请求、登记并核验预测；实际时钟和原始附件字节由本地读取。
forward-missing-* 登记缺证回退政策、冻结本轮决策并显式提交模拟申请，支持只读发现与恢复。
forward-provisional-decision 读取舆情账户的交易与冻结证明，输出完整审计及暂定胜率；
该入口使用项目锁协调读取，保留各项未核验状态，不更新账户或发送通知。
forward-provisional-alert-refresh/ack 分别持久化暂定门槛观察及确认调用方已处理事件；
事件交接保留用户送达状态未知，由外部运行会话按实际投递结果决定何时确认。
forward-shadow-paid-adoption-* 固定并复核采用研究政策，评价未来到账建议的同例净收益。
其中 archive/read-archive 在未来窗口前保存评价投影并复核当前案例。
forward-provisional-trade-research 归档暂定案例并运行非 LLM 开发折评价，
保留样本质量、时间隔离和独立案例版本；账户余额与模拟订单由其他入口维护。
forward-provisional-select 根据已保存研究重算候选并输出暂定选择，目标为已结清
模拟买入的最终净盈利概率，选择结果供后续未来观察与评估使用。
forward-provisional-publish/model-status/models 登记和检查本地暂定 sklearn 候选、
训练案例版本及模型字节，未来信号与模拟策略切换由独立入口负责。
forward-shadow-daily-cases 归档已生成的影子建议日度观察，保留修订和写后时间，
影子假设的价格效果与主账户已结清交易的胜率分开。
forward-collection-plan/result/summary 固定开放来源采集任务、登记子会话结果
并汇合已有捕获；summary 附加逐条报告状态，调用与模型身份由子会话声明。
forward-collection-preflight/input-audit 在冻结前后逐条检查采集证据与输入包的本地关联和时序。
forward-workflow-start/stage-start/stage-finish/status 登记日常运行进度与恢复依据，
读取既有周期和采集汇合状态；实际业务结果仍由对应入口核验，不重放业务动作。
forward-provisional-profit-signal 固定已登记模型的未来模拟收益信号，
forward-provisional-future-evaluation 按已结清模拟买卖评价该信号及其冻结基线。
forward-shadow-learning/research 准备并评价指定方向和开放日期限的影子样本与隔离折。
forward-paired-* 管理独立的双臂模拟比较：固定协议、逐基金动作和共享净值批次，
配对账户和主 sentiment 账户的订单及胜率分别保存。
forward-fixed-paired-* 发现固定期限配对账户、登记策略并冻结逐基金动作或跳过，
执行入口复用受控双臂事务；执行器和依赖未就绪时保留等待状态。
forward-fixed-promotion-* 登记、读取和评价固定期限配对的本机晋升研究协议；
入口不改变主账户策略，固定执行器的逐笔案例适配缺失时保留等待。
forward-trade-research 在现有前向账本中冻结可信交易案例并运行离线开发折，
该入口注入只读账户访问器，禁止在预检后创建或改写账户库。
只写案例和研究归档，不取数或提交订单；数据不足保留状态。
forward-distribution-status/elect-cash/register-dividend 读取已有三账户的政策指纹、
显式选择现金分红及登记已核验公告，构造会话前先只读检查已有数据库及三账户，
沿用运行锁与SQLite事务，不取数或自动建账户。
fetch-nav 通过 AKShare 取数，evidence/method/forecast 接收 Codex 提供的材料并固化；
settle/score 管理延迟结果，experiment 调用 sklearn 实验并保存成功或失败记录；
compare 复用 arch 为已有测试预测计算日期块配对区间，不选择或训练模型。
case-report 读取已保存的开发折预测并复盘成功与失败案例，不重新拟合或读取测试案例。
action-case-review 读取带哈希的动作或观点案例清单，复用原评分及概率对照，输出目标日等权、
逐例和逐日移除结果；执行历史与恒定步长对照随报告保存。
experiment-report 复用 Ledger 的只读研究索引，可按实验ID筛选，保留原范围、分数和
已有决定；不展开逐例数据、不跨任务合分排名或自动采用方法。
forecast-report 复用 Ledger 的评分和最新结算，列出登记预测的原始依据与逐例反馈，不写账本。
sentiment-report 展开固定舆情快照的原标注理由与证据范围，复用账本及 coverage，
不选择最新修订、不重算历史特征或自动分类材料。
compare-forecasts 读取固定报告，在同组共同案例上比较两个方法，保留未配对原因及输入哈希。
--alignment显式选择strict或same_deadline，后者要求准时前向及共同声明行情快照，保留双方时点。
--expected-panel读取显式基金日期清单并保存其字节哈希，比较结果保留双侧缺失及完整日期评分。
evaluation-plan按真实时钟登记事前计划；evaluation-review从同锁账本及归档评审预定规则，
完整准时面板与来源一致性分别检查，输出保持只读，采用规则命中也不产生模拟订单。
collection-plan/review 固定采集范围并记录审阅；collection-compare 只读核对预测截止。
resolve_sentiment 合并同方法及同特征集的账本快照，避免不同列被 concat 静默补空。
probability-report 复用同一开发案例校验，按固定概率箱检查置信程度及常数概率参照，
只输出诊断和输入文件哈希，不改写实验排名、模型概率或历史成绩。
显式 --compare-column 改为比较 development_predictions 概率列的共同值及缺失范围，
不要求或补造 OOF 折、不读取收益标签，也不重新评分。
frequency-predict 复用 frequency 的近期合并上涨频率，读取显式净值文件并交接哈希；
输出窗口与概率，不创建模型、账本预测或日程，不从空配置选择基金。
search-run 登记实际检索调用及可见结果，evidence 可引用具体结果序号；不另写搜索器。
inspect-web-response 只读检查已保存工具字符串的来源边界和可选结果清单，不登记或改写账本。
网页检查、转换及分页可通过--body-text-offset显式声明行首栏目解释；完整报告保留
字符位置及调用者解释身份，原四字段调用与原字符串保持原样。
prepare-web-capture 复用同一检查器，将四字段工具封装转为检索草稿和来源序号映射；
--provider由调用者填写实际工具名称并保留于草稿，默认值沿用Codex web.run。
--request-only 只输出可交给 search-run 的 JSON，转换过程不调用 Ledger 或写文件。
read-web-source 按来源序号及字符偏移读取有界原串片段，显示下一偏移，避免整批显示截断；
不下载或认证全文/审阅完成，来源边界继续由同一检查器核验。
prepare-web-evidence 核对已登记页面调用并重算行摘录，输出证据草稿及来源区间，不追加账本。
audit-evidence-sources 复用来源检查器只读审计证据的页面表示声明；不可恢复时报告未知。
evidence-coverage 读取账本并汇总材料层级、声明账号及来源ID，支持显式证据ID选取，保留重复和日期未知，
只用于后续采集判断，不认证人数、来源完整性或基金情绪。
search-coverage 复用 coverage 汇总实际检索调用的状态、原查询参数和返回域名，
保留空结果与重复URL，不从查询文字猜测平台覆盖或把错误页当作已读正文。
audit-gdelt 复用 DuckDB 检查本地历史归档，分别导出有效记录和全部解析拒绝项。
prepare-epu/prepare-titles 共用本地净值裁剪与带哈希的导出交接；标题适配只计算字面词频，
来源路径相对调用者提供的清单解析，完整清单进入 provenance，不下载或补齐缺失文件。
prepare-titles 检查集合及各文件的显式来源时间状态；共用导出入口再次检查完整 provenance，
challenged/rejected 不写出特征目录，未验证声明原样保留，方法登记仍可用于记录问题。
fetch-events 仅取得基金事件页；audit-nav 将本地事件来源与指定区间净值关联，保留原始目标。
inspect-event-lifecycles 只读已有事件快照，检查登记至发放区间与窗口重叠，不能直接结算。
read_event_sources 共用来源目录、相对路径与哈希交接；旧审计仍按除息/折算日筛选。
只负责参数和文件交接，不自行搜索、不调用 LLM、不创建定时任务。配置路径决定项目根，
--data-dir 可让演练写到独立输出目录。输入错误以非零退出码返回，输出采用 JSON。
forward-cycle/forward-refresh/forward-apply 通过 live 模块连接单独前向账本和模拟账户；
前者登记频率基线，中者只更新行情，后者消费Codex已登记的舆情预测。日程由Codex管理。
"""

import json
from contextlib import contextmanager
from datetime import date, datetime, timezone
from functools import wraps
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import pandas as pd
import typer
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .evaluation_plan import EvaluationPlanInput
from .ledger import Ledger
from .models import (
    EvidenceInput,
    ForecastInput,
    SearchRunInput,
    check_temporal_integrity,
    load_settings,
)
from .sentiment import AnnotationInput, SnapshotInput

app = typer.Typer(no_args_is_help=True, help="Codex 基金研究工具；不调用额外 LLM。")


class SentimentRawArtifact(BaseModel):
    """调用者指定实际附件路径与原始字节哈希。"""

    model_config = ConfigDict(extra="forbid")
    evidence_id: str = Field(min_length=1)
    kind: Literal["raw_http", "tool_response", "source_fragment"]
    path: Path
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class SentimentInputRequest(BaseModel):
    """单基金输入冻结参数；附件相对路径按请求文件目录解释。"""

    model_config = ConfigDict(extra="forbid")
    cycle_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    fund_code: str = Field(pattern=r"^[0-9]{6}$")
    method_id: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    sentiment_snapshot_ids: list[str] = Field(default_factory=list)
    information_cutoff: AwareDatetime
    raw_artifacts: list[SentimentRawArtifact] = Field(default_factory=list)


class SentimentIntentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bundle_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    request: ForecastInput


class SentimentPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent_id: str = Field(pattern=r"^[a-f0-9]{64}$")


def friendly_errors(function):
    """让数据与参数错误显示为命令错误，保留退出码供 Codex 判断失败。"""

    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    return wrapped


def output(value) -> None:
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_history(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"fund_code": str})


def resolve_sentiment(ctx: typer.Context, path: Path | None, snapshot_ids: list[str] | None):
    """按显式来源读特征，账本快照保留完整清单；裸 CSV 仍标为时间字段自报。"""
    if path and snapshot_ids:
        raise ValueError("--sentiment 与 --sentiment-snapshot 不能同时使用")
    if snapshot_ids:
        if len(snapshot_ids) != len(set(snapshot_ids)):
            raise ValueError("舆情快照 ID 不能重复")
        records = [ledger(ctx).sentiment_snapshot(key) for key in snapshot_ids]
        frames = [
            pd.read_csv(StringIO(x["result"]["csv"]), dtype={"fund_code": str}) for x in records
        ]
        manifests = [x["result"]["manifest"] for x in records]
        for key in ("annotation_method_id", "feature_method_id"):
            if len({x[key] for x in manifests}) != 1:
                raise ValueError("同一特征输入不能混合不同标注或聚合方法版本")
        if (
            len({x.get("feature_set", "basic") for x in manifests}) != 1
            or len({tuple(frame.columns) for frame in frames}) != 1
        ):
            raise ValueError("同一特征输入不能混合不同特征集或数值列")
        return pd.concat(frames, ignore_index=True), {
            "kind": "ledger_snapshots",
            "snapshots": [
                {"snapshot_id": x["snapshot_id"], "manifest": x["result"]["manifest"]}
                for x in records
            ],
        }
    return (read_history(path), None) if path else (None, None)


@app.callback()
@friendly_errors
def configure(
    ctx: typer.Context,
    config: Annotated[Path, typer.Option(help="项目配置路径")] = Path("config/project.toml"),
    data_dir: Annotated[Path | None, typer.Option(help="覆盖本次账本目录")] = None,
):
    settings = load_settings(config)
    root = config.resolve().parent.parent
    ctx.obj = {
        "settings": settings,
        "root": root,
        "data_dir": data_dir or root / settings.storage.root,
    }


def ledger(ctx: typer.Context) -> Ledger:
    return Ledger(ctx.obj["data_dir"])


@app.command()
def status(ctx: typer.Context):
    """显示配置与已实现入口，不创建日程。"""
    settings = ctx.obj["settings"]
    output(
        {
            "runtime": settings.runtime.model_dump(),
            "fund_codes": settings.targets.fund_codes,
            "schedule_enabled": settings.schedule.enabled,
            "data_dir": str(ctx.obj["data_dir"]),
            "promotion_policy": settings.evaluation.get("promotion_policy", "not_configured"),
        }
    )


def _live_session(ctx, path, *, require_existing=False):
    from .live import ACCOUNT_NAMES, LiveSession, load_live
    from .paper import PaperStore

    selected = path if path.is_absolute() else ctx.obj["root"] / path
    settings = load_live(selected)
    if require_existing:
        PaperStore.require_existing_accounts(
            ctx.obj["root"] / settings.root / "paper.sqlite3", list(ACCOUNT_NAMES)
        )
    return LiveSession(settings, ctx.obj["root"])


@app.command("forward-cycle")
@friendly_errors
def forward_cycle(
    ctx: typer.Context,
    live_config: Path = Path("config/forward.json"),
    use_snapshot: bool = False,
    bootstrap: bool = False,
):
    """晚间取得净值、登记频率预测及模拟订单；舆情预测另由Codex登记。"""
    session = _live_session(ctx, live_config)
    report = session.cycle(fetch=not use_snapshot, bootstrap=bootstrap)
    output(
        {
            "status": report["status"],
            "report": str(session.root / "report.json"),
            "handoff": str(session.root / "cycle-latest.json"),
        }
    )


@app.command("forward-refresh")
@friendly_errors
def forward_refresh(ctx: typer.Context, live_config: Path = Path("config/forward.json")):
    """更新净值、既有预测结算和模拟持仓估值，不产生新订单。"""
    session = _live_session(ctx, live_config)
    report = session.refresh()
    output({"status": report["status"], "report": str(session.root / "report.json")})


@app.command("forward-apply")
@friendly_errors
def forward_apply(
    ctx: typer.Context,
    method_id: str,
    live_config: Path = Path("config/forward.json"),
    fund_code: str | None = None,
):
    """将完整预测或显式选定的单基金预测交给模拟账户。"""
    from .main_strategy_auto_route import apply_selected, refresh_local_report, select_route
    from .main_strategy_cli_interlock import require_legacy_cli_clear
    from .shadow_v3_orchestration import prepare_action

    session = _live_session(ctx, live_config)
    with session.lock:
        cycle = read_json(session.root / "cycle-latest.json")
        funds = [fund_code] if fund_code is not None else list(session.funds)
        routes = {
            code: select_route(
                session,
                target_date=cycle["target_nav_date"],
                fund_code=code,
                sentiment_method_id=method_id,
            )
            for code in funds
        }
        if all(value["route"] == "legacy_sentiment" for value in routes.values()):
            require_legacy_cli_clear(
                session, target_date=cycle["target_nav_date"], fund_codes=funds
            )
            report = session.apply_sentiment(method_id, fund_code=fund_code)
            status = report["status"]
            report_update = {"status": "updated_by_legacy_application"}
        else:
            statuses = []
            report_path = session.root / "report.json"
            previous = None
            previous_error = None
            if report_path.exists():
                try:
                    previous = read_json(report_path)
                    if not isinstance(previous, dict):
                        raise ValueError("previous report is not an object")
                except (OSError, ValueError, TypeError) as exc:
                    previous_error = f"{type(exc).__name__}: {exc}"
            future_applied = False
            shadow_pending = False
            for code in funds:
                try:
                    route = apply_selected(session, routes[code])
                    routes[code] = route
                    if route["route"] == "legacy_sentiment":
                        require_legacy_cli_clear(
                            session, target_date=cycle["target_nav_date"], fund_codes=[code]
                        )
                        result = session.apply_sentiment(method_id, fund_code=code)
                        statuses.append(result["status"])
                    else:
                        execution = route.get("execution", {})
                        execution_status = execution.get("status", "waiting")
                        statuses.append(execution_status)
                        if isinstance(execution.get("receipt"), dict):
                            future_applied = True
                            intent = execution.get("receipt", {}).get("intent", {})
                            if intent.get("action") in {"buy", "sell"}:
                                action_id = route.get("action_id") or (
                                    route.get("action", {}).get("event", {}).get("record_id")
                                )
                                if action_id:
                                    try:
                                        route["shadow_supervision"] = prepare_action(
                                            session, action_id=action_id
                                        )
                                    except Exception as exc:
                                        route["shadow_supervision"] = {
                                            "status": "unknown",
                                            "reason": "v3_shadow_preparation_failed",
                                            "detail": f"{type(exc).__name__}: {exc}",
                                        }
                                else:
                                    route["shadow_supervision"] = {
                                        "status": "unknown",
                                        "reason": "v3_action_id_unavailable",
                                    }
                                if route["shadow_supervision"]["status"] != "submitted":
                                    shadow_pending = True
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                    routes[code] = {**routes[code], "error": f"{type(exc).__name__}: {exc}"}
                    statuses.append("unknown")
            status = (
                "completed"
                if all(value in {"recorded", "observed", "ok", "provisional"} for value in statuses)
                else "partial"
            )
            if shadow_pending:
                status = "partial"
            if future_applied:
                report_update = (
                    {"status": "failed", "detail": previous_error}
                    if previous_error
                    else refresh_local_report(session, previous)
                )
                if report_update["status"] != "updated":
                    status = "partial"
            else:
                report_update = {"status": "no_future_application"}
    output(
        {
            "status": status,
            "report": str(session.root / "report.json"),
            "report_update": report_update,
            "routing": routes,
        }
    )


@app.command("forward-distribution-status")
@friendly_errors
def forward_distribution_status(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """检查已有三账户的初始政策指纹及现金分红选择，不取数或初始化账户。"""
    output(_live_session(ctx, live_config, require_existing=True).distribution_status())


@app.command("forward-trade-success")
@friendly_errors
def forward_trade_success(
    ctx: typer.Context,
    account: str = "sentiment",
    live_config: Path = Path("config/forward.json"),
):
    """只读统计已核验的模拟交易；20 笔且净盈利比例超过 50% 满足阈值。"""
    from .daily_supervision import read_account_snapshots
    from .live import load_live
    from .trade_success import summarize

    if account not in {"sentiment", "frequency"}:
        raise ValueError("账户须为 sentiment 或 frequency")
    selected = live_config if live_config.is_absolute() else ctx.obj["root"] / live_config
    settings = load_live(selected)
    path = ctx.obj["root"] / settings.root / "paper.sqlite3"
    view = read_account_snapshots(path, account)
    output(summarize(account, view["snapshots"], view["state"]))


@contextmanager
def _existing_research_session(
    project_root,
    live_config,
    account,
    *,
    read_only=False,
    paper_write_lock=False,
    require_enabled=False,
):
    """在既有账户和固定账本目录上构造会话。"""
    import os
    import sqlite3
    import stat
    from contextlib import ExitStack, closing

    from .live import LiveSession, load_live
    from .paper import PaperStore

    if read_only and paper_write_lock:
        raise ValueError("read-only session cannot acquire a paper write transaction")
    if (
        not account
        or len(set(account)) != len(account)
        or any(a not in {"frequency", "sentiment"} for a in account)
    ):
        raise ValueError("账户须为唯一的 frequency 或 sentiment")
    selected = live_config if live_config.is_absolute() else project_root / live_config
    settings = load_live(selected)
    if require_enabled and not settings.enabled:
        raise ValueError("forward configuration is disabled")
    root = project_root / settings.root
    database = root / "paper.sqlite3"
    PaperStore.require_existing_accounts(database, account)
    ledger_root = root / "ledger"
    if not hasattr(os, "O_DIRECTORY"):
        raise ValueError("directory identity handle unsupported on this platform")
    try:
        ledger_fd = os.open(ledger_root, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as exc:
        raise ValueError("existing forward ledger required") from exc
    with ExitStack() as resources:
        resources.callback(os.close, ledger_fd)
        ledger_stat = os.fstat(ledger_fd)
        if not stat.S_ISDIR(ledger_stat.st_mode):
            raise ValueError("existing forward ledger required")
        ledger_identity = (ledger_stat.st_dev, ledger_stat.st_ino)
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if (
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='requests'"
                ).fetchone()
                is None
            ):
                raise ValueError("existing request table required")

        class ExistingPaperStore(PaperStore):
            """仅打开既有账户库；按需允许为预检取得 SQLite 写事务。"""

            def __init__(self, path, clock=None):
                self.path = str(Path(path))
                self.clock = clock
                try:
                    with closing(self._connect()) as db:
                        db.execute("SELECT id, state FROM accounts LIMIT 0")
                        db.execute(
                            "SELECT account, request, payload, order_id FROM requests LIMIT 0"
                        )
                except (sqlite3.Error, OSError) as exc:
                    raise ValueError("existing paper account database required") from exc

            def _connect(self):
                mode = "rw" if paper_write_lock else "ro"
                uri = Path(self.path).resolve(strict=False).as_uri() + f"?mode={mode}"
                return sqlite3.connect(uri, uri=True, timeout=30, isolation_level=None)

        class ExistingDirectoryLock:
            """复用原账本文件锁，获得锁后校验目录仍为预检时的 inode。"""

            def __init__(self, path, expected):
                from filelock import FileLock

                self.path, self.expected = Path(path), expected
                self.inner = FileLock(str(self.path / ".ledger.lock"), timeout=10)

            def check(self):
                try:
                    current = self.path.stat()
                    if not self.path.is_dir() or (current.st_dev, current.st_ino) != self.expected:
                        raise ValueError("existing forward ledger identity changed")
                except OSError as exc:
                    raise ValueError("existing forward ledger unavailable") from exc

            def __enter__(self):
                self.inner.acquire()
                try:
                    self.check()
                except BaseException:
                    self.inner.release()
                    raise
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.inner.release()

        class ExistingLedger(Ledger):
            """研究入口的 Ledger 使用预检身份，禁止构造时创建目录。"""

            def __init__(self, path, clock=None):
                self.root = Path(path)
                self.clock = clock
                self.lock = ExistingDirectoryLock(self.root, ledger_identity)
                self.lock.check()

            def _read(self, name):
                self.lock.check()
                return super()._read(name)

            def _append(self, name, item):
                self.lock.check()
                if read_only:
                    raise ValueError("read-only ledger")
                return super()._append(name, item)

        session = LiveSession(
            settings,
            project_root,
            paper_factory=ExistingPaperStore,
            ledger_factory=ExistingLedger,
        )
        yield session


def _sentiment_artifacts(request, request_file):
    """读取请求附件并核对实际字节，供预检与冻结共用。"""
    artifacts = []
    for item in request.raw_artifacts:
        source = item.path if item.path.is_absolute() else request_file.parent / item.path
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != item.sha256:
            raise ValueError("raw artifact bytes do not match declared SHA256")
        artifacts.append(dict(evidence_id=item.evidence_id, kind=item.kind, bytes=raw))
    return artifacts


class MissingDecisionRequest(BaseModel):
    """缺证决策的调用方声明及关联身份。"""

    model_config = ConfigDict(extra="forbid")
    policy_id: str
    cycle_id: str
    fund_code: str
    dispatch_id: str
    rejected_evidence: dict[str, dict[str, str]] | None = None
    direct_evidence_ids: list[str] = Field(default_factory=list)
    capture_reviews: dict[str, dict[str, str]] = Field(default_factory=dict)


@app.command("forward-missing-prepare")
@friendly_errors
def forward_missing_prepare(
    ctx: typer.Context,
    defaults_file: Path = Path("config/sentiment-missing-defaults.json"),
    live_config: Path = Path("config/forward.json"),
):
    """按实际开放日准备未来缺证回退政策。"""
    from .sentiment_missing_defaults import MissingPolicyDefaults, prepare_missing_policy

    path = defaults_file if defaults_file.is_absolute() else ctx.obj["root"] / defaults_file
    defaults = MissingPolicyDefaults.model_validate(read_json(path))
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = prepare_missing_policy(session, defaults)
    output(result)


@app.command("forward-missing-policy-register")
@friendly_errors
def forward_missing_policy_register(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """在生效前登记本轮无有效材料时的回退规则。"""
    from .sentiment_missing_policy import MissingPolicyRequest, register_missing_policy

    request = MissingPolicyRequest.model_validate(read_json(request_file))
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_missing_policy(session, request)
    output(result)


@app.command("forward-missing-policy-read")
@friendly_errors
def forward_missing_policy_read(
    ctx: typer.Context, policy_id: str, live_config: Path = Path("config/forward.json")
):
    """读取并复验已有缺证政策。"""
    from .sentiment_missing_policy import read_missing_policy

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = read_missing_policy(session, policy_id)
    output(result)


@app.command("forward-missing-decision")
@friendly_errors
def forward_missing_decision(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """按实际采集和审阅声明冻结单基金缺证决策。"""
    from .main_strategy_cli_interlock import require_legacy_cli_clear
    from .sentiment_missing_decision import _cycle_baseline, freeze_missing_decision

    request = MissingDecisionRequest.model_validate(read_json(request_file))
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        with session.lock:
            cycle, _, _ = _cycle_baseline(session, request.cycle_id, request.fund_code)
            require_legacy_cli_clear(
                session,
                target_date=cycle["context"]["target_nav_date"],
                fund_codes=[request.fund_code],
            )
            result = freeze_missing_decision(session, **request.model_dump())
    output(result)


@app.command("forward-missing-decision-read")
@friendly_errors
def forward_missing_decision_read(
    ctx: typer.Context, decision_id: str, live_config: Path = Path("config/forward.json")
):
    """读取并复验已有缺证决策。"""
    from .sentiment_missing_decision import read_missing_decision

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = read_missing_decision(session, decision_id)
    output(result)


@app.command("forward-missing-list")
@friendly_errors
def forward_missing_list(ctx: typer.Context, live_config: Path = Path("config/forward.json")):
    """只读发现政策和决策，并逐条报告其当前证明状态。"""
    from .sentiment_missing_discovery import list_missing_records

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = list_missing_records(session)
    output(result)


@app.command("forward-missing-apply")
@friendly_errors
def forward_missing_apply(
    ctx: typer.Context, decision_id: str, live_config: Path = Path("config/forward.json")
):
    """复验缺证决策并按冻结规则提交模拟申请。"""
    from .main_strategy_cli_interlock import require_legacy_cli_clear
    from .sentiment_missing_apply import apply_missing_decision
    from .sentiment_missing_decision import read_missing_decision

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        with session.lock:
            decision = read_missing_decision(session, decision_id)
            if decision.get("status") == "recorded":
                identity = decision["event"]["identity"]
                require_legacy_cli_clear(
                    session, target_date=identity["target_date"], fund_codes=[identity["fund_code"]]
                )
            result = apply_missing_decision(session, decision_id)
    output(result)


@app.command("forward-main-strategy-v3-register")
@friendly_errors
def forward_main_strategy_v3_register(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """按实际时间登记未来主策略计划。"""
    from .main_strategy_policy_v3 import register_main_strategy_plan

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_main_strategy_plan(session, read_json(request_file))
    output(result)


@app.command("forward-main-strategy-v3-plan")
@friendly_errors
def forward_main_strategy_v3_plan(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """读取已登记的未来主策略计划。"""
    from .main_strategy_policy_v3 import read_main_strategy_plan

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = read_main_strategy_plan(session, plan_id)
    output(result)


@app.command("forward-main-strategy-v3-qualify")
@friendly_errors
def forward_main_strategy_v3_qualify(
    ctx: typer.Context,
    plan_id: str,
    binding_id: str,
    paired_path: Path,
    live_config: Path = Path("config/forward.json"),
):
    """在主计划生效前复核比较结果并登记资格。"""
    from .main_strategy_eligibility_v3 import record_main_strategy_eligibility

    paired_path = paired_path if paired_path.is_absolute() else ctx.obj["root"] / paired_path
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = record_main_strategy_eligibility(
            session, paired_path, plan_id=plan_id, binding_id=binding_id
        )
    output(result)


@app.command("forward-main-strategy-v3-qualification")
@friendly_errors
def forward_main_strategy_v3_qualification(
    ctx: typer.Context,
    eligibility_id: str,
    paired_path: Path,
    live_config: Path = Path("config/forward.json"),
):
    """只读复核已有主策略资格。"""
    from .main_strategy_eligibility_v3 import read_main_strategy_eligibility

    paired_path = paired_path if paired_path.is_absolute() else ctx.obj["root"] / paired_path
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = read_main_strategy_eligibility(session, paired_path, eligibility_id)
    output(result)


@app.command("forward-main-strategy-v3-freeze")
@friendly_errors
def forward_main_strategy_v3_freeze(
    ctx: typer.Context,
    plan_id: str,
    intent_id: str,
    prediction_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """按事前规则冻结单基金动作。"""
    from .main_strategy_rolling_action import freeze_rolling_action

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = freeze_rolling_action(
            session, plan_id=plan_id, intent_id=intent_id, prediction_id=prediction_id
        )
    output(result)


@app.command("forward-main-strategy-v3-apply")
@friendly_errors
def forward_main_strategy_v3_apply(
    ctx: typer.Context,
    action_id: str,
    eligibility_id: str,
    paired_path: Path,
    live_config: Path = Path("config/forward.json"),
):
    """复验资格并应用已冻结的模拟动作。"""
    from .main_strategy_atomic_executor import apply_future_strategy
    from .main_strategy_policy_v3 import _LEGACY_INTERLOCK_READY
    from .shadow_v3_orchestration import prepare_action

    if not _LEGACY_INTERLOCK_READY:
        output(
            {
                "status": "waiting",
                "reason": "legacy_interlock_not_integrated",
                "execution_authorized": False,
            }
        )
        return
    paired_path = paired_path if paired_path.is_absolute() else ctx.obj["root"] / paired_path
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = apply_future_strategy(
            session, action_id=action_id, eligibility_id=eligibility_id, paired_path=paired_path
        )
        if isinstance(result.get("receipt"), dict):
            try:
                shadow = prepare_action(session, action_id=action_id)
            except Exception as exc:
                shadow = {
                    "status": "unknown",
                    "reason": "v3_shadow_preparation_failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            result = {**result, "shadow_supervision": shadow}
            if shadow.get("status") not in {"submitted", "skipped_hold"}:
                result = {**result, "execution_status": result["status"], "status": "partial"}
    output(result)


@app.command("forward-main-strategy-v3-execution")
@friendly_errors
def forward_main_strategy_v3_execution(
    ctx: typer.Context, action_id: str, live_config: Path = Path("config/forward.json")
):
    """按当前时刻只读检查已提交的模拟建议与订单。"""
    from .main_strategy_atomic_executor import inspect_existing_execution

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = inspect_existing_execution(session, action_id=action_id)
    output(result)


@app.command("forward-sentiment-input")
@friendly_errors
def forward_sentiment_input(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """按 JSON 冻结单基金舆情输入及实际附件字节。"""
    from .sentiment_input_registry import freeze_sentiment_inputs

    request = SentimentInputRequest.model_validate(read_json(request_file))
    artifacts = _sentiment_artifacts(request, request_file)
    with (
        _existing_research_session(
            ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
        ) as session,
        session.lock,
    ):
        if request.fund_code not in session.funds:
            raise ValueError("fund is not in the selected forward configuration")
        result = freeze_sentiment_inputs(
            session.ledger,
            session.paper,
            cycle_id=request.cycle_id,
            fund_code=request.fund_code,
            method_id=request.method_id,
            evidence_ids=request.evidence_ids,
            sentiment_snapshot_ids=request.sentiment_snapshot_ids,
            information_cutoff=request.information_cutoff,
            raw_artifacts=artifacts,
        )
        output(
            dict(
                created=result["created"],
                bundle_id=result["event"]["bundle_id"],
                event=result["event"],
                receipt=result["receipt"],
                proof=result["proof"],
                completion=result["completion"],
                completion_observation=result["completion_observation"],
                completion_persistence_status=result["completion_persistence_status"],
                cycle_order_authentication=result["cycle_order_authentication"],
                source_authentication=result["source_authentication"],
                inference_authentication=result["inference_authentication"],
                prediction_order_authentication=result["prediction_order_authentication"],
            )
        )


@app.command("forward-sentiment-intent")
@friendly_errors
def forward_sentiment_intent(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """按 JSON 事前冻结完整预测请求。"""
    from .sentiment_forecast_intent import freeze_forecast_intent

    request = SentimentIntentRequest.model_validate(read_json(request_file))
    with (
        _existing_research_session(
            ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
        ) as session,
        session.lock,
    ):
        if request.request.fund_code not in session.funds:
            raise ValueError("fund is not in the selected forward configuration")
        result = freeze_forecast_intent(
            session.ledger, session.paper, bundle_id=request.bundle_id, request=request.request
        )
        output(
            dict(
                created=result["created"],
                intent_id=result["event"]["intent_id"],
                event=result["event"],
                completion=result["completion"],
                completion_observation=result["completion_observation"],
                completion_observation_ack=result["completion_observation_ack"],
                completion_persistence_status=result["completion_persistence_status"],
                cycle_order_authentication=result["cycle_order_authentication"],
                input_order_authentication=result["input_order_authentication"],
                source_authentication=result["source_authentication"],
                inference_authentication=result["inference_authentication"],
                execution_eligibility=result["execution_eligibility"],
                clock_assumption=result["clock_assumption"],
                clock_authentication=result["clock_authentication"],
                independent_time_authentication=result["independent_time_authentication"],
                final_commit_persistence_time_authentication=result[
                    "final_commit_persistence_time_authentication"
                ],
            )
        )


@app.command("forward-sentiment-predict")
@friendly_errors
def forward_sentiment_predict(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """按已冻结意图登记预测，输出写后观察与时序资格。"""
    from .sentiment_forecast_intent import add_sentiment_forecast, read_forecast_intent

    request = SentimentPredictionRequest.model_validate(read_json(request_file))
    with (
        _existing_research_session(
            ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
        ) as session,
        session.lock,
    ):
        intent = read_forecast_intent(session.ledger, session.paper, request.intent_id)
        if intent["request"].fund_code not in session.funds:
            raise ValueError("fund is not in the selected forward configuration")
        result = add_sentiment_forecast(session.ledger, session.paper, intent_id=request.intent_id)
        output(
            dict(
                intent_id=request.intent_id,
                prediction=result["prediction"].model_dump(mode="json"),
                persistence_observation=result["persistence_observation"],
                prediction_persistence_status=result["prediction_persistence_status"],
                prediction_order_authentication=result["prediction_order_authentication"],
                timing_score_eligibility=result["timing_score_eligibility"],
                cycle_order_authentication=result["cycle_order_authentication"],
                authenticated_timing_score_eligibility=result[
                    "authenticated_timing_score_eligibility"
                ],
                source_authentication=result["source_authentication"],
                inference_authentication=result["inference_authentication"],
                execution_eligibility=result["execution_eligibility"],
                clock_assumption=result["clock_assumption"],
                clock_authentication=result["clock_authentication"],
                independent_time_authentication=result["independent_time_authentication"],
                final_commit_persistence_time_authentication=result[
                    "final_commit_persistence_time_authentication"
                ],
            )
        )


@app.command("forward-workflow-start")
@friendly_errors
def forward_workflow_start(
    ctx: typer.Context,
    kind: str,
    slot: str,
    cycle_id: str | None = None,
    live_config: Path = Path("config/forward.json"),
):
    """登记预测或刷新运行，slot 使用稳定的实际计划时段身份。"""
    from .forward_workflow_progress import start_run

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = start_run(session, kind=kind, slot=slot, cycle_id=cycle_id)
    output(result)


@app.command("forward-workflow-stage-start")
@friendly_errors
def forward_workflow_stage_start(
    ctx: typer.Context,
    run_id: str,
    stage: str,
    attempt_key: str,
    fund_code: str | None = None,
    subject: str | None = None,
    recovery_file: Path | None = None,
    live_config: Path = Path("config/forward.json"),
):
    """登记阶段尝试，重试时可交接已核查的恢复依据文件。"""
    from .forward_workflow_progress import start_stage

    recovery = read_json(recovery_file) if recovery_file is not None else None
    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = start_stage(
            session,
            run_id,
            stage=stage,
            attempt_key=attempt_key,
            fund_code=fund_code,
            subject=subject,
            recovery=recovery,
        )
    output(result)


@app.command("forward-workflow-stage-finish")
@friendly_errors
def forward_workflow_stage_finish(
    ctx: typer.Context,
    run_id: str,
    stage: str,
    attempt_key: str,
    outcome: str,
    fund_code: str | None = None,
    subject: str | None = None,
    refs_file: Path | None = None,
    detail: str | None = None,
    live_config: Path = Path("config/forward.json"),
):
    """记录调用者取得的阶段结果和引用。"""
    from .forward_workflow_progress import finish_stage

    refs = read_json(refs_file) if refs_file is not None else None
    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = finish_stage(
            session,
            run_id,
            stage=stage,
            attempt_key=attempt_key,
            outcome=outcome,
            fund_code=fund_code,
            subject=subject,
            refs=refs,
            detail=detail,
        )
    output(result)


@app.command("forward-workflow-status")
@friendly_errors
def forward_workflow_status(
    ctx: typer.Context, run_id: str, live_config: Path = Path("config/forward.json")
):
    """读取阶段声明、缺失、迟到与需要先核查的中断。"""
    from .forward_workflow_progress import inspect_run

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = inspect_run(session, run_id)
    output(result)


@app.command("forward-handoff-plan")
@friendly_errors
def forward_handoff_plan(
    ctx: typer.Context, budget: Path, live_config: Path = Path("config/forward.json")
):
    """绑定当前周期并固定已登记调用预算。"""
    from .terra_handoff_live import freeze

    with _existing_research_session(ctx.obj["root"], live_config, ["frequency"]) as session:
        result = freeze(session, read_json(budget))
    output(result)


@app.command("forward-handoff-capture")
@friendly_errors
def forward_handoff_capture(
    ctx: typer.Context,
    plan_id: str,
    search_run_id: str,
    raw_path: Path,
    kind: str,
    live_config: Path = Path("config/forward.json"),
):
    """关联已有 SearchRun 及其原文文件。"""
    from .terra_handoff_live import capture

    with _existing_research_session(ctx.obj["root"], live_config, ["frequency"]) as session:
        result = capture(session, plan_id, kind, search_run_id, raw_path)
    output(result)


@app.command("forward-handoff-status")
@friendly_errors
def forward_handoff_status(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """读取现有交接计划与缺口。"""
    from .terra_handoff_live import status

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency"], read_only=True
    ) as session:
        result = status(session, plan_id)
    output(result)


@app.command("forward-collection-plan")
@friendly_errors
def forward_collection_plan(
    ctx: typer.Context, spec: Path, live_config: Path = Path("config/forward.json")
):
    """固定多子会话采集范围、各自预算和截止时间。"""
    from .collection_dispatch import freeze_dispatch

    request = read_json(spec)
    if not isinstance(request, dict) or set(request) != {
        "handoff_plan_id",
        "output_root",
        "information_cutoff",
        "join_deadline",
        "workers",
    }:
        raise ValueError("采集计划字段无效")
    with _existing_research_session(ctx.obj["root"], live_config, ["frequency"]) as session:
        with session.lock:
            result = freeze_dispatch(session.ledger, **request)
    output(result)


@app.command("forward-collection-result")
@friendly_errors
def forward_collection_result(
    ctx: typer.Context, spec: Path, live_config: Path = Path("config/forward.json")
):
    """登记已有子会话的实际返回及捕获身份。"""
    from .collection_dispatch import record_worker_result

    request = read_json(spec)
    required = {
        "dispatch_id",
        "worker_id",
        "status",
        "started_at",
        "completed_at",
        "usage",
        "capture_ids",
    }
    if (
        not isinstance(request, dict)
        or not required <= set(request)
        or not set(request) <= required | {"error"}
    ):
        raise ValueError("采集结果字段无效")
    with _existing_research_session(ctx.obj["root"], live_config, ["frequency"]) as session:
        with session.lock:
            result = record_worker_result(session.ledger, **request)
    output(result)


@app.command("forward-collection-summary")
@friendly_errors
def forward_collection_summary(
    ctx: typer.Context, dispatch_id: str, live_config: Path = Path("config/forward.json")
):
    """汇合已登记材料并分别报告信息与汇合截止状态。"""
    from .collection_report_diagnostics import summarize_with_report_status

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency"], read_only=True
    ) as session:
        with session.lock:
            result = summarize_with_report_status(session.ledger, dispatch_id)
    output(result)


@app.command("forward-collection-input-audit")
@friendly_errors
def forward_collection_input_audit(
    ctx: typer.Context,
    dispatch_id: str,
    bundle_id: str,
    direct_evidence: Annotated[list[str] | None, typer.Option("--direct-evidence")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """逐条核对已冻结输入与广域采集的本地关联。"""
    from .collection_input_audit import audit_collection_input

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = audit_collection_input(
            session, dispatch_id, bundle_id, direct_evidence_ids=direct_evidence or ()
        )
    output(result)


@app.command("forward-collection-preflight")
@friendly_errors
def forward_collection_preflight(
    ctx: typer.Context,
    dispatch_id: str,
    request_file: Path,
    direct_evidence: Annotated[list[str] | None, typer.Option("--direct-evidence")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """冻结前预检单基金输入与广域采集的本地关联。"""
    from .collection_input_preflight import preflight_collection_input

    request = SentimentInputRequest.model_validate(read_json(request_file))
    artifacts = _sentiment_artifacts(request, request_file)
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = preflight_collection_input(
            session,
            dispatch_id=dispatch_id,
            cycle_id=request.cycle_id,
            fund_code=request.fund_code,
            method_id=request.method_id,
            evidence_ids=request.evidence_ids,
            sentiment_snapshot_ids=request.sentiment_snapshot_ids,
            information_cutoff=request.information_cutoff,
            direct_evidence_ids=direct_evidence or (),
            raw_artifacts=artifacts,
        )
    output(result)


@app.command("forward-trade-research")
@friendly_errors
def forward_trade_research(
    ctx: typer.Context,
    account: Annotated[list[str], typer.Option("--account", help="策略账户，可重复指定")] = ...,
    live_config: Path = Path("config/forward.json"),
    n_splits: Annotated[int, typer.Option(min=2)] = 2,
    min_train_samples: Annotated[int, typer.Option(min=2)] = 4,
):
    """对既有可信案例运行离线开发评价。"""
    from .trade_research import research_live_trade_cases

    with _existing_research_session(ctx.obj["root"], live_config, account) as session:
        result = research_live_trade_cases(
            session, account, n_splits=n_splits, min_train_samples=min_train_samples
        )
    output(result)
    if result["status"] in {"failed", "partial", "stale"}:
        raise typer.Exit(code=1)


@app.command("forward-provisional-trade-research")
@friendly_errors
def forward_provisional_trade_research(
    ctx: typer.Context,
    live_config: Path = Path("config/forward.json"),
    n_splits: Annotated[int, typer.Option(min=2)] = 2,
    min_train_samples: Annotated[int, typer.Option(min=2)] = 4,
):
    """归档舆情模拟交易的暂定案例并评价非 LLM 候选。"""
    from .provisional_trade_research import research_provisional_trade_cases

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = research_provisional_trade_cases(
            session, n_splits=n_splits, min_train_samples=min_train_samples
        )
    output(result)
    if result["status"] in {"failed", "partial", "stale"}:
        raise typer.Exit(code=1)


@app.command("forward-provisional-select")
@friendly_errors
def forward_provisional_select(
    ctx: typer.Context,
    run_id: Annotated[str, typer.Option("--run-id")] = ...,
    policy_file: Annotated[Path, typer.Option("--policy-file")] = Path(
        "config/trade-candidate-development-policy.json"
    ),
    live_config: Path = Path("config/forward.json"),
):
    """重算暂定交易收益候选并返回开发选择。"""
    from .provisional_candidate_selection import plan_provisional_candidate

    policy = json.loads(policy_file.read_bytes())
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = plan_provisional_candidate(session, run_id, policy)
    output(result)


@app.command("forward-shadow-daily-cases")
@friendly_errors
def forward_shadow_daily_cases(
    ctx: typer.Context,
    live_config: Path = Path("config/forward.json"),
):
    """归档影子买卖建议已有的日度模拟观察。"""
    from .shadow_learning_archive import archive_shadow_daily_cases

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = archive_shadow_daily_cases(session)
    output(result)


@app.command("forward-provisional-publish")
@friendly_errors
def forward_provisional_publish(
    ctx: typer.Context,
    run_id: Annotated[str, typer.Option("--run-id")] = ...,
    policy_file: Annotated[Path, typer.Option("--policy-file")] = Path(
        "config/trade-candidate-development-policy.json"
    ),
    live_config: Path = Path("config/forward.json"),
):
    """拟合并登记已选中的暂定模拟收益候选。"""
    from .provisional_model_registry import publish_provisional_candidate

    policy = json.loads(policy_file.read_bytes())
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = publish_provisional_candidate(session, run_id, policy)
    output(result)


@app.command("forward-provisional-model-status")
@friendly_errors
def forward_provisional_model_status(
    ctx: typer.Context, model_id: str, live_config: Path = Path("config/forward.json")
):
    """检查本地暂定候选与其训练案例版本。"""
    from .provisional_model_registry import inspect_provisional_candidate

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = inspect_provisional_candidate(session, model_id)
    output(result)


@app.command("forward-provisional-models")
@friendly_errors
def forward_provisional_models(ctx: typer.Context, live_config: Path = Path("config/forward.json")):
    """列出已登记的暂定候选及其当前训练案例状态。"""
    from . import provisional_model_registry as registry
    from .paper import _instant

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        with session.lock, session.ledger.lock:
            entries, _ = registry._records(session.ledger, _instant(session.clock()))
            result = []
            for entry in entries:
                try:
                    status = registry.inspect_provisional_candidate(session, entry["model_id"])
                except (ValueError, OSError) as exc:
                    status = {
                        "model_id": entry["model_id"],
                        "status": "unknown",
                        "reason": str(exc),
                    }
                result.append({**status, "recorded_at": entry["recorded_at"]})
    output({"models": result})


@app.command("forward-provisional-profit-signal")
@friendly_errors
def forward_provisional_profit_signal(
    ctx: typer.Context,
    model_id: Annotated[str, typer.Option("--model-id")] = ...,
    intent_id: Annotated[str, typer.Option("--intent-id")] = ...,
    prediction_id: Annotated[str, typer.Option("--prediction-id")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """冻结已登记模型对当前预测的暂定最终净盈利概率。"""
    from .provisional_future_signal import freeze_provisional_profit_signal

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = freeze_provisional_profit_signal(
            session, model_id=model_id, intent_id=intent_id, prediction_id=prediction_id
        )
    output(result)


@app.command("forward-provisional-future-evaluation")
@friendly_errors
def forward_provisional_future_evaluation(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """评价已结清模拟交易上的未来收益信号与冻结基线。"""
    from .provisional_future_evaluation import evaluate_provisional_future_signals

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_provisional_future_signals(session)
    output(result)


@app.command("forward-shadow-horizon-prepare")
@friendly_errors
def forward_shadow_horizon_prepare(
    ctx: typer.Context,
    holding_sessions: Annotated[int, typer.Option(min=1, max=1000)] = 10,
    window_days: Annotated[int, typer.Option(min=1, max=3650)] = 30,
    minimum_lead_minutes: Annotated[int, typer.Option(min=1, max=1440)] = 10,
    exit_submission_cutoff: str = "23:30:00",
    live_config: Path = Path("config/forward.json"),
):
    """事前准备逐建议影子期限协议，复用已登记窗口。"""
    from .shadow_advice_horizon_defaults import prepare_default_protocol

    session = _live_session(ctx, live_config, require_existing=True)
    output(
        prepare_default_protocol(
            session,
            {
                "holding_sessions": holding_sessions,
                "window_days": window_days,
                "minimum_lead_minutes": minimum_lead_minutes,
                "exit_submission_cutoff": exit_submission_cutoff,
            },
        )
    )


@app.command("forward-shadow-v3-recover")
@friendly_errors
def forward_shadow_v3_recover(ctx: typer.Context, live_config: Path = Path("config/forward.json")):
    """扫描已有 V3 建议，恢复可执行影子场景并记录已过期的遗漏。"""
    from .shadow_v3_orchestration import scan_actions

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = scan_actions(session)
    output(result)


@app.command("forward-shadow-horizon-step")
@friendly_errors
def forward_shadow_horizon_step(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """使用最近刷新批次推进已登记建议的影子期限监督。"""
    from .shadow_advice_horizon_run import advance_registered_advice

    session = _live_session(ctx, live_config, require_existing=True)
    output(advance_registered_advice(session))


@app.command("forward-shadow-learning")
@friendly_errors
def forward_shadow_learning(
    ctx: typer.Context,
    action: Annotated[str, typer.Option("--action")] = ...,
    horizon: Annotated[int, typer.Option("--horizon", min=1, max=250)] = 1,
    n_splits: Annotated[int, typer.Option(min=2)] = 2,
    min_train_samples: Annotated[int, typer.Option(min=2)] = 4,
    live_config: Path = Path("config/forward.json"),
):
    """准备影子买入或卖出固定开放日期限的样本与隔离折。"""
    from .shadow_trade_learning import prepare_shadow_trade_learning

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = prepare_shadow_trade_learning(
            session,
            action=action,
            horizon=horizon,
            n_splits=n_splits,
            min_train_samples=min_train_samples,
        )
    output(result)


@app.command("forward-shadow-paid-research")
@friendly_errors
def forward_shadow_paid_research(
    ctx: typer.Context,
    action: Annotated[str, typer.Option("--action")],
    training_cutoff: Annotated[str, typer.Option("--training-cutoff")],
    n_splits: Annotated[int, typer.Option(min=2)] = 2,
    min_train_samples: Annotated[int, typer.Option(min=2)] = 4,
    source_overlap_policy: str = "require_verified",
    live_config: Path = Path("config/forward.json"),
):
    """发现到账影子案例，评价买入净利或卖出持有对照的开发候选。"""
    from .paid_shadow_training import discover_and_evaluate_paid_shadow

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = discover_and_evaluate_paid_shadow(
            session,
            action=action,
            training_cutoff=training_cutoff,
            n_splits=n_splits,
            min_train_samples=min_train_samples,
            source_overlap_policy=source_overlap_policy,
        )
    output(result)


@app.command("forward-shadow-paid-research-cycle")
@friendly_errors
def forward_shadow_paid_research_cycle(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """依次推进到账研究计划、候选模型及未来对照评分。"""
    from .paid_shadow_research_workflow import run_research_workflow

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = run_research_workflow(session, project_root=ctx.obj["root"])
    output(result)


@app.command("forward-shadow-paid-research-advance")
@friendly_errors
def forward_shadow_paid_research_advance(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """推进已登记的到账研究计划、候选选择和本机模型登记。"""
    from .paid_shadow_research_daily import advance_research

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = advance_research(session)
    output(result)


@app.command("forward-shadow-paid-adoption-register")
@friendly_errors
def forward_shadow_paid_adoption_register(
    ctx: typer.Context,
    plan_id: str,
    request_file: Path,
    live_config: Path = Path("config/forward.json"),
):
    """在未来窗口前登记逐建议模型采用评价政策。"""
    from .paid_shadow_adoption_policy import register_policy

    request = read_json(request_file)
    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = register_policy(session, plan_id, request)
    output(result)


@app.command("forward-shadow-paid-adoption-read")
@friendly_errors
def forward_shadow_paid_adoption_read(
    ctx: typer.Context, policy_id: str, live_config: Path = Path("config/forward.json")
):
    """只读复核逐建议采用政策及其未来窗口身份。"""
    from .paid_shadow_adoption_policy import read_policy

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = read_policy(session, policy_id)
    output(result)


@app.command("forward-shadow-paid-adoption-assess")
@friendly_errors
def forward_shadow_paid_adoption_assess(
    ctx: typer.Context, policy_id: str, live_config: Path = Path("config/forward.json")
):
    """按冻结政策评价未来到账建议的同例净收益差。"""
    from .paid_shadow_adoption_assessment import assess_policy

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = assess_policy(session, policy_id)
    output(result)


@app.command("forward-shadow-paid-adoption-archive")
@friendly_errors
def forward_shadow_paid_adoption_archive(
    ctx: typer.Context,
    policy_id: str,
    future_start: str,
    live_config: Path = Path("config/forward.json"),
):
    """在指定未来窗口前保存达到研究门槛的评价投影。"""
    from .paid_shadow_adoption_archive import freeze_assessment

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = freeze_assessment(session, policy_id, future_start=future_start)
    output(result)


@app.command("forward-shadow-paid-adoption-read-archive")
@friendly_errors
def forward_shadow_paid_adoption_read_archive(
    ctx: typer.Context, assessment_id: str, live_config: Path = Path("config/forward.json")
):
    """重验已保存采用评价与当前案例投影。"""
    from .paid_shadow_adoption_archive import read_assessment

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = read_assessment(session, assessment_id)
    output(result)


@app.command("forward-shadow-paid-adoption-carrier-plan")
@friendly_errors
def forward_shadow_paid_adoption_carrier_plan(
    ctx: typer.Context,
    carrier_id: str,
    buy_archive: Annotated[str | None, typer.Option("--buy-archive")] = None,
    sell_archive: Annotated[str | None, typer.Option("--sell-archive")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """在窗口开始前登记独立配对账户的研究方向。"""
    from .paid_shadow_adoption_carrier_plan import register_plan

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = register_plan(session, carrier_id, {"buy": buy_archive, "sell": sell_archive})
    output(result)


@app.command("forward-shadow-paid-adoption-carrier-bind")
@friendly_errors
def forward_shadow_paid_adoption_carrier_bind(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """创建并绑定计划对应的独立配对模拟账户。"""
    from .paid_shadow_adoption_carrier import initialize

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = initialize(session, plan_id)
    output(result)


@app.command("forward-shadow-paid-adoption-carrier-read")
@friendly_errors
def forward_shadow_paid_adoption_carrier_read(
    ctx: typer.Context, binding_id: str, live_config: Path = Path("config/forward.json")
):
    """读取并复核独立配对账户的绑定。"""
    from .paid_shadow_adoption_carrier import read_carrier

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = read_carrier(session, binding_id)
    output(result)


@app.command("forward-shadow-paid-adoption-action-freeze")
@friendly_errors
def forward_shadow_paid_adoption_action_freeze(
    ctx: typer.Context,
    assessment_id: str,
    signal_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """在截止前冻结采用研究产生的配对动作。"""
    from .paid_shadow_adoption_action import freeze_action

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = freeze_action(session, assessment_id, signal_id)
    output(result)


@app.command("forward-shadow-paid-adoption-execute")
@friendly_errors
def forward_shadow_paid_adoption_execute(
    ctx: typer.Context,
    binding_id: str,
    action_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """向已绑定的独立配对账户提交冻结的模拟动作。"""
    from .paid_shadow_adoption_executor import apply_action

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = apply_action(session, binding_id, action_id)
    output(result)


@app.command("forward-shadow-paid-adoption-fallback-freeze")
@friendly_errors
def forward_shadow_paid_adoption_fallback_freeze(
    ctx: typer.Context,
    binding_id: str,
    prediction_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """为未选择归档的方向或持有建议固定基线回退动作。"""
    from .paid_shadow_adoption_fallback import freeze_action

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = freeze_action(session, binding_id, prediction_id)
    output(result)


@app.command("forward-shadow-paid-adoption-advance")
@friendly_errors
def forward_shadow_paid_adoption_advance(
    ctx: typer.Context, binding_id: str, live_config: Path = Path("config/forward.json")
):
    """为指定独立账户推进当前预测的配对模拟动作。"""
    from .paid_shadow_adoption_cycle import advance

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = advance(session, binding_id)
    output(result)


@app.command("forward-shadow-paid-adoption-refresh")
@friendly_errors
def forward_shadow_paid_adoption_refresh(
    ctx: typer.Context, binding_id: str, live_config: Path = Path("config/forward.json")
):
    """用最近已保存的净值批次结算独立配对账户。"""
    from .provisional_paired_refresh import refresh_adoption_paired

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        report = read_json(session.root / "report.json")
        if not isinstance(report, dict) or not isinstance(report.get("refresh_batch"), dict):
            raise ValueError("latest forward refresh batch unavailable")
        result = refresh_adoption_paired(session, binding_id, report["refresh_batch"])
    output(result)


@app.command("forward-shadow-paid-plan-prepare")
@friendly_errors
def forward_shadow_paid_plan_prepare(
    ctx: typer.Context,
    defaults_file: Path = Path("config/paid-shadow-plan-defaults.json"),
    selection_policy: Path = Path("config/trade-candidate-development-policy.json"),
    live_config: Path = Path("config/forward.json"),
):
    """按项目配置准备买入及卖出未来研究计划。"""
    from .paid_shadow_plan_defaults import prepare_default_plans

    root = ctx.obj["root"]
    defaults_path = defaults_file if defaults_file.is_absolute() else root / defaults_file
    policy_path = selection_policy if selection_policy.is_absolute() else root / selection_policy
    defaults, policy = read_json(defaults_path), read_json(policy_path)
    with _existing_research_session(
        root, live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = prepare_default_plans(session, defaults=defaults, selection_policy=policy)
    output(result)


@app.command("forward-shadow-paid-plan-register")
@friendly_errors
def forward_shadow_paid_plan_register(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """在截止前登记到账影子研究计划。"""
    from .paid_shadow_freeze import register_plan

    request = read_json(request_file)
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = register_plan(session, request)
    output(result)


@app.command("forward-shadow-paid-plan")
@friendly_errors
def forward_shadow_paid_plan(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """只读检查到账影子研究计划。"""
    from .paid_shadow_freeze import read_plan

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = read_plan(session, plan_id)
    output(result)


@app.command("forward-shadow-paid-freeze")
@friendly_errors
def forward_shadow_paid_freeze(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """按事前计划冻结到账案例和开发评价。"""
    from .paid_shadow_freeze import freeze_evaluation

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = freeze_evaluation(session, plan_id)
    output(result)


@app.command("forward-shadow-paid-evaluation")
@friendly_errors
def forward_shadow_paid_evaluation(
    ctx: typer.Context, evaluation_id: str, live_config: Path = Path("config/forward.json")
):
    """只读检查已冻结的到账影子开发评价。"""
    from .paid_shadow_freeze import read_evaluation

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = read_evaluation(session, evaluation_id)
    output(result)


@app.command("forward-shadow-paid-select")
@friendly_errors
def forward_shadow_paid_select(
    ctx: typer.Context,
    plan_id: str,
    evaluation_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """按事前冻结策略选择到账影子开发候选。"""
    from .paid_shadow_selection import select_candidate

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = select_candidate(session, plan_id=plan_id, evaluation_id=evaluation_id)
    output(result)


@app.command("forward-shadow-paid-selection")
@friendly_errors
def forward_shadow_paid_selection(
    ctx: typer.Context, selection_id: str, live_config: Path = Path("config/forward.json")
):
    """只读检查到账影子开发候选选择。"""
    from .paid_shadow_selection import read_selection

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = read_selection(session, selection_id)
    output(result)


@app.command("forward-shadow-paid-model-publish")
@friendly_errors
def forward_shadow_paid_model_publish(
    ctx: typer.Context,
    selection_id: str,
    candidate: str,
    target: str,
    live_config: Path = Path("config/forward.json"),
):
    """拟合并登记已选择的到账影子模型。"""
    from .paid_shadow_model import publish_model

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = publish_model(
            session, selection_id=selection_id, candidate=candidate, target=target
        )
    output(result)


@app.command("forward-shadow-paid-model")
@friendly_errors
def forward_shadow_paid_model(
    ctx: typer.Context, model_id: str, live_config: Path = Path("config/forward.json")
):
    """只读检查到账影子模型登记和字节哈希。"""
    from .paid_shadow_model import read_model

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = read_model(session, model_id)
    output(result)


@app.command("forward-shadow-paid-future-prepare")
@friendly_errors
def forward_shadow_paid_future_prepare(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """为已有到账影子模型准备未来评价窗口。"""
    from .paid_shadow_future_defaults import prepare_future_plans

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = prepare_future_plans(session)
    output(result)


@app.command("forward-shadow-paid-future-register")
@friendly_errors
def forward_shadow_paid_future_register(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """事前登记到账影子模型的未来评价计划。"""
    from .paid_shadow_future import register_plan

    request = read_json(request_file)
    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = register_plan(session, request)
    output(result)


@app.command("forward-shadow-paid-future-plan")
@friendly_errors
def forward_shadow_paid_future_plan(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """只读检查到账影子模型未来评价计划。"""
    from .paid_shadow_future import read_plan

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = read_plan(session, plan_id)
    output(result)


@app.command("forward-shadow-paid-future-signal")
@friendly_errors
def forward_shadow_paid_future_signal(
    ctx: typer.Context,
    plan_id: str,
    binding_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """按实际建议截止登记模型与频率对照的影子概率。"""
    from .paid_shadow_future import record_signal

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = record_signal(session, plan_id=plan_id, binding_id=binding_id)
    output(result)


@app.command("forward-shadow-paid-future-signal-read")
@friendly_errors
def forward_shadow_paid_future_signal_read(
    ctx: typer.Context, signal_id: str, live_config: Path = Path("config/forward.json")
):
    """只读检查已登记的到账影子未来概率。"""
    from .paid_shadow_future import read_signal

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = read_signal(session, signal_id)
    output(result)


@app.command("forward-shadow-paid-future-advance")
@friendly_errors
def forward_shadow_paid_future_advance(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """发现未来评价计划并推进已有建议的影子信号。"""
    from .paid_shadow_future_daily import advance_signals

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = advance_signals(session)
    output(result)


@app.command("forward-shadow-paid-future-score-all")
@friendly_errors
def forward_shadow_paid_future_score_all(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """逐计划复核未来对照的到账案例和覆盖。"""
    from .paid_shadow_future_daily import score_registered

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = score_registered(session)
    output(result)


@app.command("forward-shadow-paid-future-coverage")
@friendly_errors
def forward_shadow_paid_future_coverage(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """读取事前窗口中的实际建议及影子信号覆盖。"""
    from .paid_shadow_future_evaluation import coverage

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], read_only=True
    ) as session:
        result = coverage(session, plan_id)
    output(result)


@app.command("forward-shadow-paid-future-score")
@friendly_errors
def forward_shadow_paid_future_score(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """复核已到账案例并输出模型与基线的同例评价。"""
    from .paid_shadow_future_evaluation import evaluate

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate(session, plan_id)
    output(result)


@app.command("forward-shadow-research")
@friendly_errors
def forward_shadow_research(
    ctx: typer.Context,
    action: Annotated[str, typer.Option("--action")] = ...,
    horizon: Annotated[int, typer.Option("--horizon", min=1, max=250)] = 1,
    n_splits: Annotated[int, typer.Option(min=2)] = 2,
    min_train_samples: Annotated[int, typer.Option(min=2)] = 4,
    live_config: Path = Path("config/forward.json"),
):
    """评价固定方向及观察期限的影子模拟候选。"""
    from .shadow_trade_training import evaluate_shadow_candidates

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency", "sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_shadow_candidates(
            session,
            action=action,
            horizon=horizon,
            n_splits=n_splits,
            min_train_samples=min_train_samples,
        )
    output(result)
    if result["status"] in {"failed", "partial", "stale"}:
        raise typer.Exit(code=1)


def _paired_path(session, protocol_id):
    """使用固定协议身份定位受控配对库。"""
    if len(protocol_id) != 64 or any(char not in "0123456789abcdef" for char in protocol_id):
        raise ValueError("invalid comparison protocol identity")
    return session.root / "provisional-paired" / f"{protocol_id}.sqlite3"


@app.command("forward-paired-prepare")
@friendly_errors
def forward_paired_prepare(ctx: typer.Context, live_config: Path = Path("config/forward.json")):
    """按工程配置准备未来的独立双臂模拟协议。"""
    from .provisional_comparison_defaults import load_defaults, prepare_default_comparison

    defaults, selection_policy = load_defaults(ctx.obj["root"])
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = prepare_default_comparison(
            session,
            project_root=ctx.obj["root"],
            defaults=defaults,
            selection_policy=selection_policy,
        )
    output(result)


@app.command("forward-paired-list")
@friendly_errors
def forward_paired_list(ctx: typer.Context, live_config: Path = Path("config/forward.json")):
    """发现已登记的配对协议及待结算账户。"""
    from .provisional_paired_discovery import discover_paired_comparisons

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = discover_paired_comparisons(session)
    output(result)


@app.command("forward-paired-initialize")
@friendly_errors
def forward_paired_initialize(
    ctx: typer.Context, policy_file: Path, live_config: Path = Path("config/forward.json")
):
    """登记未来比较协议并初始化独立双账户。"""
    from .provisional_paired_control import initialize_comparison

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = initialize_comparison(session, read_json(policy_file))
    output(result)


@app.command("forward-fixed-paired-prepare")
@friendly_errors
def forward_fixed_paired_prepare(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """按冻结的未来评价和工程配置准备固定期限配对载体。"""
    from .fixed_horizon_paired_defaults import load_defaults, prepare_default_fixed_paired

    fixed, carrier, selection = load_defaults(ctx.obj["root"])
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = prepare_default_fixed_paired(
            session,
            project_root=ctx.obj["root"],
            fixed_defaults=fixed,
            carrier_defaults=carrier,
            selection_policy=selection,
        )
    output(result)


@app.command("forward-fixed-paired-list")
@friendly_errors
def forward_fixed_paired_list(ctx: typer.Context, live_config: Path = Path("config/forward.json")):
    """只读发现固定期限配对策略及待结算账户。"""
    from .fixed_horizon_paired_discovery import discover_fixed_paired

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = discover_fixed_paired(session)
    output(result)


@app.command("forward-fixed-paired-register")
@friendly_errors
def forward_fixed_paired_register(
    ctx: typer.Context,
    protocol_id: str,
    policy_file: Path,
    live_config: Path = Path("config/forward.json"),
):
    """在已控制的双账户载体上事前登记固定期限策略。"""
    from .fixed_horizon_paired_evidence import register_policy

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_policy(
            session,
            _paired_path(session, protocol_id),
            carrier_protocol_id=protocol_id,
            policy=read_json(policy_file),
        )
    output(result)


@app.command("forward-fixed-paired-action")
@friendly_errors
def forward_fixed_paired_action(
    ctx: typer.Context,
    protocol_id: str,
    policy_id: str,
    intent_id: Annotated[str, typer.Option("--intent-id")] = ...,
    prediction_id: Annotated[str, typer.Option("--prediction-id")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """为已登记固定期限策略冻结一只基金的双臂动作。"""
    from .fixed_horizon_paired_evidence import freeze_action

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = freeze_action(
            session,
            _paired_path(session, protocol_id),
            policy_id=policy_id,
            intent_id=intent_id,
            prediction_id=prediction_id,
        )
    output(result)


@app.command("forward-fixed-paired-skip")
@friendly_errors
def forward_fixed_paired_skip(
    ctx: typer.Context,
    protocol_id: str,
    policy_id: str,
    fund_code: str,
    target_date: str,
    reason: str,
    live_config: Path = Path("config/forward.json"),
):
    """为缺少预测的基金固定本轮跳过原因。"""
    from .fixed_horizon_paired_skip import freeze_skip

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = freeze_skip(
            session,
            _paired_path(session, protocol_id),
            policy_id=policy_id,
            fund_code=fund_code,
            target_date=target_date,
            reason=reason,
        )
    output(result)


@app.command("forward-fixed-paired-apply")
@friendly_errors
def forward_fixed_paired_apply(
    ctx: typer.Context,
    protocol_id: str,
    policy_id: str,
    action_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """原子提交或恢复固定期限策略的一只基金模拟结果。"""
    from .fixed_horizon_paired_executor import apply_fixed_action

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = apply_fixed_action(
            session,
            _paired_path(session, protocol_id),
            policy_id=policy_id,
            action_id=action_id,
        )
    output(result)


@app.command("forward-paired-action")
@friendly_errors
def forward_paired_action(
    ctx: typer.Context,
    protocol_id: str,
    intent_id: Annotated[str, typer.Option("--intent-id")] = ...,
    prediction_id: Annotated[str, typer.Option("--prediction-id")] = ...,
    signal_id: Annotated[str | None, typer.Option("--signal-id")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """冻结一只基金的两臂模拟动作。"""
    from .provisional_paired_daily import freeze_action

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = freeze_action(
            session,
            _paired_path(session, protocol_id),
            protocol_id=protocol_id,
            intent_id=intent_id,
            prediction_id=prediction_id,
            signal_id=signal_id,
        )
    output(result)


@app.command("forward-paired-skip")
@friendly_errors
def forward_paired_skip(
    ctx: typer.Context,
    protocol_id: str,
    fund_code: str,
    target_date: str,
    reason: str,
    live_config: Path = Path("config/forward.json"),
):
    """为本轮缺失基金固定明确的跳过原因。"""
    from .provisional_paired_daily import freeze_skip

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = freeze_skip(
            session,
            _paired_path(session, protocol_id),
            protocol_id=protocol_id,
            fund_code=fund_code,
            target_date=target_date,
            reason=reason,
        )
    output(result)


@app.command("forward-paired-apply")
@friendly_errors
def forward_paired_apply(
    ctx: typer.Context,
    protocol_id: str,
    decision_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """原子提交或恢复一只基金的两臂模拟结果。"""
    from .provisional_paired_daily import apply_decision

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = apply_decision(
            session, _paired_path(session, protocol_id), decision_id=decision_id
        )
    output(result)


@app.command("forward-paired-abandon")
@friendly_errors
def forward_paired_abandon(
    ctx: typer.Context,
    protocol_id: str,
    decision_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """记录无法执行的已冻结决策，保留原决策和失败原因。"""
    from .provisional_paired_daily import abandon_decision

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = abandon_decision(
            session, _paired_path(session, protocol_id), decision_id=decision_id
        )
    output(result)


@app.command("forward-paired-refresh")
@friendly_errors
def forward_paired_refresh(
    ctx: typer.Context, protocol_id: str, live_config: Path = Path("config/forward.json")
):
    """用最近一次已有净值批次推进独立双账户。"""
    from .provisional_paired_refresh import refresh_paired

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        report = read_json(session.root / "report.json")
        if not isinstance(report, dict) or not isinstance(report.get("refresh_batch"), dict):
            raise ValueError("latest forward refresh batch unavailable")
        result = refresh_paired(
            session, _paired_path(session, protocol_id), report["refresh_batch"]
        )
    output(result)


@app.command("forward-paired-evaluation")
@friendly_errors
def forward_paired_evaluation(
    ctx: typer.Context, protocol_id: str, live_config: Path = Path("config/forward.json")
):
    """读取已保存的共同净值批次并比较两臂模拟表现。"""
    from .provisional_paired_live_evaluation import evaluate_saved_paired

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_saved_paired(session, _paired_path(session, protocol_id))
    output(result)


@app.command("forward-paired-cases")
@friendly_errors
def forward_paired_cases(
    ctx: typer.Context, protocol_id: str, live_config: Path = Path("config/forward.json")
):
    """审计配对账户的逐批成交、费用和到账状态。"""
    from .provisional_paired_cases import audit_paired_cases

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = audit_paired_cases(session, _paired_path(session, protocol_id))
    output(result)


@app.command("forward-fixed-promotion-register")
@friendly_errors
def forward_fixed_promotion_register(
    ctx: typer.Context,
    protocol_id: str,
    fixed_policy_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """在固定期限配对窗口前登记本机晋升评价口径。"""
    from .fixed_horizon_promotion import register_promotion

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_promotion(
            session, _paired_path(session, protocol_id), fixed_policy_id=fixed_policy_id
        )
    output(result)


@app.command("forward-fixed-promotion-v2-prepare")
@friendly_errors
def forward_fixed_promotion_v2_prepare(
    ctx: typer.Context,
    protocol_id: str,
    fixed_policy_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """按配置事前固定 v2 晋升阈值及评价器身份。"""
    from .fixed_horizon_promotion_defaults import load_defaults, prepare_default_promotion

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = prepare_default_promotion(
            session,
            _paired_path(session, protocol_id),
            fixed_policy_id=fixed_policy_id,
            defaults=lambda: load_defaults(ctx.obj["root"]),
        )
    output(result)


@app.command("forward-fixed-promotion-v2-register")
@friendly_errors
def forward_fixed_promotion_v2_register(
    ctx: typer.Context,
    protocol_id: str,
    fixed_policy_id: str,
    thresholds_file: Path,
    live_config: Path = Path("config/forward.json"),
):
    """在通用载体窗口前登记完整的固定期限收益与风险门槛。"""
    from .fixed_horizon_promotion_v2 import register_promotion

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_promotion(
            session,
            _paired_path(session, protocol_id),
            fixed_policy_id=fixed_policy_id,
            thresholds=read_json(thresholds_file),
        )
    output(result)


@app.command("forward-fixed-promotion-v2-read")
@friendly_errors
def forward_fixed_promotion_v2_read(
    ctx: typer.Context,
    protocol_id: str,
    promotion_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """读取通用载体的事前晋升评价政策。"""
    from .fixed_horizon_promotion_v2 import read_promotion

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_promotion(session, _paired_path(session, protocol_id), promotion_id)
    output(result)


@app.command("forward-fixed-promotion-v2-bind")
@friendly_errors
def forward_fixed_promotion_v2_bind(
    ctx: typer.Context,
    protocol_id: str,
    promotion_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """在窗口前将本机评价实现绑定到 v2 晋升政策。"""
    from .fixed_horizon_promotion_evaluator_binding import register_binding

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_binding(
            session, _paired_path(session, protocol_id), promotion_id=promotion_id
        )
    output(result)


@app.command("forward-fixed-promotion-v2-binding")
@friendly_errors
def forward_fixed_promotion_v2_binding(
    ctx: typer.Context,
    protocol_id: str,
    binding_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """读取事前固定的 v2 本机评价实现绑定。"""
    from .fixed_horizon_promotion_evaluator_binding import read_binding

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_binding(session, _paired_path(session, protocol_id), binding_id)
    output(result)


@app.command("forward-fixed-promotion-v2-evaluate")
@friendly_errors
def forward_fixed_promotion_v2_evaluate(
    ctx: typer.Context,
    protocol_id: str,
    promotion_id: str,
    binding_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """只读评价完整机会和已到账双臂收益。"""
    from .fixed_horizon_promotion_v2_evaluation import evaluate_promotion

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_promotion(
            session,
            _paired_path(session, protocol_id),
            promotion_id=promotion_id,
            binding_id=binding_id,
        )
    output(result)


@app.command("forward-fixed-promotion-read")
@friendly_errors
def forward_fixed_promotion_read(
    ctx: typer.Context,
    protocol_id: str,
    promotion_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """读取并复验已有固定期限配对晋升口径。"""
    from .fixed_horizon_promotion import read_promotion

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_promotion(session, _paired_path(session, protocol_id), promotion_id)
    output(result)


@app.command("forward-fixed-promotion-evaluate")
@friendly_errors
def forward_fixed_promotion_evaluate(
    ctx: typer.Context,
    protocol_id: str,
    promotion_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """读取配对研究证据并报告本机晋升评价状态。"""
    from .fixed_horizon_promotion import evaluate_promotion

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_promotion(session, _paired_path(session, protocol_id), promotion_id)
    output(result)


@app.command("forward-paired-terminal")
@friendly_errors
def forward_paired_terminal(
    ctx: typer.Context, protocol_id: str, live_config: Path = Path("config/forward.json")
):
    """核验两臂清算到账后的本金、费用和最终净收益。"""
    from .provisional_paired_terminal_evaluation import evaluate_paired_terminal

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_paired_terminal(session, _paired_path(session, protocol_id))
    output(result)


@app.command("forward-paired-liquidation-terms")
@friendly_errors
def forward_paired_liquidation_terms(
    ctx: typer.Context, protocol_id: str, live_config: Path = Path("config/forward.json")
):
    """读取配对协议的事前清算条款。"""
    from .provisional_liquidation_terms import read_liquidation_terms

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_liquidation_terms(session, protocol_id)
    output(result)


@app.command("forward-paired-register-liquidation")
@friendly_errors
def forward_paired_register_liquidation(
    ctx: typer.Context, protocol_id: str, live_config: Path = Path("config/forward.json")
):
    """为尚未开始的比较协议固定到期清算条款。"""
    from .provisional_liquidation_terms import LiquidationTerms, register_liquidation_terms

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_liquidation_terms(session, protocol_id, LiquidationTerms())
    output(result)


@app.command("forward-paired-liquidate")
@friendly_errors
def forward_paired_liquidate(
    ctx: typer.Context,
    protocol_id: str,
    redemption_status_file: Annotated[Path | None, typer.Option("--redemption-status-file")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """按已冻结条款申请到期模拟赎回。"""
    from .provisional_paired_liquidation import liquidate_paired

    statuses = read_json(redemption_status_file) if redemption_status_file else None
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = liquidate_paired(
            session,
            _paired_path(session, protocol_id),
            protocol_id=protocol_id,
            redemption_status=statuses,
        )
    output(result)


@app.command("forward-paired-lot-terms")
@friendly_errors
def forward_paired_lot_terms(
    ctx: typer.Context, protocol_id: str, live_config: Path = Path("config/forward.json")
):
    """读取配对协议的逐批赎回条款。"""
    from .provisional_paired_lot_liquidation import read_lot_terms

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_lot_terms(session, protocol_id)
    output(result)


@app.command("forward-paired-register-lots")
@friendly_errors
def forward_paired_register_lots(
    ctx: typer.Context, protocol_id: str, live_config: Path = Path("config/forward.json")
):
    """为尚未开始的比较协议固定逐批赎回条款。"""
    from .provisional_paired_lot_liquidation import register_lot_terms

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_lot_terms(session, protocol_id)
    output(result)


@app.command("forward-paired-liquidate-lots")
@friendly_errors
def forward_paired_liquidate_lots(
    ctx: typer.Context,
    protocol_id: str,
    redemption_status_file: Annotated[Path | None, typer.Option("--redemption-status-file")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """按事前条款逐批提交到期模拟赎回。"""
    from .provisional_paired_lot_liquidation import liquidate_lots

    statuses = read_json(redemption_status_file) if redemption_status_file else None
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = liquidate_lots(
            session,
            _paired_path(session, protocol_id),
            protocol_id=protocol_id,
            redemption_status=statuses,
        )
    output(result)


@app.command("forward-counterfactual-prepare")
@friendly_errors
def forward_counterfactual_prepare(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """按配置准备未来无模型共同影子协议。"""
    from .shadow_counterfactual_defaults import load_defaults, prepare_default_shadow_counterfactual

    defaults = load_defaults(ctx.obj["root"])
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = prepare_default_shadow_counterfactual(
            session, project_root=ctx.obj["root"], defaults=defaults
        )
    output(result)


@app.command("forward-counterfactual-register")
@friendly_errors
def forward_counterfactual_register(
    ctx: typer.Context, policy_file: Path, live_config: Path = Path("config/forward.json")
):
    """事前登记固定持有期的共同影子观察协议。"""
    from .shadow_counterfactual_protocol import register_plan

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_plan(session, read_json(policy_file))
    output(result)


@app.command("forward-counterfactual-plan")
@friendly_errors
def forward_counterfactual_plan(
    ctx: typer.Context, plan_id: str, live_config: Path = Path("config/forward.json")
):
    """读取共同影子观察协议及其事前证明。"""
    from .shadow_counterfactual_protocol import read_plan

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_plan(session, plan_id)
    output(result)


@app.command("forward-counterfactual-list")
@friendly_errors
def forward_counterfactual_list(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """发现共同影子协议及仍待推进的场景。"""
    from .shadow_counterfactual_discovery import discover_shadow_counterfactuals

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = discover_shadow_counterfactuals(session)
    output(result)


@app.command("forward-counterfactual-create")
@friendly_errors
def forward_counterfactual_create(
    ctx: typer.Context,
    plan_id: str,
    intent_id: Annotated[str, typer.Option("--intent-id")] = ...,
    prediction_id: Annotated[str, typer.Option("--prediction-id")] = ...,
    signal_id: Annotated[str | None, typer.Option("--signal-id")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """为符合协议的预测创建独立影子买入场景。"""
    from .shadow_counterfactual_scenario import create_scenario

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = create_scenario(
            session,
            plan_id=plan_id,
            intent_id=intent_id,
            prediction_id=prediction_id,
            signal_id=signal_id,
        )
    output(result)


@app.command("forward-counterfactual-refresh")
@friendly_errors
def forward_counterfactual_refresh(
    ctx: typer.Context,
    scenario_key: str,
    redemption_status: Annotated[str | None, typer.Option("--redemption-status")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """用已有净值批次推进固定期限影子场景。"""
    from .shadow_counterfactual_exit import refresh_scenario

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        report = read_json(session.root / "report.json")
        if not isinstance(report, dict) or not isinstance(report.get("refresh_batch"), dict):
            raise ValueError("latest forward refresh batch unavailable")
        result = refresh_scenario(
            session,
            scenario_key=scenario_key,
            nav_batch=report["refresh_batch"],
            redemption_status=redemption_status,
        )
    output(result)


@app.command("forward-counterfactual-audit")
@friendly_errors
def forward_counterfactual_audit(
    ctx: typer.Context, scenario_key: str, live_config: Path = Path("config/forward.json")
):
    """核对影子场景的成交、费用、资金及固定期限结果。"""
    from .shadow_counterfactual_audit import audit_scenario

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = audit_scenario(session, scenario_key=scenario_key)
    output(result)


@app.command("forward-counterfactual-archive")
@friendly_errors
def forward_counterfactual_archive(
    ctx: typer.Context,
    scenario_key: str,
    fresh_review: Annotated[bool, typer.Option("--fresh-review")] = False,
    live_config: Path = Path("config/forward.json"),
):
    """归档影子场景的审计版本和实际写后观察。"""
    from .shadow_counterfactual_archive import archive_scenario

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = archive_scenario(session, scenario_key=scenario_key, fresh_review=fresh_review)
    output(result)


@app.command("forward-counterfactual-cases")
@friendly_errors
def forward_counterfactual_cases(
    ctx: typer.Context,
    training_cutoff: Annotated[str, typer.Option("--training-cutoff")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """读取训练截止前确认且当前可复核的固定期限案例。"""
    from .shadow_counterfactual_archive import training_cases

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = training_cases(session, training_cutoff=training_cutoff)
    output(result)


@app.command("forward-counterfactual-research")
@friendly_errors
def forward_counterfactual_research(
    ctx: typer.Context,
    plan_id: str,
    training_cutoff: Annotated[str, typer.Option("--training-cutoff")] = ...,
    selection_policy: Path = Path("config/trade-candidate-development-policy.json"),
    n_splits: Annotated[int, typer.Option(min=2)] = 2,
    min_train_samples: Annotated[int, typer.Option(min=2)] = 4,
    live_config: Path = Path("config/forward.json"),
):
    """对固定期限已确认案例执行本地开发候选评价。"""
    from .shadow_counterfactual_training import evaluate_counterfactual_candidates

    policy_path = (
        selection_policy if selection_policy.is_absolute() else ctx.obj["root"] / selection_policy
    )
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_counterfactual_candidates(
            session,
            plan_id=plan_id,
            training_cutoff=training_cutoff,
            policy=read_json(policy_path),
            n_splits=n_splits,
            min_train_samples=min_train_samples,
        )
    output(result)


@app.command("forward-counterfactual-publish")
@friendly_errors
def forward_counterfactual_publish(
    ctx: typer.Context,
    evaluation_file: Path,
    plan_id: Annotated[str, typer.Option("--plan-id")] = ...,
    training_cutoff: Annotated[str, typer.Option("--training-cutoff")] = ...,
    selection_policy: Path = Path("config/trade-candidate-development-policy.json"),
    n_splits: Annotated[int, typer.Option(min=2)] = 2,
    min_train_samples: Annotated[int, typer.Option(min=2)] = 4,
    live_config: Path = Path("config/forward.json"),
):
    """复核开发评价并登记固定期限目标的本地候选模型。"""
    from .shadow_counterfactual_model_registry import publish_counterfactual_model

    policy_path = (
        selection_policy if selection_policy.is_absolute() else ctx.obj["root"] / selection_policy
    )
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = publish_counterfactual_model(
            session,
            evaluation=read_json(evaluation_file),
            policy=read_json(policy_path),
            plan_id=plan_id,
            training_cutoff=training_cutoff,
            n_splits=n_splits,
            min_train_samples=min_train_samples,
        )
    output(result)


@app.command("forward-counterfactual-model-status")
@friendly_errors
def forward_counterfactual_model_status(
    ctx: typer.Context, model_id: str, live_config: Path = Path("config/forward.json")
):
    """核验固定期限目标模型的本地登记和当前可用性。"""
    from .shadow_counterfactual_model_load import inspect_counterfactual_model

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = inspect_counterfactual_model(session, model_id)
    output(result)


@app.command("forward-counterfactual-signal")
@friendly_errors
def forward_counterfactual_signal(
    ctx: typer.Context,
    plan_id: str,
    intent_id: Annotated[str, typer.Option("--intent-id")] = ...,
    prediction_id: Annotated[str, typer.Option("--prediction-id")] = ...,
    model_id: Annotated[str | None, typer.Option("--model-id")] = None,
    live_config: Path = Path("config/forward.json"),
):
    """固定观察机会并记录独立的固定期限收益信号。"""
    from .shadow_counterfactual_future_signal import record_future_signal

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = record_future_signal(
            session,
            plan_id=plan_id,
            intent_id=intent_id,
            prediction_id=prediction_id,
            model_id=model_id,
        )
    output(result)


@app.command("forward-counterfactual-signals")
@friendly_errors
def forward_counterfactual_signals(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """读取固定期限的观察机会及本地信号状态。"""
    from .shadow_counterfactual_future_signal import read_future_signals

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_future_signals(session)
    output(result)


@app.command("forward-counterfactual-evaluation-prepare")
@friendly_errors
def forward_counterfactual_evaluation_prepare(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """按配置和可用模型准备未来评价协议。"""
    from .shadow_counterfactual_evaluation_defaults import (
        load_defaults,
        prepare_default_future_evaluation,
    )

    defaults = load_defaults(ctx.obj["root"])
    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = prepare_default_future_evaluation(session, defaults=defaults)
    output(result)


@app.command("forward-counterfactual-evaluation-list")
@friendly_errors
def forward_counterfactual_evaluation_list(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """发现已登记的固定期限未来评价协议。"""
    from .shadow_counterfactual_evaluation_defaults import discover_future_evaluation_plans

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = discover_future_evaluation_plans(session)
    output(result)


@app.command("forward-counterfactual-evaluation-register")
@friendly_errors
def forward_counterfactual_evaluation_register(
    ctx: typer.Context, policy_file: Path, live_config: Path = Path("config/forward.json")
):
    """在未来窗口开始前登记固定期限模型评价协议。"""
    from .shadow_counterfactual_evaluation_plan import register_future_evaluation

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True, require_enabled=True
    ) as session:
        result = register_future_evaluation(session, read_json(policy_file))
    output(result)


@app.command("forward-counterfactual-evaluation-plan")
@friendly_errors
def forward_counterfactual_evaluation_plan(
    ctx: typer.Context, evaluation_plan_id: str, live_config: Path = Path("config/forward.json")
):
    """读取固定期限模型的未来评价协议。"""
    from .shadow_counterfactual_evaluation_plan import read_future_evaluation

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_future_evaluation(session, evaluation_plan_id)
    output(result)


@app.command("forward-counterfactual-coverage")
@friendly_errors
def forward_counterfactual_coverage(
    ctx: typer.Context, evaluation_plan_id: str, live_config: Path = Path("config/forward.json")
):
    """按预期基金开放日读取未来评价覆盖与缺失状态。"""
    from .shadow_counterfactual_future_coverage import evaluate_expected_coverage

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_expected_coverage(session, evaluation_plan_id=evaluation_plan_id)
    output(result)


@app.command("forward-counterfactual-score")
@friendly_errors
def forward_counterfactual_score(
    ctx: typer.Context, evaluation_plan_id: str, live_config: Path = Path("config/forward.json")
):
    """按共同已结算案例比较固定期限概率与冻结基线。"""
    from .shadow_counterfactual_future_score import evaluate_paired_future_scores

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = evaluate_paired_future_scores(session, evaluation_plan_id=evaluation_plan_id)
    output(result)


@app.command("forward-counterfactual-evaluation-signal")
@friendly_errors
def forward_counterfactual_evaluation_signal(
    ctx: typer.Context,
    evaluation_plan_id: str,
    intent_id: Annotated[str, typer.Option("--intent-id")] = ...,
    prediction_id: Annotated[str, typer.Option("--prediction-id")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """按事前评价协议固定模型并记录未来信号。"""
    from .shadow_counterfactual_evaluation_signal import record_evaluation_signal

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = record_evaluation_signal(
            session,
            evaluation_plan_id=evaluation_plan_id,
            intent_id=intent_id,
            prediction_id=prediction_id,
        )
    output(result)


@app.command("forward-counterfactual-evaluation-signals")
@friendly_errors
def forward_counterfactual_evaluation_signals(
    ctx: typer.Context, live_config: Path = Path("config/forward.json")
):
    """读取事前评价协议绑定的未来信号。"""
    from .shadow_counterfactual_evaluation_signal import read_evaluation_signals

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], paper_write_lock=True
    ) as session:
        result = read_evaluation_signals(session)
    output(result)


@app.command("forward-daily-observation")
@friendly_errors
def forward_daily_observation(
    ctx: typer.Context,
    target_date: str,
    live_config: Path = Path("config/forward.json"),
):
    """只读展示指定目标日各配置基金的冻结预测及信号状态。"""
    from .trade_signal_supervision import observe_daily_predictions

    with _existing_research_session(
        ctx.obj["root"], live_config, ["frequency"], read_only=True
    ) as session:
        result = observe_daily_predictions(session, target_date)
    output(result)


@app.command("forward-signal-supervision")
@friendly_errors
def forward_signal_supervision(
    ctx: typer.Context,
    account: Annotated[list[str], typer.Option("--account", help="策略账户，可重复指定")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """只读展示冻结研究信号与模拟批次监督。"""
    from .trade_signal_supervision import supervise_live_signals

    with _existing_research_session(
        ctx.obj["root"], live_config, account, read_only=True
    ) as session:
        result = supervise_live_signals(session, account)
    output(result)


@app.command("forward-model-evaluation")
@friendly_errors
def forward_model_evaluation(
    ctx: typer.Context,
    account: Annotated[list[str], typer.Option("--account", help="策略账户，可重复指定")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """只读展示日期等权前向模型开发评价。"""
    from .trade_forward_evaluation_live import evaluate_live

    with _existing_research_session(
        ctx.obj["root"], live_config, account, read_only=True
    ) as session:
        result = evaluate_live(session, account)
    output(result)


@app.command("forward-daily-decision")
@friendly_errors
def forward_daily_decision(
    ctx: typer.Context,
    account: Annotated[list[str], typer.Option("--account", help="策略账户，仅指定一次")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """只读展示指定账户的日常候选提醒状态。"""
    from .daily_run_decision_live import decide_live

    if len(account) != 1:
        raise ValueError("须指定一个策略账户")
    with _existing_research_session(
        ctx.obj["root"], live_config, account, read_only=True
    ) as session:
        result = decide_live(session, account[0])
    output(result)


@app.command("forward-provisional-decision")
@friendly_errors
def forward_provisional_decision(
    ctx: typer.Context,
    live_config: Path = Path("config/forward.json"),
):
    """只读核对舆情账户已完成交易及暂定胜率门槛。"""
    from .provisional_workflow_win_rate import decide_provisional_win_rate
    from .workflow_proof_audit import audit_proven_workflow

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        audit = audit_proven_workflow(session, "sentiment")
        decision = decide_provisional_win_rate(audit)
    output({"decision": decision, "audit": audit})


@app.command("forward-provisional-alert-refresh")
@friendly_errors
def forward_provisional_alert_refresh(
    ctx: typer.Context,
    live_config: Path = Path("config/forward.json"),
):
    """复核公告覆盖、登记暂定门槛并列出待处理提醒事件。"""
    from .workflow_alert_refresh import refresh_workflow_alert

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        result = refresh_workflow_alert(session)
    inspection = result["inspection"]
    observation = inspection["provisional_outbox"] if inspection is not None else {}
    output({**observation, **result})


@app.command("forward-provisional-alert-ack")
@friendly_errors
def forward_provisional_alert_ack(
    ctx: typer.Context,
    event_id: str,
    live_config: Path = Path("config/forward.json"),
):
    """标记调用方已处理提醒事件，用户送达状态由投递渠道确认。"""
    from .provisional_alert_outbox import acknowledge_event

    with _existing_research_session(
        ctx.obj["root"], live_config, ["sentiment"], read_only=True
    ) as session:
        with session.lock:
            path = session.root / "provisional-alerts.sqlite3"
            if not path.is_file():
                raise ValueError("提醒事件记录不存在")
            acknowledge_event(path, event_id)
    output(
        {"event_id": event_id, "acknowledgement": "caller_processed", "delivery_status": "unknown"}
    )


def _check_research_accounts(session, run_id, account):
    from .trade_research import _read_runs

    runs = _read_runs(session.ledger, run_id)
    if not runs or set(runs[-1]["identity"]["protocol"]["account_ids"]) != set(account):
        raise ValueError("账户范围与冻结研究不一致")


@app.command("forward-publish-model")
@friendly_errors
def forward_publish_model(
    ctx: typer.Context,
    account: Annotated[list[str], typer.Option("--account", help="策略账户，可重复指定")] = ...,
    run_id: Annotated[str, typer.Option("--run-id")] = ...,
    policy_file: Annotated[Path, typer.Option("--policy-file")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """登记本地开发候选模型。"""
    from .trade_model_publish import publish_live_candidate

    policy = json.loads(policy_file.read_bytes())
    with _existing_research_session(ctx.obj["root"], live_config, account) as session:
        with session.lock:
            with session.ledger.lock:
                _check_research_accounts(session, run_id, account)
        result = publish_live_candidate(session, run_id, policy)
    output(result)


@app.command("forward-freeze-signal")
@friendly_errors
def forward_freeze_signal(
    ctx: typer.Context,
    account: Annotated[list[str], typer.Option("--account", help="策略账户，可重复指定")] = ...,
    prediction_id: Annotated[str, typer.Option("--prediction-id")] = ...,
    policy_file: Annotated[Path, typer.Option("--policy-file")] = ...,
    live_config: Path = Path("config/forward.json"),
):
    """冻结前向研究概率，已冻结记录可在截止后恢复。"""
    from .trade_forward_signals import freeze_live_signal

    policy = json.loads(policy_file.read_bytes())
    with _existing_research_session(ctx.obj["root"], live_config, account) as session:
        result = freeze_live_signal(
            session, prediction_id, policy, mode="local_forward", expected_accounts=account
        )
    output(result)


@app.command("forward-elect-cash")
@friendly_errors
def forward_elect_cash(
    ctx: typer.Context, request_file: Path, live_config: Path = Path("config/forward.json")
):
    """按显式选择JSON为已有三账户启用指定日起的模拟现金分红。"""
    request = json.loads(request_file.read_bytes())
    output(_live_session(ctx, live_config, require_existing=True).elect_cash_distribution(request))


@app.command("forward-register-dividend")
@friendly_errors
def forward_register_dividend(
    ctx: typer.Context, event_file: Path, live_config: Path = Path("config/forward.json")
):
    """向三个模拟账户原子登记已核验的CashDividend公告JSON，不取数或支付。"""
    event = json.loads(event_file.read_bytes())
    output(_live_session(ctx, live_config, require_existing=True).register_cash_dividend(event))


@app.command()
@friendly_errors
def schema(kind: str):
    """输出研究请求、现金分红选择或公告输入的 JSON Schema。"""
    from .collection_review import CollectionPlanInput, CollectionReviewInput
    from .fixed_horizon_paired_policy import FixedHorizonPairedPolicy
    from .fund_risk import FundRiskRequest
    from .paper import CashDistributionElection, CashDividend
    from .provisional_comparison_policy import ProvisionalComparisonPolicy
    from .shadow_counterfactual_evaluation_plan import FutureEvaluationProtocol
    from .shadow_counterfactual_protocol import CounterfactualColdProtocol, CounterfactualProtocol

    models = {
        "cash-election": CashDistributionElection,
        "cash-dividend": CashDividend,
        "fund-risk": FundRiskRequest,
        "search": SearchRunInput,
        "evidence": EvidenceInput,
        "forecast": ForecastInput,
        "forward-sentiment-input": SentimentInputRequest,
        "forward-sentiment-intent": SentimentIntentRequest,
        "forward-sentiment-predict": SentimentPredictionRequest,
        "annotation": AnnotationInput,
        "sentiment": SnapshotInput,
        "evaluation-plan": EvaluationPlanInput,
        "collection-plan": CollectionPlanInput,
        "collection-review": CollectionReviewInput,
        "provisional-comparison": ProvisionalComparisonPolicy,
        "fixed-horizon-paired": FixedHorizonPairedPolicy,
        "counterfactual-protocol": CounterfactualProtocol,
        "counterfactual-cold-protocol": CounterfactualColdProtocol,
        "counterfactual-evaluation": FutureEvaluationProtocol,
    }
    if kind not in models:
        raise ValueError(f"kind 必须是 {', '.join(models)}")
    output(models[kind].model_json_schema())


@app.command("fetch-nav")
@friendly_errors
def fetch_nav(
    ctx: typer.Context,
    fund_code: Annotated[str | None, typer.Option(help="只取该基金；不修改配置")] = None,
    destination: Annotated[Path, typer.Option(help="规范 CSV 输出路径")] = Path("data/nav.csv"),
):
    """调用 AKShare 获取已公布单位净值，保留本次获取时间。"""
    from .market import fetch_nav_history

    codes = [fund_code] if fund_code else ctx.obj["settings"].targets.fund_codes
    if not codes:
        raise ValueError("基金配置为空；取数时显式提供 --fund-code 或先配置基金")
    frames = [fetch_nav_history(code) for code in dict.fromkeys(codes)]
    data = pd.concat(frames, ignore_index=True)
    if data.empty:
        raise ValueError("数据源未返回单位净值，未写出快照")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # 不覆盖旧采集结果，已用于预测的原始数据仍可查阅。
    with destination.open("x", encoding="utf-8", newline="") as handle:
        data.to_csv(handle, index=False)
    output(
        {
            "path": str(destination),
            "rows": len(data),
            "fund_codes": codes,
            "sha256": sha256(destination.read_bytes()).hexdigest(),
            "availability": "observed_at 是本次获取时间，不是历史首次公布时间",
        }
    )


@app.command()
@friendly_errors
def evidence(ctx: typer.Context, path: Path):
    """登记一个网页证据 JSON；相同内容的不同采集记录保留。"""
    output(
        ledger(ctx)
        .add_evidence(EvidenceInput.model_validate(read_json(path)))
        .model_dump(mode="json")
    )


@app.command("search-run")
@friendly_errors
def search_run(ctx: typer.Context, path: Path):
    """登记当前工具实际检索及可见结果；重复查询和 URL 保留，不执行搜索。"""
    output(
        ledger(ctx)
        .add_search_run(SearchRunInput.model_validate(read_json(path)))
        .model_dump(mode="json")
    )


@app.command("inspect-web-response")
@friendly_errors
def inspect_web_response_command(
    path: Path,
    body_text_offset: Annotated[
        list[int] | None,
        typer.Option(
            "--body-text-offset", help="已审阅的行首栏目标记在完整原串中的Unicode偏移；可重复指定"
        ),
    ] = None,
):
    """检查 JSON 中的 raw_response 和可选 results；输出边界，不执行搜索或写账本。"""
    from .web_response import inspect_web_response

    payload = read_json(path)
    if not isinstance(payload, dict) or "raw_response" not in payload:
        raise ValueError("输入 JSON 必须包含 raw_response")
    output(
        inspect_web_response(
            payload["raw_response"],
            results=payload.get("results"),
            body_text_citation_offsets=body_text_offset,
        )
    )


@app.command("prepare-web-capture")
@friendly_errors
def prepare_web_capture_command(
    path: Path,
    outcome: Annotated[str, typer.Option(help="明确声明 completed、partial 或 failed")],
    error: Annotated[str | None, typer.Option(help="partial/failed 的实际错误或缺失说明")] = None,
    method_id: Annotated[str | None, typer.Option(help="调用前已登记的方法 ID；不在此认证")] = None,
    provider: Annotated[
        str, typer.Option(help="实际工具提供方名称；按原调用填写")
    ] = "Codex web.run",
    request_only: Annotated[bool, typer.Option(help="只输出可供 search-run 登记的草稿")] = False,
    body_text_offset: Annotated[
        list[int] | None,
        typer.Option("--body-text-offset", help="已审阅栏目标记的完整原串Unicode偏移；可重复指定"),
    ] = None,
):
    """整理实际保存的 started_at/completed_at/parameters/result；不搜索、不写账本。"""
    from .web_capture import prepare_web_capture

    if request_only and body_text_offset:
        raise ValueError("显式来源解释需保存完整报告，请省略 --request-only")
    report = prepare_web_capture(
        read_json(path),
        outcome=outcome,
        error=error,
        method_id=method_id,
        provider=provider,
        body_text_citation_offsets=body_text_offset,
    )
    output(report["search_run"] if request_only else report)


@app.command("read-web-source")
@friendly_errors
def read_web_source_command(
    path: Path,
    source_index: Annotated[int, typer.Option(help="inspect检查清单中的零起始来源序号")],
    start_character: Annotated[int, typer.Option(help="来源内Unicode字符偏移，非网页行号")] = 0,
    max_characters: Annotated[int, typer.Option(help="每页1至4000字符")] = 2000,
    body_text_offset: Annotated[
        list[int] | None,
        typer.Option("--body-text-offset", help="与检查报告一致的完整原串Unicode偏移；可重复指定"),
    ] = None,
):
    """分段读取真实保存的四字段网页返回；不搜索、不写文件或登记账本。"""
    from .web_capture import read_web_source

    output(
        read_web_source(
            read_json(path),
            source_index=source_index,
            start_character=start_character,
            max_characters=max_characters,
            body_text_citation_offsets=body_text_offset,
        )
    )


@app.command("prepare-web-evidence")
@friendly_errors
def prepare_web_evidence_command(
    ctx: typer.Context,
    path: Path,
    search_run_id: Annotated[str, typer.Option(help="已登记页面调用ID")],
    source_index: Annotated[int, typer.Option(help="页面返回来源序号")],
    start_line: Annotated[int, typer.Option(help="摘录起始行，包含")],
    end_line: Annotated[int, typer.Option(help="摘录结束行，不包含")],
    fund: Annotated[list[str] | None, typer.Option(help="人工核对的基金代码，可重复")] = None,
    published_at: Annotated[str | None, typer.Option(help="已确认带时区的发布时间")] = None,
    source_kind: Annotated[str, typer.Option(help="材料类型")] = "web",
    body_text_offset: Annotated[
        list[int] | None, typer.Option("--body-text-offset", help="已审阅栏目引用的原串偏移")
    ] = None,
):
    """输出证据草稿和摘录审计；登记仍由 evidence 入口完成。"""
    from .web_capture import prepare_web_evidence_draft

    output(
        prepare_web_evidence_draft(
            read_json(path),
            ledger(ctx),
            search_run_id,
            source_index=source_index,
            start_line=start_line,
            end_line=end_line,
            related_funds=fund or [],
            published_at=published_at,
            source_kind=source_kind,
            body_text_citation_offsets=body_text_offset,
        )
    )


@app.command("audit-evidence-sources")
@friendly_errors
def audit_evidence_sources_command(
    ctx: typer.Context,
    evidence_id: Annotated[
        list[str] | None, typer.Option("--evidence-id", help="显式证据ID；可重复")
    ] = None,
):
    """审计页面表示声明与来源返回是否一致，不写账本或访问网页。"""
    from .evidence_source_audit import audit_evidence_sources

    store = ledger(ctx)
    evidence = store.records("evidence")
    if evidence_id is not None:
        if len(evidence_id) != len(set(evidence_id)):
            raise ValueError("证据ID不能重复")
        selected = set(evidence_id)
        if selected - {row["evidence_id"] for row in evidence}:
            raise ValueError("证据ID不存在")
        evidence = [row for row in evidence if row["evidence_id"] in selected]
    output({"results": audit_evidence_sources(evidence, store.records("search_runs"))})


@app.command("fetch-events")
@friendly_errors
def fetch_events(
    fund_code: Annotated[str, typer.Option(help="六位基金代码；只获取事件页")],
    destination: Annotated[Path, typer.Option(help="来源快照目录，必须尚不存在")],
):
    """保存一次事件页请求及清单；失败留存已取得字节并返回非零，不读取净值接口。"""
    from .market import fetch_event_page

    if destination.exists():
        raise ValueError("事件来源目录已存在，不能覆盖旧快照")
    payload, manifest = fetch_event_page(fund_code)
    destination.mkdir(parents=True, exist_ok=False)
    name = (
        f"{fund_code}.html"
        if manifest["status"] == "downloaded_unparsed"
        else f"{fund_code}.partial"
    )
    (destination / name).write_bytes(payload)
    source = {
        "historical_publication_times_verified": False,
        "records": [{**manifest, "path": name}],
    }
    (destination / "source-manifest.json").write_text(
        json.dumps(source, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    output({"directory": str(destination), **source})
    if manifest["status"] != "downloaded_unparsed":
        raise typer.Exit(1)


def read_event_sources(directories, start_date, end_date, *, window_basis="event_date"):
    """读取显式快照目录，复用同一解析器并保留清单哈希，不下载或写文件。"""
    from .nav_audit import parse_event_page

    sources, source_manifests = [], []
    for directory in directories:
        manifest_bytes = (directory / "source-manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        records = manifest.get("records") if isinstance(manifest, dict) else None
        if not isinstance(records, list) or not records:
            raise ValueError("事件来源清单必须包含非空 records")
        for entry in records:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise ValueError("事件来源记录缺少相对文件路径")
            relative = Path(entry["path"])
            source_path = (directory / relative).resolve()
            if relative.is_absolute() or not source_path.is_relative_to(directory.resolve()):
                raise ValueError("事件来源路径必须位于其快照目录内")
            sources.append(
                parse_event_page(
                    source_path.read_bytes(),
                    fund_code=entry.get("fund_code"),
                    source_manifest=entry,
                    start_date=start_date,
                    end_date=end_date,
                    window_basis=window_basis,
                )
            )
        source_manifests.append(
            {"directory": str(directory), "sha256": sha256(manifest_bytes).hexdigest()}
        )
    return sources, source_manifests


@app.command("inspect-event-lifecycles")
@friendly_errors
def inspect_event_lifecycles(
    event_directory: Annotated[
        list[Path], typer.Option(help="含 source-manifest.json 的已有快照目录，可重复提供")
    ],
    start_date: Annotated[str, typer.Option(help="查询起始日期 YYYY-MM-DD")],
    end_date: Annotated[str, typer.Option(help="查询末尾日期 YYYY-MM-DD")],
):
    """发现与窗口重叠的分红生命周期及拆分；不联网、不读取净值、不登记或结算。"""
    sources, manifests = read_event_sources(
        event_directory, start_date, end_date, window_basis="lifecycle_overlap"
    )
    output({"sources": sources, "input_manifests": manifests, "automatic_settlement": False})


@app.command("audit-nav")
@friendly_errors
def audit_nav(
    nav: Path,
    event_directory: Annotated[
        list[Path], typer.Option(help="含 source-manifest.json 的事件来源目录，可重复提供")
    ],
    start_date: Annotated[str, typer.Option(help="审计起始日期 YYYY-MM-DD")],
    end_date: Annotated[str, typer.Option(help="审计末尾日期 YYYY-MM-DD")],
    destination: Annotated[Path, typer.Option(help="审计输出目录，必须尚不存在")],
):
    """只审计本地净值和事件来源，不复权、填补日期、删除案例或重新训练。"""
    from .nav_audit import audit_nav_events

    if destination.exists():
        raise ValueError("净值审计目录已存在，不能覆盖旧结果")
    start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    if end < start:
        raise ValueError("审计末尾日期不能早于起始日期")
    nav_bytes = nav.read_bytes()
    history = pd.read_csv(BytesIO(nav_bytes), dtype={"fund_code": str})
    from .experiment import _date_column

    if "nav_date" not in history:
        raise ValueError("净值输入缺少 nav_date")
    history["nav_date"] = _date_column(history["nav_date"], "nav_date")
    selected = history.loc[
        history["nav_date"].between(pd.Timestamp(start), pd.Timestamp(end))
    ].copy()
    sources, source_manifests = read_event_sources(event_directory, start_date, end_date)
    report = audit_nav_events(selected, sources)
    report["input"] = {
        "nav_sha256": sha256(nav_bytes).hexdigest(),
        "source_rows": len(history),
        "selected_rows": len(selected),
        "start_date": start_date,
        "end_date": end_date,
        "event_source_manifests": source_manifests,
    }
    destination.mkdir(parents=True, exist_ok=False)
    for name, value in (("events.json", sources), ("audit.json", report)):
        (destination / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    output({"export_directory": str(destination), "report": report})


@app.command("audit-gdelt")
@friendly_errors
def audit_gdelt(
    archive: Path,
    destination: Annotated[Path, typer.Option(help="审计输出目录，必须尚不存在")],
):
    """仅检查本地 GKG ZIP；有坏行时仍导出诊断并以非零退出，不下载或训练。"""
    from .gdelt import GKG_COLUMNS, audit_gkg_archive

    if destination.exists():
        raise ValueError("审计输出目录已存在，不能覆盖旧结果")
    result = audit_gkg_archive(archive)
    destination.mkdir(parents=True, exist_ok=False)
    files = {
        "valid-records.csv": pd.DataFrame(result["rows"], columns=GKG_COLUMNS).to_csv(index=False),
        "rejects.json": json.dumps(
            result["reject_errors"], ensure_ascii=False, indent=2, allow_nan=False
        ),
        "scans.json": json.dumps(
            result["reject_scans"], ensure_ascii=False, indent=2, allow_nan=False
        ),
    }
    payloads = {name: content.encode("utf-8") for name, content in files.items()}
    for name, payload in payloads.items():
        (destination / name).write_bytes(payload)
    manifest = {
        **result["manifest"],
        "exports_sha256": {name: sha256(payload).hexdigest() for name, payload in payloads.items()},
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    output({"manifest": manifest, "export_directory": str(destination)})
    if manifest["status"] != "passed":
        raise typer.Exit(1)


@app.command()
@friendly_errors
def annotate(ctx: typer.Context, path: Path):
    """保存 Codex 对已登记证据的标注，不调用额外模型。"""
    request = AnnotationInput.model_validate(read_json(path))
    output(ledger(ctx).add_annotation(request).model_dump(mode="json"))


def _archive_history(nav: Path, start_date: str, end_date: str):
    """读取同一批净值字节并裁剪研究区间；档案适配器继续验证基金日期键。"""
    start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    if end < start:
        raise ValueError("研究末尾日期不能早于起始日期")
    nav_bytes = nav.read_bytes()
    history = pd.read_csv(BytesIO(nav_bytes), dtype={"fund_code": str})
    if not {"fund_code", "nav_date", "unit_nav"}.issubset(history):
        raise ValueError("行情缺少 fund_code/nav_date/unit_nav")
    dates = pd.to_datetime(history["nav_date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any():
        raise ValueError("行情净值日期不能缺失")
    selected = history.loc[(dates.dt.date >= start) & (dates.dt.date <= end)].copy()
    keys = selected[["fund_code", "nav_date"]].rename(columns={"nav_date": "base_nav_date"})
    return (
        selected,
        keys,
        {
            "nav_source_sha256": sha256(nav_bytes).hexdigest(),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        },
    )


def _export_archive(destination: Path, selected: pd.DataFrame, result: dict, research_input: dict):
    """导出当前准备结果及哈希；消费端沿用 experiment 的同字节检查，不覆盖旧目录。"""
    check_temporal_integrity(result["provenance"], location="archive_provenance")
    files = {
        "nav.csv": selected.to_csv(index=False).encode("utf-8"),
        "features.csv": result["features"].to_csv(index=False).encode("utf-8"),
    }
    provenance = result["provenance"]
    provenance["manifest"]["research_input"] = {
        **research_input,
        "exports_sha256": {name: sha256(payload).hexdigest() for name, payload in files.items()},
    }
    provenance_bytes = json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False).encode(
        "utf-8"
    )
    destination.mkdir(parents=True, exist_ok=False)
    for name, payload in files.items():
        (destination / name).write_bytes(payload)
    (destination / "provenance.json").write_bytes(provenance_bytes)
    output(
        {
            "export_directory": str(destination),
            "feature_rows": len(result["features"]),
            "provenance": provenance,
        }
    )


@app.command("prepare-epu")
@friendly_errors
def prepare_epu(
    source: Path,
    nav: Path,
    source_manifest: Annotated[
        Path, typer.Option(help="下载来源清单，含真实 retrieved_at 和 SHA256")
    ],
    start_date: Annotated[str, typer.Option(help="研究起始净值日期 YYYY-MM-DD")],
    end_date: Annotated[str, typer.Option(help="研究末尾净值日期 YYYY-MM-DD")],
    destination: Annotated[Path, typer.Option(help="导出目录，必须尚不存在")],
):
    """将本地 EPU 历史序列按固定一日滞后对齐；只准备材料，不训练或登记预测。"""
    from .epu import prepare_epu_features

    if destination.exists():
        raise ValueError("研究输出目录已存在，不能覆盖旧输入")
    selected, keys, research_input = _archive_history(nav, start_date, end_date)
    result = prepare_epu_features(source, read_json(source_manifest), keys)
    _export_archive(destination, selected, result, research_input)


@app.command("prepare-titles")
@friendly_errors
def prepare_titles(
    source_manifest: Path,
    nav: Path,
    start_date: Annotated[str, typer.Option(help="研究起始净值日期 YYYY-MM-DD")],
    end_date: Annotated[str, typer.Option(help="研究末尾净值日期 YYYY-MM-DD")],
    destination: Annotated[Path, typer.Option(help="导出目录，必须尚不存在")],
):
    """按固定一日滞后汇总本地 CMIN 标题的字面词频，不生成语义情绪标签。"""
    from .titles import prepare_title_features, read_cmin_titles

    if destination.exists():
        raise ValueError("研究输出目录已存在，不能覆盖旧输入")
    manifest_bytes = source_manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "fund-research-cmin-source-manifest"
        or manifest.get("status") != "completed"
        or not isinstance(manifest.get("sources"), list)
        or not manifest["sources"]
    ):
        raise ValueError("标题来源清单须声明正确 format、completed 状态及非空 sources")
    check_temporal_integrity(manifest, location="collection_manifest")
    sources = []
    for source in manifest["sources"]:
        if (
            not isinstance(source, dict)
            or not isinstance(source.get("xlsx_path"), str)
            or not source["xlsx_path"].strip()
        ):
            raise ValueError("每个标题来源必须包含非空 xlsx_path")
        sources.append(
            {
                **source,
                "xlsx_path": str((source_manifest.parent / source["xlsx_path"]).resolve()),
            }
        )
    archive = read_cmin_titles(sources)
    selected, keys, research_input = _archive_history(nav, start_date, end_date)
    result = prepare_title_features(archive, keys)
    result["provenance"]["manifest"]["collection_manifest"] = manifest
    research_input["collection_manifest_sha256"] = sha256(manifest_bytes).hexdigest()
    _export_archive(destination, selected, result, research_input)


@app.command("build-sentiment")
@friendly_errors
def build_sentiment(
    ctx: typer.Context,
    path: Path,
    destination: Annotated[Path | None, typer.Option(help="可选导出目录，必须尚不存在")] = None,
):
    """按显式标注 ID 固化特征 CSV/清单；截止后形成的判断不能回填。"""
    if destination is not None and destination.exists():
        raise ValueError("导出目录已存在，不能覆盖旧快照")
    record = ledger(ctx).build_sentiment(SnapshotInput.model_validate(read_json(path)))
    if destination is not None:
        try:
            destination.mkdir(parents=True, exist_ok=False)
            (destination / "features.csv").write_text(record["result"]["csv"], encoding="utf-8")
            (destination / "manifest.json").write_text(
                json.dumps(record["result"]["manifest"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            output(
                {
                    **record,
                    "export_status": "failed",
                    "export_error": str(exc),
                    "recovery": "快照已存入 sentiment_snapshots，可按 snapshot_id 从账本使用",
                }
            )
            raise typer.Exit(1) from exc
        record = {**record, "export_status": "written", "export_directory": str(destination)}
    output(record)


@app.command()
@friendly_errors
def method(
    ctx: typer.Context,
    name: str,
    file: Annotated[list[Path], typer.Option(help="方法/提示词源文件，可重复")],
    hypothesis: Annotated[str, typer.Option(help="该候选检验的假设")],
    parent: Annotated[str | None, typer.Option(help="父方法 ID")] = None,
):
    """保存方法完整文本，修改后产生新方法标识。"""
    root = ctx.obj["root"]
    files = {}
    for path in file:
        resolved = path.resolve()
        label = str(resolved.relative_to(root)) if resolved.is_relative_to(root) else path.name
        if label in files:
            raise ValueError("方法文件名称冲突")
        files[label] = path.read_text(encoding="utf-8")
    output(
        ledger(ctx)
        .add_method(name=name, hypothesis=hypothesis, files=files, parent_method_id=parent)
        .model_dump(mode="json")
    )


@app.command()
@friendly_errors
def forecast(
    ctx: typer.Context,
    path: Path,
    snapshot: Annotated[Path, typer.Option(help="与声明哈希一致的行情 CSV")],
):
    """保存 Codex 或小模型生成的预测；不会自动替用户决定目标日期。"""
    request = ForecastInput.model_validate(read_json(path))
    output(ledger(ctx).add_forecast(request, snapshot=snapshot).model_dump(mode="json"))


@app.command()
@friendly_errors
def settle(
    ctx: typer.Context,
    prediction_id: str,
    nav: Annotated[Path, typer.Option(help="后续取得的规范净值 CSV")],
    event: Annotated[list[str] | None, typer.Option(help="已确认分红/拆分等事件，可重复")] = None,
    events_checked: bool = False,
):
    """依据后续单位净值结算；缺失时待结算，更正结果追加写入。"""
    output(
        ledger(ctx)
        .settle(prediction_id, read_history(nav), event_flags=event, events_checked=events_checked)
        .model_dump(mode="json")
    )


@app.command()
@friendly_errors
def score(ctx: typer.Context, expected_count: int | None = None):
    """按方法报告评分；expected-count 是每个方法计划预测的基金/日期数量。"""
    output(ledger(ctx).score(expected_count=expected_count))


@app.command("forecast-report")
@friendly_errors
def forecast_report(ctx: typer.Context, expected_count: int | None = None):
    """复盘登记预测的成功、失败与待结算案例，保留原始依据和方法／证据引用。"""
    output(ledger(ctx).forecast_report(expected_count=expected_count))


@app.command("forecast-research-feedback")
@friendly_errors
def forecast_research_feedback(ctx: typer.Context, as_of: str):
    """按带时区的 as-of 时间只读生成预测研究案例。"""
    from datetime import datetime

    output(ledger(ctx).forecast_research_feedback(datetime.fromisoformat(as_of)))


@app.command()
@friendly_errors
def records(ctx: typer.Context, kind: str):
    """读取 search_runs、证据、方法、预测、结果、实验、annotations 或 sentiment_snapshots。"""
    output(ledger(ctx).records(kind))


@app.command("experiment-report")
@friendly_errors
def experiment_report(
    ctx: typer.Context,
    experiment_id: Annotated[list[str] | None, typer.Option(help="可重复指定实验ID")] = None,
):
    """只读查看已有实验的范围、分数、假设和决定。"""
    output(ledger(ctx).experiment_report(experiment_ids=experiment_id))


@app.command("search-coverage")
@friendly_errors
def search_coverage(
    ctx: typer.Context,
    as_of: Annotated[str | None, typer.Option(help="带时区的可用截止，默认当前UTC")] = None,
    completed_since: Annotated[
        str | None, typer.Option(help="带时区的调用完成起点；不是来源发布时间")
    ] = None,
    search_run_id: Annotated[
        list[str] | None, typer.Option(help="显式选取检索调用ID，可重复传入；仍应用时间筛选")
    ] = None,
):
    """只读检索返回范围；URL结果数不代表可读正文或独立人群。"""
    from .coverage import summarize_search_coverage

    output(
        summarize_search_coverage(
            ledger(ctx).records("search_runs"),
            as_of=as_of if as_of is not None else datetime.now(timezone.utc),
            completed_since=completed_since,
            search_run_ids=search_run_id,
        )
    )


@app.command("evidence-coverage")
@friendly_errors
def evidence_coverage(
    ctx: typer.Context,
    as_of: Annotated[str | None, typer.Option(help="带时区的可用截止，默认当前UTC")] = None,
    observed_since: Annotated[
        str | None, typer.Option(help="带时区的采集起点；不是原帖发布时间")
    ] = None,
    fund: Annotated[str | None, typer.Option(help="仅筛选 related_funds 中的六位基金代码")] = None,
    evidence_id: Annotated[
        list[str] | None, typer.Option(help="显式选取证据ID，可重复传入；仍应用时间和基金筛选")
    ] = None,
):
    """只读材料概览；账号数不等于独立投资者人数，重复证据保留。"""
    from .coverage import summarize_evidence_coverage

    output(
        summarize_evidence_coverage(
            ledger(ctx).records("evidence"),
            as_of=as_of if as_of is not None else datetime.now(timezone.utc),
            observed_since=observed_since,
            fund_code=fund,
            evidence_ids=evidence_id,
        )
    )


@app.command("sentiment-report")
@friendly_errors
def sentiment_report(ctx: typer.Context, snapshot_id: str):
    """只读展开指定舆情快照的标注理由、原文及来源覆盖。"""
    output(ledger(ctx).sentiment_report(snapshot_id))


@app.command("frequency-predict")
@friendly_errors
def frequency_predict(
    nav: Path,
    lookback_dates: Annotated[int, typer.Option(min=1, help="最近已结束目标日期数")] = 252,
    information_cutoff: Annotated[
        str | None, typer.Option(help="带时区的信息截止，默认现在")
    ] = None,
):
    """从显式净值表计算近期合并频率，不训练模型或登记正式预测。"""
    from .frequency import predict_frequency

    payload = nav.read_bytes()
    result = predict_frequency(
        pd.read_csv(BytesIO(payload), dtype={"fund_code": str}),
        lookback_dates=lookback_dates,
        information_cutoff=datetime.fromisoformat(information_cutoff)
        if information_cutoff
        else None,
    )
    result["data_snapshot_sha256"] = sha256(payload).hexdigest()
    output(result)


@app.command("model-predict")
@friendly_errors
def model_predict(
    ctx: typer.Context,
    model: Path,
    nav: Path,
    sentiment: Annotated[Path | None, typer.Option(help="最新日期的舆情特征 CSV")] = None,
    sentiment_snapshot: Annotated[
        list[str] | None, typer.Option(help="已保存舆情快照 ID，可重复传入")
    ] = None,
    information_cutoff: Annotated[
        str | None, typer.Option(help="带时区的推理截止时间，默认现在")
    ] = None,
):
    """使用本项目训练并保存的可信模型计算概率，不登记正式预测。"""
    from .experiment import predict_model

    features, provenance = resolve_sentiment(ctx, sentiment, sentiment_snapshot)
    nav_bytes = nav.read_bytes()
    result = predict_model(
        model,
        pd.read_csv(BytesIO(nav_bytes), dtype={"fund_code": str}),
        sentiment=features,
        sentiment_provenance=provenance,
        information_cutoff=datetime.fromisoformat(information_cutoff)
        if information_cutoff
        else None,
    )
    result["data_snapshot_sha256"] = sha256(nav_bytes).hexdigest()
    # 正式登记仍由 forecast 完成；这里只交接实际使用的各基金来源，避免混入其他基金。
    for prediction in result["predictions"]:
        references = [
            item
            for item in (provenance or {}).get("snapshots", [])
            if result["sentiment_status"] == "used"
            and item["manifest"]["fund_code"] == prediction["fund_code"]
            and item["manifest"]["base_nav_date"] == prediction["base_nav_date"]
        ]
        prediction["sentiment_snapshot_ids"] = [item["snapshot_id"] for item in references]
        prediction["evidence_ids"] = list(
            dict.fromkeys(key for item in references for key in item["manifest"]["evidence_ids"])
        )
    output(result)


@app.command()
@friendly_errors
def experiment(
    ctx: typer.Context,
    nav: Path,
    hypothesis: Annotated[str, typer.Option(help="本次检验的研究假设")],
    sentiment: Annotated[
        Path | None, typer.Option(help="带获取/截止时间的数值舆情特征 CSV")
    ] = None,
    sentiment_snapshot: Annotated[
        list[str] | None, typer.Option(help="已保存舆情快照 ID，可重复传入")
    ] = None,
    model_output: Annotated[
        Path | None, typer.Option(help="保存开发集拟合模型的 joblib 路径")
    ] = None,
    min_train_dates: Annotated[int, typer.Option(min=2)] = 20,
    n_splits: Annotated[int, typer.Option(min=2)] = 3,
    test_fraction: Annotated[float, typer.Option(min=0.01, max=0.49)] = 0.2,
    candidate_set: Annotated[str, typer.Option(help="default、extended 或 event_mask")] = "default",
    evaluation_mode: Annotated[str, typer.Option(help="full 或 development_only")] = "full",
    sentiment_time_mode: Annotated[
        str, typer.Option(help="observed 或显式历史假设 archive_assumption")
    ] = "observed",
    archive_provenance: Annotated[
        Path | None, typer.Option(help="历史档案来源及可用时间假设 JSON，不能用于正式推理")
    ] = None,
    event_archive: Annotated[
        Path | None, typer.Option(help="event_mask 的业务公告来源及历史可用时间假设 JSON")
    ] = None,
    include_oof_features: Annotated[
        bool, typer.Option(help="在开发折逐例反馈中保存预测前的原始数值特征，缺值为 null")
    ] = False,
):
    """运行 sklearn 时间顺序研究；所有结果保留为候选，不自动晋升。"""
    from .experiment import ExperimentError, run_experiment

    settings = ctx.obj["settings"]
    if not settings.runtime.local_non_llm_training:
        raise ValueError("配置关闭了本地非 LLM 训练")
    if model_output and model_output.exists():
        raise ValueError("模型文件已存在；请使用新实验路径")
    store = ledger(ctx)
    store.prepare_experiments()
    nav_bytes = nav.read_bytes()
    history = pd.read_csv(BytesIO(nav_bytes), dtype={"fund_code": str})
    if archive_provenance:
        if sentiment_time_mode != "archive_assumption" or sentiment is None or sentiment_snapshot:
            raise ValueError(
                "档案来源仅能与 --sentiment CSV 和 --sentiment-time-mode archive_assumption 一起使用"
            )
        provenance = read_json(archive_provenance)
        declared = provenance
        for key in ("manifest", "research_input", "exports_sha256"):
            declared = declared.get(key) if isinstance(declared, dict) else None
        if not isinstance(declared, dict) or not {"nav.csv", "features.csv"}.issubset(declared):
            raise ValueError("档案来源缺少 research_input.exports_sha256 中的 nav.csv/features.csv")
        feature_bytes = sentiment.read_bytes()
        for name, payload in (("nav.csv", nav_bytes), ("features.csv", feature_bytes)):
            if declared[name] != sha256(payload).hexdigest():
                raise ValueError(f"档案输入 {name} 的 SHA256 与准备清单不一致")
        features = pd.read_csv(BytesIO(feature_bytes), dtype={"fund_code": str})
    elif sentiment_time_mode == "archive_assumption":
        raise ValueError("档案假设模式须显式提供 --archive-provenance JSON")
    else:
        features, provenance = resolve_sentiment(ctx, sentiment, sentiment_snapshot)
    try:
        result = run_experiment(
            history,
            sentiment=features,
            sentiment_provenance=provenance,
            hypothesis=hypothesis,
            model_output=model_output,
            max_seconds=settings.research.max_local_experiment_seconds,
            max_candidates=settings.research.max_candidates_per_run,
            min_train_dates=min_train_dates,
            n_splits=n_splits,
            test_fraction=test_fraction,
            candidate_set=candidate_set,
            evaluation_mode=evaluation_mode,
            sentiment_time_mode=sentiment_time_mode,
            include_oof_features=include_oof_features,
            event_archive=read_json(event_archive) if event_archive else None,
        )
    except ExperimentError as exc:
        save_experiment_result(store, exc.record)
        raise typer.Exit(1) from exc
    save_experiment_result(store, result)


@app.command("evaluate-versioned-sentiment")
@friendly_errors
def evaluate_versioned_sentiment_cli(
    ledger_dir: Path,
    versions: Path,
    predictions: Path,
    snapshot_mapping: Path,
    selection_cutoff: str,
    evaluation_as_of: str,
    delta: Annotated[float, typer.Option(min=0.000001, max=1.0)],
    n_splits: Annotated[int, typer.Option(min=2)] = 3,
    test_fraction: Annotated[float, typer.Option(min=0.01, max=0.49)] = 0.2,
    min_train_dates: Annotated[int, typer.Option(min=2)] = 2,
):
    """只读已有账本，离线比较固定舆情修正，不保存模型。"""
    import os

    from filelock import FileLock

    from . import paired_portfolio_protocol
    from .versioned_sentiment_evaluation import evaluate_sentiment_contrasts

    class ExistingReadOnlyLedger(Ledger):
        def __init__(self, root):
            self.root = root
            self.clock = lambda: datetime.now(timezone.utc)
            self.lock = FileLock(str(root / ".ledger.lock"), timeout=10)

        def _append(self, name, item):
            raise ValueError("read-only ledger")

    if not hasattr(os, "O_DIRECTORY"):
        raise ValueError("directory identity handle unavailable")
    try:
        directory_fd = os.open(ledger_dir, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as exc:
        raise ValueError("existing ledger directory required") from exc
    expected = os.fstat(directory_fd)

    def check_original():
        current = os.stat(ledger_dir)
        if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError("ledger directory identity changed")

    try:
        payloads = [p.read_bytes() for p in (versions, predictions, snapshot_mapping)]
        version_rows = pd.read_csv(
            BytesIO(payloads[0]),
            dtype={
                "fund_code": str,
                "version_id": str,
                "previous_version_id": str,
                "unit_nav": str,
            },
        )
        prediction_rows = pd.read_csv(
            BytesIO(payloads[1]), dtype={"fund_code": str, "sample_id": str}
        )

        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON object key: " + key)
                result[key] = value
            return result

        mapping = json.loads(payloads[2], object_pairs_hook=unique_object)
        store = ExistingReadOnlyLedger(ledger_dir)
        with store.lock:
            check_original()
            with paired_portfolio_protocol._pinned_root(store) as check:
                result = evaluate_sentiment_contrasts(
                    store,
                    version_rows,
                    prediction_rows,
                    mapping,
                    delta=delta,
                    selection_cutoff=selection_cutoff,
                    evaluation_as_of=evaluation_as_of,
                    n_splits=n_splits,
                    test_fraction=test_fraction,
                    min_train_dates=min_train_dates,
                )
                check()
                check_original()
        result["input_file_sha256"] = {
            name: sha256(data).hexdigest()
            for name, data in zip(
                ("versions", "predictions", "snapshot_mapping"), payloads, strict=True
            )
        }
        output(result)
        if result["status"] != "completed":
            raise typer.Exit(1)
    finally:
        os.close(directory_fd)


@app.command("evaluate-versioned-nav")
@friendly_errors
def evaluate_versioned_nav_cli(
    versions: Path,
    predictions: Path,
    selection_cutoff: str,
    evaluation_as_of: str,
    n_splits: Annotated[int, typer.Option(min=2)] = 3,
    test_fraction: Annotated[float, typer.Option(min=0.01, max=0.49)] = 0.2,
    min_train_dates: Annotated[int, typer.Option(min=2)] = 2,
):
    """离线评价版本化净值样本；不保存模型。"""
    from .versioned_nav_evaluation import evaluate_versioned_folds

    version_bytes, prediction_bytes = versions.read_bytes(), predictions.read_bytes()
    version_rows = pd.read_csv(
        BytesIO(version_bytes),
        dtype={"fund_code": str, "version_id": str, "previous_version_id": str, "unit_nav": str},
    )
    prediction_rows = pd.read_csv(
        BytesIO(prediction_bytes), dtype={"fund_code": str, "sample_id": str}
    )
    result = evaluate_versioned_folds(
        version_rows,
        prediction_rows,
        selection_cutoff=selection_cutoff,
        evaluation_as_of=evaluation_as_of,
        n_splits=n_splits,
        test_fraction=test_fraction,
        min_train_dates=min_train_dates,
    )
    result["input_file_sha256"] = dict(
        versions=sha256(version_bytes).hexdigest(), predictions=sha256(prediction_bytes).hexdigest()
    )
    output(result)
    if result["status"] != "completed":
        raise typer.Exit(1)


@app.command("audit-label-times")
@friendly_errors
def audit_label_times_cli(
    samples: Path,
    selection_cutoff: str,
    as_of: str,
    n_splits: Annotated[int, typer.Option(min=2)] = 3,
    test_fraction: Annotated[float, typer.Option(min=0.01, max=0.49)] = 0.2,
):
    """只读审计各开发折训练标签的声明可用时间。"""
    from .label_time_audit import audit_label_times

    payload = samples.read_bytes()
    frame = pd.read_csv(BytesIO(payload), dtype={"sample_id": str, "fund_code": str})
    result = audit_label_times(
        frame,
        selection_cutoff=selection_cutoff,
        as_of=as_of,
        n_splits=n_splits,
        test_fraction=test_fraction,
    )
    result["input_sha256"] = sha256(payload).hexdigest()
    output(result)


@app.command()
@friendly_errors
def compare(
    result_file: Path,
    block_size: Annotated[int, typer.Option(min=1)] = 20,
    reps: Annotated[int, typer.Option(min=100)] = 2000,
    seed: int = 0,
):
    """对既有测试结果做日期块配对区间估计；不训练或选择模型。"""
    from .comparison import compare_result

    record = read_json(result_file)
    if not isinstance(record, dict):
        raise ValueError("实验结果文件必须是 JSON 对象")
    result = record.get("result", record)
    output(compare_result(result, block_size=block_size, reps=reps, seed=seed))


@app.command("compare-forecasts")
@friendly_errors
def compare_forecasts(
    report_file: Path,
    candidate_method: Annotated[str, typer.Option(help="候选方法 ID")],
    reference_method: Annotated[str, typer.Option(help="参照方法 ID")],
    group: Annotated[
        str, typer.Option(help="forward_on_time、forward_late 或 replay")
    ] = "forward_on_time",
    alignment: Annotated[str, typer.Option(help="strict 或 same_deadline")] = "strict",
    expected_panel: Annotated[
        Path | None, typer.Option(help="声明基金、基准日、目标日及截止时间的JSON案例列表")
    ] = None,
):
    """在已保存 forecast-report 的共同可比案例上比较方法，不训练或晋升。"""
    from .forecast_comparison import compare_forecast_cases

    payload = report_file.read_bytes()
    panel_bytes = expected_panel.read_bytes() if expected_panel is not None else None
    panel = json.loads(panel_bytes) if panel_bytes is not None else None
    if panel_bytes is not None and panel is None:
        raise ValueError("面板文件须为非空案例列表，不能为null")
    report = compare_forecast_cases(
        json.loads(payload),
        candidate_method_id=candidate_method,
        reference_method_id=reference_method,
        group=group,
        alignment=alignment,
        expected_panel=panel,
    )
    report["source_sha256"] = sha256(payload).hexdigest()
    if panel_bytes is not None:
        report["expected_panel_source_sha256"] = sha256(panel_bytes).hexdigest()
    output(report)


@app.command("evaluation-plan")
@friendly_errors
def evaluation_plan(ctx: typer.Context, plan_file: Path):
    """在评估开始前固定方法、基金日期面板和Brier改善门槛。"""
    request = EvaluationPlanInput.model_validate(read_json(plan_file))
    output(ledger(ctx).add_evaluation_plan(request).model_dump(mode="json"))


@app.command("evaluation-review")
@friendly_errors
def evaluation_review(ctx: typer.Context, plan_id: str):
    """核对已登记计划及本地来源，按当前最新结算评审声明条件。"""
    output(ledger(ctx).evaluation_review(plan_id))


@app.command("collection-plan")
@friendly_errors
def collection_plan(ctx: typer.Context, plan_file: Path):
    """按已登记的评价计划固定采集范围。"""
    from .collection_review import CollectionPlanInput

    request = CollectionPlanInput.model_validate(read_json(plan_file))
    output(ledger(ctx).add_collection_plan(request).model_dump(mode="json"))


@app.command("collection-review")
@friendly_errors
def collection_review(ctx: typer.Context, review_file: Path):
    """登记指定范围的审阅与逐基金观点。"""
    from .collection_review import CollectionReviewInput

    request = CollectionReviewInput.model_validate(read_json(review_file))
    output(ledger(ctx).add_collection_review(request).model_dump(mode="json"))


@app.command("collection-compare")
@friendly_errors
def collection_compare(ctx: typer.Context, review_id: UUID, prediction_id: str):
    """检查已登记预测与审阅计划的对齐情况。"""
    output(ledger(ctx).compare_collection_forecast(review_id, prediction_id))


@app.command("case-report")
@friendly_errors
def case_report(
    result_file: Path,
    summary_only: Annotated[bool, typer.Option(help="仅输出分组汇总，省略逐例明细")] = False,
):
    """复盘已保存的开发验证预测；支持成功与部分失败实验，不生成新预测。"""
    from .feedback import summarize_development_cases

    payload = result_file.read_bytes()
    record = json.loads(payload)
    if not isinstance(record, dict):
        raise ValueError("实验结果文件必须是 JSON 对象")
    report = summarize_development_cases(record.get("result", record))
    report["source_sha256"] = sha256(payload).hexdigest()
    report["source_ledger_record_id"] = record.get("experiment_id") if "result" in record else None
    report["cases_included"] = not summary_only
    if summary_only:
        for candidate in report["candidates"]:
            candidate.pop("cases", None)
    output(report)


@app.command("action-case-review")
@friendly_errors
def action_case_review(request_file: Path):
    """汇总已保存动作与观点案例，输出分组及整体开发回顾。"""
    from .action_review import review_action_files

    output(review_action_files(request_file))


@app.command("probability-report")
@friendly_errors
def probability_report(
    result_file: Path,
    compare_column: Annotated[
        list[str] | None,
        typer.Option("--compare-column", help="重复指定至少两列，比较已保存开发概率；不重新评分"),
    ] = None,
):
    """检查已有开发预测的概率分布及参照评分，不训练、重新校准或选择模型。"""
    from .probability import summarize_probability_diagnostics

    payload = result_file.read_bytes()
    record = json.loads(payload)
    if not isinstance(record, dict):
        raise ValueError("实验结果文件必须是 JSON 对象")
    if compare_column:
        from .probability_contrast import summarize_probability_contrasts

        report = summarize_probability_contrasts(record.get("result", record), compare_column)
    else:
        report = summarize_probability_diagnostics(record.get("result", record))
    report["source_sha256"] = sha256(payload).hexdigest()
    report["source_ledger_record_id"] = record.get("experiment_id") if "result" in record else None
    output(report)


@app.command("fund-risk-coverage")
@friendly_errors
def fund_risk_coverage(request_file: Path):
    """检查已审阅消息的逐基金关联与风险覆盖，不取数、评分或生成预测特征。"""
    from .fund_risk import summarize_fund_risk

    payload = request_file.read_bytes()
    report = summarize_fund_risk(json.loads(payload))
    report["source_sha256"] = sha256(payload).hexdigest()
    output(report)


def save_experiment_result(store: Ledger, result: dict) -> None:
    """保存失败仍返回完整实验结果，便于恢复；不能把失败写入称为已留档。"""
    try:
        record = store.add_experiment(result)
    except (ValueError, OSError) as exc:
        output({"persistence_status": "failed", "error": str(exc), "result": result})
        raise typer.Exit(1) from exc
    output(record)


if __name__ == "__main__":
    app()
