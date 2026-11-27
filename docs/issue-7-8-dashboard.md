# Issue #7、#8：仪表盘数据契约与验证

## 生产报告接线契约（供主会话集成）

保留现有字段，在 `LiveSession.write_report` 增加以下两个顶层字段：

- `market_history`：`fund_research.dashboard_history.build_market_history(snapshots, now=...)` 的返回值。`snapshots` 是 `(bytes, source_path)` 二元组的可迭代对象；bytes 来自已有净值 CSV 快照的原字节，source_path 是相应归档路径字符串。函数复用 `nav_snapshot_csv.parse_nav_snapshot_csv`，生成逐基金、逐净值日记录、SHA256、解析器身份和来源路径；跨快照按真实 observed_at 选最近版本，同一观察时刻的矛盾数值保留为冲突。调用方在可信锁内确定快照集合。单个快照失败记录到 errors，其余快照继续保留。
- `forecast_cases`：`evaluated['cases']` 的原始列表；`evaluated` 为同一账本锁内已有 `ledger.forecast_report()` 的结果。核验失败时设置 `forecast_cases=[]`，增加 `forecast_cases_status='unknown'`；正常设置 `forecast_cases_status='available'`。页面使用 case 内的 group、forecast、latest_outcome、feedback_status、correct 和 settlement_verification，保留准时／迟到／回放与最新更正链。

页面沿用现有 `advice_view['strategy']` 中的 prediction_id、request_id、account_id、order 和 observations；以预测身份精确连接，经 advice_daily 已核对的 order 提供申请、成交、确认、到账和费用。现有 `accounts` 中的 orders 提供买入批次关联退出订单。

扣费结果增加 `trade_audits`：字典，键为 `frequency`、`sentiment`。`sentiment` 的值来自既有 `workflow_proof_audit.audit_proven_workflow(session, account_id)`，它提供实际冻结链证明；`frequency` 的值来自 `workflow_trade_audit.audit_workflow(session, account_id)`，完成批次的流程身份按该入口的核验状态保留。页面复用 batches、ledger_profit_exact 和 workflow_status；对 completed 且 associated 的批次展示扣费净利，其他状态展示待处理或待核验。调用异常时相应值设为 `{'status': 'unknown', 'error': str(exc), 'batches': []}`。该审计负责在现有锁内读取一致视图，页面只消费已保存 JSON。统计按买入批次关联预测的目标日筛选，按账户与买入 order_id 去重；完整退出并到账的一批计一笔。日期范围来自买入预测目标日，订单成交日及到账日另列。

生产接线由主会话在 `live.py` 实现，历史行情以 `history.to_csv(index=False).encode()` 传入构建器，并传 `fund_codes=tuple(self.funds)`。报告携带 `input_representation='normalized_csv'`；对应哈希标识该规范化字节，原记录的 source 和 observed_at 随行保存。

## 复用选择与固定版本

本次从现有项目实现和 Streamlit 官方文档检索选择。页面沿用 Streamlit 原生控件、表格和 Vega-Lite 绘图，历史 CSV 继续通过项目规范解析器；需要新增的是报告到页面的纯投影和精确身份连接。

| 组件 | 固定版本或来源 | 许可 | 适配范围 |
| --- | --- | --- | --- |
| Streamlit | 本地与 uv.lock 1.66.1 | Apache-2.0 | 页面导航、日期／方法筛选、表格、原生图表、AppTest |
| pandas | 本地与 uv.lock 2.3.3 | BSD-3-Clause | CSV 规范解析与表格数据 |
| Vega-Altair | Streamlit 既有依赖 6.3.0 | BSD-3-Clause | 既有图表运行依赖，页面直接使用 Streamlit 的 Vega-Lite 接口 |
| 项目领域模块 | 起始 main `cf0d70423c94eae2b9d7a7268dda8308e87349da` | 当前仓库授权范围 | `nav_snapshot_csv`、`Ledger.forecast_report`、`advice_daily_view`、`workflow_trade_audit` 和 `workflow_proof_audit` |

官方入口：[日期区间控件](https://docs.streamlit.io/develop/api-reference/widgets/st.date_input)、[数据表](https://docs.streamlit.io/develop/api-reference/data/st.dataframe)、[Streamlit 1.66.1 许可](https://github.com/streamlit/streamlit/blob/1.66.1/LICENSE)。页面和测试使用本地 1.66.1 实际 API 完成核验。

## #7 历史走势验收

- 页面导航增加“历史与逐日检视”，也可通过 `?view=history` 直接进入；003096、022653、023520 可分别选择并保留各自日期区间。
- 单位净值以元／份展示；涨跌采用本条／前一条已保存净值 − 1。区间首日可使用区间之前的已保存基准，比较净值日明确列出。
- 自然日缺口显示“本报告无记录”与“待取得”；折线在空值处断开。开放日身份由数据源确认。
- 来源详情保留 source、observed_at、source_path、SHA256、解析器和 pandas 版本；多个快照的更正版本全部保留。同一观察时刻出现矛盾净值时显示冲突。
- 合成快照覆盖乱序、正负涨跌、缺失、区间基准、跨快照修订、同刻冲突、部分解析失败和配置基金代码。

## #8 逐日预测和模拟结算验收

- 逐条展示目标净值日、方法与策略版本、预测方向、概率、实际涨跌和命中；准时、迟到与回放各组独立呈现。
- 从 prediction_id 连接 advice_daily 已核对的建议、request_id 和订单；详情显示成交净值日、确认日、预计到账日、实际到账记录、费用、到账金额和批次扣费净利。
- 最新结算更正保留 outcome_id 和 previous_outcome_id，预测本身及原始理由保持原记录。
- 方向准确率采用目标日期等权，显示命中／已结算预测、目标日分母、待结算和待核验数。交易盈利比例按已结清且流程身份已核验的买入批次计数，显示盈利／完成分母、持有、待到账、待核验数及买入预测目标日范围。
- 一个预测连接多个建议时，每条建议各占一行；方向统计在展开之前完成。卖出预测可追溯更早买入批次的扣费净利，交易汇总则按所选买入预测日期确定样本。
- 复用真实 Ledger fixture 验证更正和原字节保留，真实 PaperStore 与 audit_workflow fixture 验证已确认、已到账、扣费净利及身份未知后的样本变化。

## 本地离线检查

2026-11-27 执行：

```sh
.venv/bin/ruff check src/fund_research/dashboard.py src/fund_research/dashboard_daily.py src/fund_research/dashboard_history.py src/fund_research/dashboard_inspection.py tests/test_dashboard_daily.py tests/test_dashboard_history.py tests/test_dashboard_inspection.py
.venv/bin/pytest tests/test_dashboard.py tests/test_dashboard_history.py tests/test_dashboard_daily.py tests/test_dashboard_inspection.py -q
.venv/bin/pytest tests/test_live_dashboard_data.py -q
```

结果：Ruff 通过；仪表盘专项 63 passed，11.14 秒；生产报告接线专项 4 passed，4.14 秒。exchange_calendars 发出既有 NumPy timedelta 弃用警告。检查过程比对临时报告、账本和账户字节，读取保持原样。Impeccable 机械检测对两个 UI 文件返回 `[]`。GitHub Actions 按用户最新要求停用，本次结果为本地验证。

## 实际 Streamlit 展示检查

从 `tests/test_dashboard_inspection.demo_report()` 生成 `/tmp/fund-dashboard-inspection/report.json`。该报告使用明确命名的合成基金、合成预测与模拟订单，金额和命中结果用于界面验收。通过真实 Chrome 打开本机 Streamlit 页面，完成桌面与 390×844 CSS 像素窄屏检查；图表在窄屏堆叠，表格提供横向滚动，基金选项换行，详情保留可读布局。AppTest 另外执行基金、日期、方法和更正详情的交互断言。

最终页面确认了日期横轴、23日至26日的缺口、+10%／−5% 涨跌、准时／迟到／回放分组、1／1 合成已结清分母和待成交状态。重启 Streamlit 后复核最终模块，保存以下截图：

- `/tmp/fund-dashboard-inspection/desktop-history.jpg`
- `/tmp/fund-dashboard-inspection/desktop-daily.jpg`
- `/tmp/fund-dashboard-inspection/mobile-history.jpg`
- `/tmp/fund-dashboard-inspection/mobile-daily.jpg`

展示命令（验收时端口 8518）：

```sh
.venv/bin/python -m streamlit run src/fund_research/dashboard.py --server.address 127.0.0.1 --server.port 8518 --server.headless true --browser.gatherUsageStats false -- --report /tmp/fund-dashboard-inspection/report.json
```

实际运行数据由 Dot 按项目流程生成和更新；本地页面验收使用合成报告。源码已稳定，可由主会话执行最终全量本地回归并统一提交。

## 主会话集成验证

2026-11-27 以最终源码运行看板、生产报告、MCP、反馈流程、事前计划及直接依赖共 16 个专项文件，结果为 **261 passed，5 warnings**，耗时 83.17 秒。全仓 Ruff 检查通过，795 个文件格式检查通过。警告来自已有 exchange-calendars／NumPy 时间单位弃用提示。

额外全量回归在 948 项通过后，于既有 `test_fixed_horizon_paired_cases.py::test_real_v2_liquidation_and_terminal[legacy-carrier]` 的影子案例训练核验中中止。诊断栈位于 `shadow_counterfactual_training`、`shadow_counterfactual_archive`、`shadow_counterfactual_audit` 和规范历史校验；完整套件保持未完成状态。相关回归日志为 `/tmp/fund-issues-scoped-pytest.log`，全量及诊断日志为 `/tmp/fund-issues-final-pytest.log`、`/tmp/fund-issues-fulltrace.log`。

本轮按用户要求以 `[skip ci]` 跳过 GitHub Actions。
