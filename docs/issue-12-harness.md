# DeepSeek Harness 只读接入（#12）

服务入口为 `python -B -m fund_research.readonly_mcp`，使用官方 Python MCP SDK 的 stdio 传输。四个工具读取保存报告和模拟账本，按基金返回预测依据、订单进度、涨跌准确率及已结清模拟交易胜率。实际采集、预测登记和模拟执行由 Dot 的现有工作流负责。

## 官方实现与固定版本

调研日期：2026-11-27。

| 上游 | 本轮固定版本 | 许可与适配范围 |
|---|---|---|
| [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness/tree/4b399c39a6d1479cd84ca591b4d7c88e24d38a96) | `4b399c39a6d1479cd84ca591b4d7c88e24d38a96`；`@deepseek-ai/dsh-mcp-client` `0.2.3-alpha.2` | MIT；复用现有 stdio MCP 插件、工作目录、参数、启动和调用超时配置。 |
| [官方 MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk/tree/v2.2.0) | **`mcp==2.2.0`**，临时环境已实际安装 | MIT；复用 `MCPServer`、`ToolError`、`ToolAnnotations`、官方 `Client` 及 stdio 子进程传输。 |

Harness 配置字段以[固定提交中的客户端说明](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/packages/mcp/mcp-client/README.md)为准。官方 SDK 后续发布的 `2.3.0` 与本轮安装验证的 `2.2.0` 分别记录；本轮依赖固定为 `2.2.0`。本适配代码自行实现项目数据投影，通过官方 SDK 完成协议处理。

项目已在 `project.dependencies` 中固定 `"mcp==2.2.0"`，`uv.lock` 已更新并完成共享开发环境安装。模块入口已可用，CLI 和 `project.scripts` 可继续沿用现有配置。

## 数据与查询

| 原始工具名 | 输入 | 数据与结果 |
|---|---|---|
| `predictions` | `fund_code`、`offset=0`、`limit=20` | 优先读取已保存 `forecast_cases`；显式 `--forecast-report` 使用 `Ledger.forecast_report()` 保存结果。完整保留原始依据及证据 ID。旧报告使用 `forecasts` 条目。 |
| `orders` | 同上，及 `account_id=sentiment` | 保存报告中的指定账户、指定基金模拟订单，包含原状态和日期字段。 |
| `prediction_accuracy` | `fund_code` | 读取逐例反馈；按原始前向准时／迟到／回放和方法分组，按目标净值日期等权汇总正确率，保留 pending、unknown 数量。 |
| `ledger_audit` | 同 `orders` | 在内存 SQLite 快照读取账户，调用现有 `ledger_net_audit.audit_ledger`；指定基金已完成批次中净盈利笔数／完成笔数为交易胜率。 |

基金输入接受 `003096` 和 `FD003096` 格式。账户接受 `sentiment`、`frequency`、`buy_hold`。分页每次 1–50 条，偏移 0–100000。准确率按全部符合条件的案例计算，分页只影响逐条返回。交易完成和待处理状态沿用现有审计；结果保留公司行为覆盖、来源认证等原字段及暂定模拟口径。

报告响应包含 `data_time`（保存报告的生成时间）、`read_at`（本次读取时间）、`source_sha256`、原报告状态和警告。账本审计的 `data_time_basis=account_snapshot_read_at` 表示本次读取账户状态的时刻；订单查询保留保存报告中的提交、确认和到账字段。保存报告可独立更新，调用者应逐次引用对应时间和哈希。

## 启动与配置

在安装项目依赖的同一 checkout 运行。路径为部署示例，接入时替换成 Harness 所在主机的真实绝对路径。

```sh
uv sync --frozen
.venv/bin/python -B -m fund_research.readonly_mcp \
  --report /workspace/shared/fund-sentiment-agent/project/data/forward/report.json \
  --paper-db /workspace/shared/fund-sentiment-agent/project/data/forward/paper.sqlite3
```

新报告的 `forecast_cases` 提供准确率案例。旧报告需要由现有工作流保存 `forecast-report` JSON，再添加 `--forecast-report /absolute/path/forecast-report.json`。报告发布属于已有运行工作流，服务每次查询读取最新保存内容。

将以下 entry 放入目标 Harness Cordis scope 的插件列表。运行主机须能读取同一套持久化数据。

```yaml
- id: fund-readonly
  name: '@deepseek-ai/dsh-mcp-client'
  config:
    serverName: fund_readonly
    transport: stdio
    cwd: /workspace/shared/fund-sentiment-agent/project
    command: /workspace/shared/fund-sentiment-agent/project/.venv/bin/python
    args:
      - '-B'
      - '-m'
      - fund_research.readonly_mcp
      - '--report'
      - /workspace/shared/fund-sentiment-agent/project/data/forward/report.json
      - '--paper-db'
      - /workspace/shared/fund-sentiment-agent/project/data/forward/paper.sqlite3
    startupTimeoutMs: 10000
    toolCallTimeoutMs: 10000
    closeTimeoutMs: 5000
    failOnStartupError: true
    reconnect:
      enabled: false
```

模型侧名称为 `mcp__fund_readonly__predictions` 等。工具定义带 `readOnlyHint=true`、`destructiveHint=false`、`openWorldHint=false`。用只读文件系统权限运行服务；Python `-B` 保持导入时的源码目录状态。服务通信使用 stdin/stdout，运行诊断由官方 SDK 写入 stderr。

## 有界读取与错误处理

JSON 上限为每份 8 MiB；SQLite 文件上限为 32 MiB；账户 JSON 上限为 4 MiB；单账户审计最多 500 笔订单；单次结构化结果上限为 256 KiB。SQLite 查询另有 2 秒 VM 执行预算。到达限制时返回明确错误，由调用者缩小分页或由现有发布工作流提供经过审计的保存结果。

SQLite 原文件以字节方式读取，检查普通文件、路径链接及读取前后文件身份和修改时间，再在内存连接查询。活动 `-wal`／`-journal` 存在时返回 `active_sqlite_journal_retry_or_publish_snapshot`；由现有工作流在事务完成后重试或发布一致、关闭日志的快照。查询保持原 SQLite 文件和目录状态。输入路径由启动参数固定；MCP 参数提供基金、账户与分页。

缺文件返回 `source_missing`；损坏 JSON 返回 `invalid_json`；缺少逐例反馈返回 `forecast_cases_unavailable_publish_report`；时间错误返回 `invalid_data_time`／`future_report_time`；损坏 SQLite 返回 `sqlite_snapshot_unreadable`。SDK 将这些 `ToolError` 转为 MCP `isError` 结果，调用者按原因处理。错误消息使用固定代码，可结合部署端日志排查。

## 离线协议验证

使用临时环境 `/tmp/fund-readonly-mcp-venv`，安装实际可用的 `mcp==2.2.0`。针对性命令：

```sh
PYTHONPATH=src /tmp/fund-readonly-mcp-venv/bin/python -B -m pytest tests/test_readonly_mcp.py -q
/tmp/fund-readonly-mcp-venv/bin/ruff check src/fund_research/readonly_mcp.py tests/test_readonly_mcp.py
```

本轮结果为 **22 passed**，Ruff 检查通过。临时环境的 exchange-calendars／NumPy 组合产生 5 条弃用警告。测试通过官方 `Client` 完成内存协议连接及真实 stdio 子进程连接。核对四个工具发现、结构化结果、错误结果和上下文关闭；10 秒总预算覆盖启动、请求及关闭，单请求读取预算为 5 秒。全程使用真实完成事件衔接。测试对数据目录和原件计算前后哈希，覆盖逐基金过滤、日期等权准确率、模拟净盈利闭环、缺失与损坏、路径链接、输入／输出／订单数量上限和活动日志拒绝。

## 真实 Harness 验证状态

2026-12-01 北京时间 11:05:44–11:05:46，Mac 上的专属临时官方 Harness 宿主已完成四项真实查询，退出码 0。使用固定提交 `4b399c39a6d1479cd84ca591b4d7c88e24d38a96`、Node `24.22.3`、pnpm `11.28.5` 和冻结依赖，构建官方 `host-libraries`。提交 `d99ac92` 中的探针通过官方 Cordis、工具执行器与 MCP 插件读取项目原始模拟账本及保存报告，模型调用数为 0。

四项 `FD003096` 查询均返回 `isError=false`，业务字段与独立 `ReadonlyQueries` 复算一致。预测包含两个方法各一条准时记录，sentiment 订单数和已完成批次数均为 0。三个输入文件前后 SHA-256 一致，四项响应的来源哈希全部匹配。完整回执 SHA-256 为 `bfcade52f067d5808fa08a7598e4eacf9082a61eed45100d566e6f4addc004f2`，输入核验为 `93861182e2c2d9f9d22c87d4a74b2b1290067e6fab27b3fa8544c23244d37ba2`，业务核验为 `51efcccdd706f8c38df03f6006c069dd3043aaf53cae2156d3024376d846ea07`。Dot 对其当前云端数据的查询及日常 profile 部署状态由云端独立留证。

### 已有宿主中的无模型验收路径

固定版本的 [MCP Manager](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/packages/mcp/mcp-manager/README.md) 随 Web／Desktop profile 挂载。在有权使用的专属宿主上，可以在 Settings 中单独添加 `fund_readonly` 服务器，用上面 stdio 配置中的实际 `cwd/command/args` 执行 probe，核对连接和工具列表。管理器是全 Host 范围；若只授权给某一 agent，应使用上述 scope 内插件配置，不在全局 Settings 添加。不要用 patch 覆盖现有服务器列表。probe 只能证明握手与发现。

若宿主已有获授权的程序化工具执行入口，使用其 [工具服务](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/docs/subsystems/tools.md) `ctx.tools.execute()` 发起普通工具调用批次，逐个调用四个 `mcp__fund_readonly__*` 查询并检查数据时间与来源哈希。这一路径不需要发起模型聊天或启动嵌套 DSH CLI；程序化调用没有模型步骤日志，须单独保存请求与结果。仅有 Settings、无已授权工具执行入口时，验收只记到发现阶段。开发机上发现的 MCP 插件源码快照及其他项目的通用 Cordis 依赖均不构成已运行的目标 Harness。

### Dot 在隔离的一次性宿主上调用四个工具

专属宿主可运行 [harness_readonly_probe.mjs](../tools/harness_readonly_probe.mjs)。它使用官方 Cordis Context，依次加载 session-projection、system-prompt、tools、native executor、MCP client；前四项的加载顺序可对照[上游测试](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/packages/mcp/mcp-client/tests/mcp-client.spec.ts)。不启动 Web、DSH CLI、Agent 或模型。四项查询都经过官方执行器和 stdio MCP 桥。

在临时构建目录准备官方源码的干净 checkout，提交为上表的 `4b399c3…`。使用该提交根目录 package.json 要求的 Node `^24.22.3 || >=26.13.1` 和 pnpm `11.28.5`。已验证的安装与构建命令为 `pnpm install --frozen-lockfile --ignore-scripts`，随后运行 `node --import tsx scripts/compile-referenced-projects.ts host-libraries`。也可复用同提交、同锁文件的可信构建。项目 Python 依赖由基金项目的 `uv.lock` 提供。构建或下载失败时记录具体缺项与实际退出状态。

在 Linux Dot 运行，指定真实路径（包括已经构建的上游 checkout）。`private_evidence_root` 是已存在的**私有持久化**证据目录。若日报未含 `forecast_cases`，将同批保存的 `forecast-report` 路径作为脚本最后一个参数。运行者只授予服务读取这些输入的权限；回执含原始报告字段，保留在私有目录。

```sh
: "${built_upstream:?设置可信的上游构建目录}" "${project:?设置基金项目目录}" "${private_evidence_root:?设置私有证据目录}"
umask 077
run_dir=$(mktemp -d "$private_evidence_root/harness-XXXXXX") || exit 1
mkdir "$run_dir/home" || exit 1
env -i PATH="$PATH" HOME="$run_dir/home" TZ=Asia/Shanghai \
  timeout -k 5s 90s node "$project/tools/harness_readonly_probe.mjs" \
  "$built_upstream" "$project" "$project/data/forward/report.json" \
  "$project/data/forward/paper.sqlite3" "$run_dir/receipt.json" \
  >"$run_dir/host.stdout" 2>"$run_dir/host.stderr"
code=$?
echo "$code" >"$run_dir/exit-code"
test "$code" -eq 0
```

回执内含插件版本与构建入口哈希、实际命令、起止时间、工具名、请求参数和结构化结果。各查询均需返回指定基金、可解析的数据时间及源 SHA-256，且回执 `ok=true`、退出码 0；另将摘要与实际输入快照哈希核对。看见四个名称、子进程启动或返回空样本本身都不证明预测与交易已完成，超时或无回执记为失败。这个探针验证专属临时宿主的集成；它不表示日常 Web/Desktop profile 已部署。
