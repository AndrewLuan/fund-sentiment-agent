# #10：较大任务检索与 Harness 只读适配复用实例

本记录对应 [#10](https://github.com/AndrewLuan/fund-sentiment-agent/issues/10)、父任务 [#4](https://github.com/AndrewLuan/fund-sentiment-agent/issues/4) 和本轮 [#12 Harness 只读查询适配](https://github.com/AndrewLuan/fund-sentiment-agent/issues/12)。核验日期为 2026-11-27。规则已写入 `AGENTS.md` 和 `.agents/skills/fund-research/SKILL.md`；该实例已合入 `docs/reuse.md`，实施版本和验收结果见对应交接文档。

## 需求与检索

#12 要求通过 Harness 按基金查询预测依据、模拟订单进度和历史胜率，读取保存报告并调用现有只读审计入口。接入配置需给出工作目录、账本路径、启动命令、错误处理和数据时间；验证包括协议客户端离线查询及获授权环境中的 Harness 查询。

确定方案前执行的网页检索为 `site:github.com/deepseek-ai DeepSeek harness` 和 `site:github.com/modelcontextprotocol python-sdk LICENSE`。随后通过 GitHub API 取得官方提交、固定提交的文件索引及相关源码，并跟进 Harness README 引用的 Cordis 论文。GitHub 连接器读取私有 issue 返回 404；本机 GitHub CLI 的结构化只读查询取得 #10、#4 和 #12 正文，#10 与 #4 的评论均为空。

## 固定来源与许可

| 工作 | 固定版本与核验入口 | 许可与本次用途 |
|---|---|---|
| DeepSeek Harness | [`deepseek-ai/deepseek-harness`，commit `4b399c39a6d1479cd84ca591b4d7c88e24d38a96`](https://github.com/deepseek-ai/deepseek-harness/tree/4b399c39a6d1479cd84ca591b4d7c88e24d38a96)；[`dsh-mcp-client/package.json`](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/packages/mcp/mcp-client/package.json) 声明包版本 `0.2.3-alpha.2` | [MIT，Copyright 2026 DeepSeek](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/LICENSE)；[`THIRD_PARTY_NOTICES.md`](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/THIRD_PARTY_NOTICES.md) 分列第三方声明。本次取得 MCP 桥源码与配置，核对宿主接入方式。 |
| MCP 官方 Python SDK | [`modelcontextprotocol/python-sdk`，tag `v2.3.0`，commit `2118f14f8a19bc158d8a1cf90af58d85d187f849`](https://github.com/modelcontextprotocol/python-sdk/tree/2118f14f8a19bc158d8a1cf90af58d85d187f849)；tag 的 Git ref 直接指向该 commit | [MIT，Copyright 2024 Anthropic, PBC](https://github.com/modelcontextprotocol/python-sdk/blob/2118f14f8a19bc158d8a1cf90af58d85d187f849/LICENSE)。本次取得服务端、stdio 和官方工具示例；接入方案优先直接依赖 SDK。 |
| Cordis 架构论文 | [*A Programming Paradigm for Spatiotemporal Composability*，arXiv:2608.25512v1，2026-08-26](https://arxiv.org/abs/2608.25512v1)；由固定 Harness README 引用 | 页面许可为 [arXiv non-exclusive distribution license](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)。本次阅读摘要，了解插件动态组合与生命周期的背景；MCP 字段依据对应源码核对。 |

Harness 上述包依赖 `@modelcontextprotocol/client` 与 `@modelcontextprotocol/core` `2.2.0`。这些 TypeScript 包的版本与 Python SDK tag 分别记录。Python SDK 固定提交的 [`pyproject.toml`](https://github.com/modelcontextprotocol/python-sdk/blob/2118f14f8a19bc158d8a1cf90af58d85d187f849/pyproject.toml) 声明 Python `>=3.10`，与项目当前 `>=3.11,<3.14` 的解释器范围相容。依赖解析和跨解释器行为由实施会话验证并记录实际锁定版本。

## 已取得的实现与核验依据

相关文件通过 `gh api repos/OWNER/REPO/contents/PATH?ref=COMMIT -H 'Accept: application/vnd.github.raw+json'` 保存到 `/private/tmp/issue-10-upstream/`，同目录 `manifest.json` 记录 15 个文件的仓库、commit、路径、UTF-8 原始字节数和 SHA256。该临时目录供本轮源码阅读；以下固定链接与哈希构成仓库中的持续核对入口。

| 已取得文件 | SHA256 | 核对结果 |
|---|---|---|
| [Harness `packages/mcp/mcp-client/src/config.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/packages/mcp/mcp-client/src/config.ts) | `3fb8f2d33682f3733ed4aa584afd519c034d95d150202d68fa39d6333afb4437` | `StdioSchema` 接受 `serverName`、`command`、`args`、`env`、`cwd` 和启动、调用、关闭超时；`serverName` 为 1–32 位字母、数字、下划线或连字符。 |
| [Harness `packages/mcp/mcp-client/src/index.ts`](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/packages/mcp/mcp-client/src/index.ts) | `2cb14d9e450bfecade9f1a98686ec8597a41d3fe157dd28656eb64f2f2175ff1` | 已取得 MCP 插件入口；[同提交包说明](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/packages/mcp/mcp-client/README.md) 给出 `mcp__<serverName>__<tool>` 命名和 stdio 配置形状。 |
| [Python SDK `src/mcp/server/mcpserver/server.py`](https://github.com/modelcontextprotocol/python-sdk/blob/2118f14f8a19bc158d8a1cf90af58d85d187f849/src/mcp/server/mcpserver/server.py) | `fa61ae394dc4809c683f2878c3fc172da43c1387a3408835f89137ea34d57d4d` | `MCPServer.tool` 注册类型化函数并接收工具注解；`run(transport="stdio")` 运行 stdio 服务。 |
| [Python SDK `src/mcp/server/stdio.py`](https://github.com/modelcontextprotocol/python-sdk/blob/2118f14f8a19bc158d8a1cf90af58d85d187f849/src/mcp/server/stdio.py) | `2a3e73aee57056a05def81cbad210458437de97b4da0c9993325b19636bca9ec` | 已取得官方 stdio 传输实现，供协议接线复用。 |
| [Python SDK `docs_src/index/tutorial001.py`](https://github.com/modelcontextprotocol/python-sdk/blob/2118f14f8a19bc158d8a1cf90af58d85d187f849/docs_src/index/tutorial001.py) | `73b0c3ee07e9b7f9053f209979aa92099e485f6cf60a0026749f3dadd0bd1bc6` | 已取得官方最小工具／资源注册示例，适配为基金查询函数。 |

实施优先采用 SDK 依赖和 Harness 已有 MCP 客户端配置。复制官方示例或源码的部分，随复制内容保留相应 MIT 版权与许可声明；直接依赖方式保留包内声明及项目依赖清单中的固定版本。

## 需求对应关系与适配范围

| 需求 | 复用的现有工作 | 具体补充功能与验证 |
|---|---|---|
| Harness 发现并调用查询工具 | Harness `dsh-mcp-client` stdio 配置和命名；Python SDK `MCPServer`、工具注册与 stdio | 补充基金查询工具及可直接配置的模块启动入口；用协议客户端枚举工具、调用查询并检查结构化结果。 |
| 按基金读取预测依据、实际结果及历史准确率 | 项目 `Ledger.forecast_report()` 及其锁内读取、最新结算和原有评分 | 补充基金与日期筛选及结果裁剪；保持原报告的分组、分母和策略版本，覆盖待结算及更正案例。 |
| 读取模拟建议、申请与订单进度 | 保存的 `report.json`、`advice_daily_view.build_advice_view` 及既有进度审计入口 | 补充按基金关联后的只读投影；使用已有报告或经审阅的只读入口，检查订单状态与建议身份。 |
| 展示已结清交易胜率 | 保存报告中的既有交易审计结果与项目现有胜率计算 | 透传原口径、分母、日期和待结算数量；用已结清、持有中及未知案例核对。 |
| 工作目录、数据路径和错误处理 | Harness `cwd/command/args/env` 与显式超时；项目已有配置及报告时间字段 | 补充明确路径、允许读取的文件／审计入口、数据时间与报告生成时间；覆盖文件缺失、损坏、路径错误和超时。 |
| 通过宿主完成接入验收 | Harness 官方 stdio 客户端与本项目离线适配 | 保存环境、Harness 提交、SDK 锁定版本、配置、查询、时间及实际结果。宿主对话与运行授权按项目约定由用户和 Dot 确定。 |

现有项目已经提供账本评分、建议关联和模拟交易审计。新增功能集中在查询筛选、结构化输出、数据时间和 MCP 接线。协议实现由官方 SDK 提供，基金业务计算继续调用项目已有模块。只读性质通过可调用函数、文件访问方式和行为测试核对。

## 本次验证与集成交接

本次已读 issue 正文与评论、固定版本的相关源码和许可，并将规则写入两个入口。来源核验及下载均为只读网络请求；本次修改对象为三个 Markdown 文件。实施会话负责 MCP 接口、依赖锁定、协议测试和 Harness 查询记录，主会话已将本例追加到 `docs/reuse.md`，#10 的四项规则和记录验收已落实。
