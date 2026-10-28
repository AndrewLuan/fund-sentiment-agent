# 复用与适配决策

核验日期：2026-10-28。

当前以 Codex 会话作为研究与推理宿主，用项目 Skills 组织能力，用数据脚本和本地非 LLM 模型完成计算。广域搜索、提出假设、解释结果和修改方法由 Codex 完成。当前不启动 DSH，不通过 SDK、HTTP、CLI 或第三方框架调用额外 LLM。

先复用已有宿主和数据模块，再补基金预测所需的接口。基金代码、信息截止时间和预测时间后续配置；重复舆情保留，去重不作为采集或预测的前置步骤。

| 能力 | 选择与复用范围 | 本项目的适配 | 许可与核验状态 |
|---|---|---|---|
| Agent 宿主、广域搜索、文件和程序操作 | 直接使用当前 Codex 会话及其可用工具；研究方法写成项目 Skills | 约定输入、输出和运行记录；不另写 Agent 主循环或模型 Provider | 使用当前环境；工具可用性以每次会话为准 |
| 基金与市场数据 | 优先适配 [fund-rotation-analyst](https://github.com/thincat75/fund-rotation-analyst) 的数据采集脚本和 JSON 交接方式 | 只取目标基金、净值、行情与暴露所需的数据入口；补齐信息可用时间、缺失值和来源字段 | MIT；已读文档，未安装、未运行 |
| 基金估值、回测和模拟账户 | 后续评估 [WealthAgent](https://github.com/hkwuks/WealthAgent) 的非 LLM 数据与计算 API | 为所需端点编写薄适配器；接入前检查完整调用链，确认不会启动其 LLM 功能 | GPL-3.0；已读部分源码，未部署、未验证成交或确认规则 |
| Prompt 与 Skill 的候选优化 | 参考 [GEPA](https://github.com/gepa-ai/gepa) 的“候选—评分—反馈”接口；候选内容当前由 Codex 修改 | 评分函数输出数值和失败案例；项目保存候选内容、父版本与评估结果 | MIT；当前禁用其优化运行入口 |
| 指标与小模型研究 | 参考 [RD-Agent](https://github.com/microsoft/RD-Agent) 的因子、模型、实验与反馈分工 | Codex 编写或修改候选；本地非 LLM 程序训练、预测和评分 | MIT；当前不启动 `fin_factor`、`fin_model` 或 `fin_quant` |

`fund-rotation-analyst` 已提供 `collect_fund_data.py`、分析和报告脚本，但其完整 Skill 面向持仓复盘、轮动与配置建议。本项目预测单只基金下一交易日涨跌，因此保留采集和结构化数据接口，按需要提取计算模块，不继承其整套报告规则、默认组合权重或周报流程。[上游 Skill](https://github.com/thincat75/fund-rotation-analyst/blob/main/SKILL.md)

WealthAgent 源码中的 `FundPaperEngine` 继承通用模拟引擎，包含 JSON 状态保存、基金成本和风控配置。它是模拟账户的候选实现，不能把“源码存在”记作“已验证可用”。当前优先完成预测闭环；后续如需要模拟交易，再核验申赎时间、确认净值、费用和状态恢复。[基金 API](https://github.com/hkwuks/WealthAgent/blob/main/backend/api/fund_quant.py)、[模拟账户源码](https://github.com/hkwuks/WealthAgent/blob/main/backend/fund_quant/paper/paper_engine.py)

GEPA 的优化 Skill 明确包含 LLM proposer 和 Claude 子进程入口；RD-Agent 的金融工作流包含自主提案与实现。当前只借鉴接口和实验组织方式，不把它们描述成已有“无需模型 API”模式。只有单独核验过调用链、确认不触发任何 LLM 的纯计算组件，才可进入后续复用清单；本次尚未选定此类组件。[GEPA Skill](https://github.com/gepa-ai/gepa/blob/main/.claude/skills/gepa-optimize-anything/SKILL.md)、[RD-Agent 工作流](https://github.com/microsoft/RD-Agent#-run-the-application)

第一实现切片按下面的顺序落地：

1. 定义项目 Skill、可配置基金列表，以及证据、预测、实际结果和方法版本的数据契约。用本地样例走通交接，不要求现在指定基金或运行时间。
2. 从 `fund-rotation-analyst` 选择一个数据入口，先验证输出、日期语义与依赖，再封装适配器。导入上游代码时记录固定 commit、来源路径和许可证，不以持续变化的 `main` 作为可复现版本。
3. Codex 通过现有搜索工具发现相关舆情，保存来源与采集时间；结合历史数据生成一次预测。原始采集结果保留重复表达；任何传播量指标都同时记录搜索范围，避免把搜索量变化误当作市场情绪变化。
4. 用确定性程序登记预测、读取后续实际净值并评分。Codex 根据反馈修改候选 Skill 或数值方法；本地非 LLM 程序完成训练与时间顺序验证。

第一切片的交付是可检查的数据与评分闭环，以及明确的上游适配入口。当前第三方候选均未安装或集成；设计完成不代表预测效果已得到验证。MIT 组件导入时保留版权与许可文本；WealthAgent 若进入代码整合或再分发范围，再按实际用法处理 GPL-3.0 要求。上述许可来自各上游仓库当前标识，具体导入文件及其依赖仍需逐项记录。
