# 基金舆情研究 Agent

在 Codex 内运行的基金研究项目：广域搜集公开信息，结合基金历史涨跌进行次日预测，并用实际净值检验和改进方法。

已实现 AKShare 取数、检索记录与证据关联、方法快照、舆情标注与特征导出、预测登记、净值结算、评分，以及 scikit-learn 小模型研究和推理。已配置基金 003096、022653、023520。开发主对话负责设计、代码与结果汇总；实际采集、预测及运行验证由 Codex 原生 `gpt-6.1-terra`／`medium` 子会话执行。采集可按基金、平台或查询并行分工，分别保存原始返回与实际用量。

2026年11月13日报告快照中，两个方法各有3条已结算预测，共覆盖11月4日这一个目标日。两者方向准确率均为0%，Brier均为0.288409；稳定预测效果仍需更多前向日期验证。三个基金的最新净值日期均为11月12日，模拟账户收益状态为暂定。日程在同日核验时为暂停，后续执行状态以原生任务为准。[前向复核记录](docs/research.md#前向闭环复核与11月12日净值刷新)保留实际命令、时点与结果边界。

安装和检查：

```bash
uv sync --locked --group dev
uv run fund-research status
uv run pytest -q
```

`uv.lock` 固定依赖。若系统没有 uv，可先在虚拟环境中通过 `python -m pip install uv==0.13.6` 安装。

- [设计方案](docs/design.md)：运行方式、预测与实验的关系、数据约定和实现顺序。
- [模块复用](docs/reuse.md)：已有项目的可复用入口、适配范围与证据。
- [项目 Skill](.agents/skills/fund-research/SKILL.md)：Codex 的研究入口，按需选用能力。
- [配置模板](config/project.toml)：基金名单、预测时间与研究预算，均可后续修改。
- [使用说明](docs/usage.md)：命令、输入格式、完整研究交接及当前限制。
- [前向模拟运行](.agents/skills/fund-research/references/forward.md)：已选三只基金、日程、账户与本地收益看板；费用和到账采用明确模拟假设。
- [历史研究记录](docs/research.md)：固定协议、实际结果及下一步判断；目前尚未确认稳定改善。
- [历史舆情资料](docs/historical-sentiment.md)：新闻归档的可用性、结构审计和时间限制。

本阶段由当前 Codex 会话承担 LLM 推理。不启动 DSH，也不通过额外的模型 API、本地 LLM 服务或嵌套 Agent CLI 完成任务。普通网页/行情访问和本地非 LLM 模型计算不属于这一限制。

项目托管于 GitHub 私有仓库 [AndrewLuan/fund-sentiment-agent](https://github.com/AndrewLuan/fund-sentiment-agent)，以 `main` 为主线。
