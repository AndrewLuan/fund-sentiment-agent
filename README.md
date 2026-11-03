# 基金舆情研究 Agent

在 Codex 内运行的基金研究项目：广域搜集公开信息，结合基金历史涨跌进行次日预测，并用实际净值检验和改进方法。

已实现 AKShare 取数、检索记录与证据关联、方法快照、舆情标注与特征导出、预测登记、净值结算、评分，以及 scikit-learn 小模型研究和推理。研究判断与广域搜索由当前 Codex 承担。已配置基金 003096、022653、023520，并开始记录真实前向预测与模拟账户；结果仍待后续净值结算。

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
