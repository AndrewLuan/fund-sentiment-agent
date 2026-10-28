# 基金舆情研究 Agent

在 Codex 内运行的基金研究项目：广域搜集公开信息，结合基金历史涨跌进行次日预测，并用实际净值检验和改进方法。

当前交付是设计方案、项目级 Skill 和配置模板。数据适配器、预测账本和评估程序尚未实现；没有安装第三方项目、启动定时任务或产生实际预测。

- [设计方案](docs/design.md)：运行方式、预测与实验的关系、数据约定和实现顺序。
- [模块复用](docs/reuse.md)：已有项目的可复用入口、适配范围与证据。
- [项目 Skill](.agents/skills/fund-research/SKILL.md)：Codex 的研究入口，按需选用能力。
- [配置模板](config/project.toml)：基金名单、预测时间与研究预算，均可后续修改。

本阶段由当前 Codex 会话承担 LLM 推理。不启动 DSH，也不通过额外的模型 API、本地 LLM 服务或嵌套 Agent CLI 完成任务。普通网页/行情访问和本地非 LLM 模型计算不属于这一限制。

项目托管于 GitHub 私有仓库 [AndrewLuan/fund-sentiment-agent](https://github.com/AndrewLuan/fund-sentiment-agent)，以 `main` 为主线。
