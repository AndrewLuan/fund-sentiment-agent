# 历史舆情资料与可用性

历史研究需要当时已有的信息。现在采集旧文章、由 Codex 重新解释，可以用于提出假设，但不能记成当年已经形成的标注。当前项目尚未取得连续、多年的基金相关舆情快照；价格模型的历史成绩不能代替舆情模型成绩。

## GDELT 归档

[GDELT 2.0](https://blog.gdeltproject.org/gdelt-2-0-our-global-world-in-realtime/) 从 2015 年开始提供全球新闻数据。[Translingual](https://blog.gdeltproject.org/gdelt-translingual-translating-the-planet/) 处理多种语言，包括中文。归档已有主题、实体与 tone 元数据，研究时可以读取这些数值，无需本项目调用额外 LLM。它覆盖的是供应商收录的新闻，不能代表所有平台上的投资者表达。

时间字段必须分开保存：归档批次表示供应商处理时间，`retrieved_at` 表示本项目实际下载时间，原始 `DATE` 字段不作为精确发布时间。部分记录另有 `PAGE_PRECISEPUBTIMESTAMP` 元数据，但不能把缺失时间补成批次时间。供应商历史归档与项目当时已经获取的快照是两类证据。[GKG 2.1 字段说明](https://data.gdeltproject.org/documentation/GDELT-Global_Knowledge_Graph_Codebook-V2.1.pdf)、[文章时间元数据说明](https://blog.gdeltproject.org/new-gkg-2-0-article-metadata-fields/)

首次探针固定检查三个 UTC 批次，单个压缩包限 15 MiB、总量限 45 MiB、单次请求限 120 秒。不替换失败日期，也不从预测效果反选资料：

| 批次 | 结果 |
|---|---|
| 2015-07-01 12:00 | 下载完整；27 列结构检查发现第 3826–3830 行异常 |
| 2019-07-01 12:00 | HEAD 返回 15,748,793 字节，超过单包上限，未下载 |
| 2023-07-03 12:00 | 下载超时；保存的是不完整 ZIP，不作为可读归档 |

原探针没有一个批次完全通过。它验证了具体下载与结构问题，不能据此推断历史覆盖率或预测效果。研究文件保存在被 Git 排除的 `autoresearch/classic-261028-2237/gdelt-probe/`；原协议、下载时间、内容哈希和失败结果均保留。

## 显式隔离坏行

本地适配器复用 DuckDB 的 CSV rejects 功能：固定 27 个字符串列、关闭类型与格式推断、保留空字符串，完整读取后分别输出有效记录和错误表。错误表保存原文、行号、字节位置和原因。任何坏行都令结果为 `partial`；程序不拼接破损记录，也不删除内容重复的新闻。`passed` 只说明结构读取通过，不证明正文真实性、时间可用性或金融相关性。[DuckDB 官方接口](https://duckdb.org/docs/2.0/data/csv/reading_faulty_csv_files)

`audit-gdelt` 只读取本地 ZIP，不下载新闻、不生成舆情特征、不连接净值或训练模型。它不能把归档批次写入项目标注的 `observed_at`。后续如使用归档回放，需要另行固定日期范围、来源筛选、可用时间假设和评估口径。

在另存的离线诊断协议下，DuckDB 2.0.0 对已有 2015 年文件读出 4,809 条结构有效记录，并隔离第 3826–3830 行；有效行与拒绝行合计为原文件的 4,814 个物理行。错误表有 104 项，因为一个坏行可能触发多个列错误。结果保持 `partial`，原探针失败记录未变。有效记录中有 1,933 个重复的记录 ID 行，全部保留；本次未据此计算中文或金融相关覆盖率。

GDELT 要求在使用或再分发数据时注明来源并链接其网站；这不授予原新闻正文的再分发许可。项目 GitHub 仅托管适配代码、依赖锁和研究说明，不上传本次下载的新闻元数据。[使用条款](https://www.gdeltproject.org/about.html#termsofuse)

## 日频报纸不确定性指数

另一个可直接取得的数值来源是 Huang–Luk Daily China EPU。作者说明它依据 114 家中国报纸计算经济政策不确定性；它不是正负情绪比例，也不能直接检验“喊快跑之后会涨”。[作者网站](https://economicpolicyuncertaintyinchina.weebly.com/index.html)

本次取得的[公开工作簿](https://economicpolicyuncertaintyinchina.weebly.com/uploads/1/2/2/7/122762465/cnepu_daily_18_june_2022_updated.xlsx)为 243,213 字节，包含 2000-01-01 至 2022-06-17 的 8,204 条日频记录，另有空行和更新说明。适配器用 pandas/openpyxl 读取，明确记录移除的这两行；遇到未知页脚、缺日、重复日期或缺少匹配值均拒绝，不填零或前向填充。

网站写每日中午更新，但这不能证明该文件中每个历史数值当日已经发布，也没有提供逐日修订版本。因此实验显式使用 `archive_assumption`：以指标所属日的下一自然日上海时间 12:00 为假定可用时刻，23:00 为研究截止；真实下载时间独立保留。只计算 `log1p(EPU)`，让模型在开发折内学习方向。完整范围和方法在[独立协议](../config/epu-research-protocol.toml)中固定。

档案模式仅允许开发比较，不计算测试成绩，其模型文件标为 `archival_research_only`，现有推理入口拒绝加载。即使开发指标改善，也不能据此声称已经验证实时预测能力。作者开放指数供公众使用，网站未注明标准开放许可证；本项目只保存来源与方法，不上传工作簿或报纸正文。
