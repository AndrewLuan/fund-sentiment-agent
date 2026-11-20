# 基金管理人公告来源调查（2026-11-20）

本次调查使用 8 次 HTTP 请求，时间均为 UTC。原始响应和请求记录保存在 `data/research/manager-source-probe-20261120T135248/`。目录解析复用 `official_announcement_discovery` 及其华安、中欧解析器；HTTP 状态与解析结果分开记录。

## 华安 022653

[信息披露目录首页](https://www.huaan.com.cn/list/624/1.shtml)声明 `totalCount=38313`、`pageCount=1916`，首页列有多个基金的公告。这是跨基金信息披露目录的分页声明。请求[第 1916 页](https://www.huaan.com.cn/list/624/1916.shtml)得到 HTTP 404，终页可访问性和 022653 相关公告覆盖保持未知。

首页的搜索按钮打开 `articlesearch/index.shtml`，并将关键词与日期传入；搜索页再加载 `home/SiteSearch/searchArticleByKey.do`。本次关键词搜索页面返回相同的 HTML 外壳，代码关键词的后续加载请求返回 HTTP 404。该入口可供后续检查，其 022653 结果集和分页范围目前未知。

## 中欧 003096

[中欧产品页](https://www.zofund.com/fundDetail/003096/index.html)标识中欧医疗健康混合 C（003096）。[公告接口](https://www.zofund.com/ws-business-server/fund/productAnn?productId=391&pageNum=2&pageSize=10&isPreview=0&type=2&startDate=&endDate=&keyword=&selectTime=&siteno=main&merchantId=0)请求 `productId=391`，返回行标识 `productId=176`，该页声明 148 条、15 页。两个内部 ID 的语义与完整映射仍待官方依据确认。

接口第 2 页的 adId 12112 指向[中欧医疗健康混合型证券投资基金分红公告](https://www.zofund.com/tempdir/minisite/20210113/2ab15ef9-21a3-42d0-b10c-c5ffb98b7b07_1610538347540.pdf)。原文列明主代码 003095、C 类交易代码 003096、除息日 2021-01-18，支持该次分红适用于 C 类。其余公告及更正的覆盖范围保持未知。

## 请求账本

| 次序 | 起止时间 UTC | 请求 | 结果 | 本地记录 |
|---|---|---|---|---|
| 1 | 05:53:20.647–05:53:23.576 | 华安目录第 1 页 | 200，解析成功 | `huaan-capture.json`, `huaan.bin` |
| 2 | 05:53:23.677–05:53:24.020 | 中欧 productId 391，第 2 页，pageSize 10，type 2，其他筛选为空 | 200，解析成功 | `zofund-capture.json`, `zofund.bin` |
| 3 | 05:53:57.644–05:54:00.475 | 华安目录第 1916 页 | 404，抓取失败 | `huaan-last-capture.json`, `huaan-last.bin` |
| 4 | 05:54:00.477–05:54:00.598 | 中欧 adId 12112 对应 PDF | 200 | `pdf-request.json`, `zofund-dividend.pdf` |
| 5 | 06:05:17.028–06:05:17.836 | 华安搜索页，key=022653，日期空 | 200，HTML 外壳 | `huaan-search-code.json`, `.bin` |
| 6 | 06:05:17.836–06:05:18.495 | 华安搜索页，key=华安黄金ETF联接，日期空 | 200，HTML 外壳 | `huaan-search-name.json`, `.bin` |
| 7 | 06:05:18.495–06:05:18.878 | 中欧 003096 产品页 | 200 | `zofund-product.json`, `.bin` |
| 8 | 06:05:38.548–06:05:39.061 | 华安搜索加载接口，key=022653，日期空 | 404 | `huaan-results.json`, `.bin` |

两页华安搜索外壳的 SHA-256 相同；原件均保留。各记录包含完整参数、精确时间及响应哈希。研究用途是改进分红与折算的来源覆盖判断；目录中的单条命中须继续由公告原文核对份额、事件日期及更正关系。
