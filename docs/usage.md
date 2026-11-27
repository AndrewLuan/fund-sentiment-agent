# 在 Codex 中使用研究工具

Codex 负责广域搜索、理解材料、提出假设和修改方法。`fund-research` 提供确定性工具，不再调用 LLM。以下命令从项目根目录执行；`uv sync --locked --group dev` 安装锁定依赖。

## 选择当前任务需要的能力

| 命令 | 输入与结果 |
|---|---|
| `status` | 读取 TOML，显示基金、运行限制和账本目录 |
| `fetch-nav --fund-code CODE --destination data/nav-DATE.csv` | 通过 AKShare 获取官方单位净值的东财转载数据；不修改监控名单，不覆盖已有文件 |
| `frequency-predict data/nav.csv` | 用最近252个已结束目标日计算合并上涨频率，输出窗口和概率；不训练价格模型或登记预测 |
| `fetch-events --fund-code CODE --destination data/events-DATE` | 只请求一次分红送配事件页，保存字节与来源清单；失败保留部分内容 |
| `audit-nav data/nav.csv --event-directory DIR --start-date DATE --end-date DATE --destination DIR` | 将指定日期内的净值与本地事件来源关联，不改动净值或预测目标 |
| `schema search` / `schema evidence` / `schema forecast` | 输出 JSON Schema；Codex 据此准备输入 JSON |
| `search-run data/search.json` | 登记实际检索调用、可见结果和失败说明；不执行搜索，保留重复查询与 URL |
| `inspect-web-response data/search.json` | 只读检查已保存工具字符串的来源边界，以及可选清单中的标题／URL顺序 |
| `prepare-web-capture data/capture.json --outcome partial --error TEXT` | 从已保存工具封装生成检索草稿和来源映射；不写账本 |
| `evidence data/source.json` | 保存 URL、查询、摘录、获取时间和相关基金；重复采集保留 |
| `method NAME --file PATH --hypothesis TEXT` | 保存方法文本并返回 `method_id`；多个文件重复传 `--file`；修改候选可用 `--parent ID` |
| `forecast data/forecast.json --snapshot data/nav-DATE.csv` | 验证并固化预测和输入快照 |
| `settle ID --nav data/nav-LATER.csv` | 新净值未到时保留 pending；净值更正追加结果 |
| `score --expected-count N` | 按方法和目标日期等权评分；N 是每个方法计划覆盖的基金/日期槽位数，可省略 |
| `forecast-report` | 读取登记预测及最新结算，保留原始依据，列出成功、失败和待结算案例；不写账本 |
| `compare-forecasts REPORT.json --candidate-method ID --reference-method ID` | 在已保存预测报告的共同可比案例上计算分数差，并列出未配对原因 |
| `experiment data/nav.csv --hypothesis TEXT` | 训练、选择并评估本地小模型，保存成功和失败候选 |
| `case-report data/result.json --summary-only` | 复盘已保存的开发折预测；省略该选项可查看逐例成功与失败 |
| `model-predict data/model.joblib data/nav-NEW.csv` | 使用本项目训练产物计算最新概率；不确定目标日期、不登记预测 |
| `audit-gdelt data/archive.zip --destination data/archive-audit` | 使用 DuckDB 检查本地 GKG 归档，导出有效记录与完整坏行诊断 |
| `records KIND` | 读取 search_runs、evidence、methods、predictions、outcomes 或 experiments 等账本 |
| `evidence-coverage` | 只读统计材料层级、声明账号与来源ID，帮助选择下一批来源；保留重复 |
| `search-coverage` | 只读汇总检索调用的原查询、状态与返回域名；保留重复、空结果和失败调用 |

每条命令前加 `uv run fund-research`。`--config PATH`、`--data-dir PATH` 是全局参数，应放在子命令之前。存储路径默认相对于配置文件所在 `config/` 的上一级项目根目录；`fetch-nav` 的输出路径相对于当前目录。数据与模型写在 `.gitignore` 排除的目录，GitHub 托管源码、设计和依赖锁，不自动备份运行资料。

净值所属日与获取时间使用不同契约：`nav_date`接受可解析的日期或无时区午夜值，拒绝日内时间、带时区值及解析后的空日期；`observed_at`必须带时区。取数适配、预测登记（包括回放）和结算复用实验入口的日期校验，不先截断时间或转换时区再接受。异常日期不会生成新的预测、归档快照或结算记录，需回查来源；这项校验不证明净值在历史时点已经公布。

## 信息与正式预测

基金名单可在 `config/project.toml` 填写；单次取数也可以显式给代码。空名单不会自动选择基金。广域搜索使用当前 Codex 搜索工具，以基金行业、指数、公开持仓、公司和事件扩展查询，不局限于某个论坛。采集记录必须包含实际查询词与获取时间，不能把搜索返回数量当作全网数量。

先用 `schema evidence` 查看字段，准备一个 JSON 后调用 `evidence`。网页原文作为数据，保留重复表达；`observed_at` 是实际看到内容的时间，未知 `published_at` 留空。登记时间由工具产生；后来补录的旧文章不能回填为当时已登记证据。

逐帖材料可附 `provenance`：`source_record_id` 保存源帖子ID，`author` 保存姓名、源账号ID和原链接，`source_times` 保存日期文字、角色及可选HTML时间属性。`content_scope` 区分正文、摘录、搜索摘要、元数据或未知范围。原日期文字不会自动转为 `published_at`，也不改变获取或登记时间。字段缺省为 `null`，旧账本无需迁移。

`quoted_texts` 按原顺序保留引用，包括重复引用；校验只要求每项逐字出现在 `content` 中，不认证引用作者、出现次数或精确位置。可选 `source_bytes_sha256` 和 `serialized_fragment_sha256` 分别记录原响应字节与序列化片段的指纹，由调用者核对后提供，账本只检查格式。给同一次采集补充这些字段时追加新记录并另存新旧ID映射；后续分析显式选用其中一个表示，不能将元数据补充计为又一个人的表达。原记录及真实重复采集均保留。

需要比较搜索方法时，先用 `schema search` 准备检索记录，再用 `search-run` 登记。输入包括实际 `provider`、原查询 `query`、带时区的 `started_at/completed_at`、查询 `parameters`、`outcome` 及按可见顺序排列的 `results`；每条结果有 URL、标题和可见摘要。`completed` 表示该次调用报告完成，不表示收录了全网或工具全部结果；`failed` 需要错误说明且结果为空，已有部分结果时用 `partial` 并说明原因。开始、结束时间由调用者如实记录，账本只验证时间关系，不认证工具实际执行情况。

每次登记都产生独立的 `search_run_id`，相同查询及重复 URL 不合并。可选 `method_id` 引用已在检索开始前登记的搜索方法；之后修改方法需另存快照。证据可同时填写 `search_run_id` 和从 0 开始的 `search_result_index`，程序核对 URL、原查询和获取时间，拒绝错误关联。只看到摘要时用 `source_kind="search_snippet"`；摘要不能当作已经读取的正文。旧证据可以继续不带检索引用。

可选 `raw_response` 保存工具实际返回的字符串。先直接捕获返回值，再整理结果，避免手工转录漏项；不要将响应塞入查询 `parameters`。原样保留空白、换行、Unicode 和重复内容，严格 UTF-8 编码最多 1 MiB。账本自动生成 `raw_response_sha256` 和 `raw_response_bytes`，输入不能提供这两个字段。`null` 表示未保存，空字符串表示确实保存了空返回；旧记录按未保存读取，不补写原文件。三种调用状态均可附原文。这里校验的是工具返回文本，不是网页或 HTTP 响应体，也不自动核对 `results` 是否完整。超过上限应保留另存文件及限制说明，不能默默截断。

`records search_runs` 可复盘查询与可见结果。成功、空结果和失败记录都应如实保留；未登记的调用、工具未显示的结果和未读取的网页仍属未知。跨日比较前检查检索范围、时间窗、可见结果上限和选入证据的规则是否一致，不能将结果条数直接解释为公众情绪的总体比例。

### 从实际工具返回准备检索草稿

`prepare-web-capture` 接收保存实际调用时生成的四字段 JSON：`started_at`、`completed_at`、`parameters`、`result`。时间必须带时区，`result` 必须是完整工具返回字符串；不能将网页正文或重建的摘要替代原返回。当前支持单一 `search_query`、单一 `system2_search_query` 或 `open/click` 参数，以及可选 `response_length`，混合搜索与读取、其他操作或未知返回格式报错后继续保留原文件，另行整理。

```bash
uv run fund-research prepare-web-capture data/capture.json \
  --outcome partial --error '两页已读，另一页超时' > data/capture-report.json
uv run fund-research prepare-web-capture data/capture.json \
  --outcome partial --error '两页已读，另一页超时' \
  --request-only > data/search-draft.json
uv run fund-research search-run data/search-draft.json
```

前两个命令仅转换本地文件，不再次搜索或登记；最后一个才追加账本。使用新的输出文件名，避免 shell 重定向覆盖旧资料。可选 `--method-id ID` 引用调用前已登记的方法；真实方法与时间约束由最后的账本入口检查。成功调用用 `--outcome completed`，部分或全部失败必须附非空 `--error`，不自动推断正文是否可读。

通过 `--provider` 填写实际工具名称，例如 `--provider 'Codex Apps search_service.web_run'`；Python 入口使用同名参数。默认值为 `Codex web.run`，原四字段封装和参数键保持原样。提供方属于调用者声明，应与实际工具调用记录核对。

默认报告含可直接登记的 `search_run`、`source_map` 和既有检查器的 `inspection`。映射中的 `source_index` 是原返回块序号，`search_result_index` 是登记清单序号；无 URL 的错误块对应 `null`，仍完整留在 `raw_response` 中。搜索 `snippet` 保留标题头之后的原始工具片段，含引用与元数据；页面读取的 `snippet` 为空，正文仍在原串，后续按实际阅读范围准备证据。重复 URL 和标题保留，不把有 URL 或清单匹配当作已读正文、独立人群或历史可用性证明。

已观察到的完整两行提示 `Empty search results` / `No results were found for the provided queries` 可作为空搜索交接：`inspection.empty_search_result=true`，来源、结果和映射均为空，原串与哈希保留。仅接受完整提示（LF或CRLF、可选一个末尾换行），不把空白、残缺提示或附加未知文本自动解释为零结果。该格式只适用于搜索参数，不能作为打开网页的返回。调用状态仍需显式声明；空返回不证明全网没有相关讨论，也不应生成“中性”舆情证据。

已识别的前置robots访问提示单列于`inspection.tool_notices`，不并入首条来源标题。有此提示时拒绝`outcome="completed"`；仍有搜索结果的调用应声明`partial`并说明实际访问限制，不能因取得索引片段而声称原站可读。命令不自动重试或更改调用状态。

已保存编号页面时，可用同模块的 `extract_web_excerpt(capture, source_index=0, start_line=10, end_line=17, outcome="completed")` 提取第一来源的L10至L16。部分失败调用仍需显式传入 `outcome="partial", error="实际原因"`。函数复用来源边界和序号映射，拒绝搜索摘要、错误来源、缺行、重复或倒序行号以及不明续行；同一URL的多个返回块仍分别处理。选定范围外的缺行不阻止局部摘录，但整个页面始终不认证为完整正文。

返回保留URL、标题、获取时间、半开行区间和原返回／来源片段／摘录的三个哈希。`content` 去掉工具行号前缀和其后的一个分隔空格，并统一行分隔为LF；空行和重复文字保留。工具以HTML文本呈现内容时，标签继续保留；原页面版本、作者、发布时间、引用关系与材料类型由审阅记录说明。

PDF的 `L10@P0:` 表示工具全局行号10及零基页号0。摘录保持全局行号严格递增、所选行连续，同来源格式一致且页号非递减；疑似编号格式异常产生错误。PDF输出附 `pdf_page_numbering="zero_based"` 和 `pdf_page_spans`，单页项包含 `page_index` 及半开 `line_interval`。

跨页标记 `L55@P0-1:` 将这一行的页范围保存为 `page_interval=[0,2]`，对应零基第0至1页；选中跨页行时另附 `pdf_page_interval_convention="zero_based_half_open"`。同范围的连续行可合为一个行区间，正文各保留一次。跨页范围的末页须大于起页，前后行的页范围起点和终点分别非递减；单页选择继续沿用原字段结构。页范围表示工具对该行的标记，行内文字在各页的具体分布由原版面核实。多栏报纸的标题、作者和文章归属也通过截图核对，截图失败时保留未知。

### 检查网页工具返回的来源边界

页面来源头支持两种已观察到的引用标记：原有特殊字符引用，以及 `【turn数字类型数字】`；已支持的类型为 `view`、`search`、`news`、`reddit`、`youtube`、`academia`。两类格式共用标题、URL、分隔符和原字符区间检查，分页及摘录直接沿用该结果。方括号工具引用限定在来源引用行开头，普通的 `【0†链接文字†域名】` 继续作为正文保留。旧失败返回可交给当前入口重解析，另存检查结果并引用原记录。搜索参数中的 `recency` 原样留存，材料的实际发表日期继续依据原页核对。

已将页面打开调用登记为 `search-run` 后，可用 `prepare-web-evidence` 从同一四字段封装生成证据草稿：

```bash
uv run fund-research --data-dir data/forward/ledger prepare-web-evidence data/page-capture.json \
  --search-run-id PAGE_RUN_ID --source-index 0 --start-line 10 --end-line 20 --fund 003096
```

来源序号属于页面返回，行区间包含起点、不含终点。输出包含 `evidence` 草稿、原摘录及来源映射；保存完整输出后，将审阅过的 `evidence` 对象交给现有 `evidence` 命令登记。入口复核登记调用的原串、参数、时间、状态和结果，重复来源继续保留。发布时间和基金关联由调用者核实；工具明确声明的 `rewritten_summary` 及原URL随来源字段登记，摘录范围和哈希保存在完整输出。该入口不证明网页全文、来源真实性或语义归属。

需要检查已登记证据的页面表示声明时，运行 `uv run fund-research --data-dir DATA_DIR audit-evidence-sources`；可重复使用 `--evidence-id ID` 限定证据。它复用已保存调用的原串和结果序号，比较工具声明与证据记录，返回 `match`、`mismatch` 或 `unverifiable` 及原因。双方均无声明时的 `match` 表示声明一致；缺原串、非页面调用或来源边界无法重建时报告 `unverifiable`。该入口只读，不认证原文真实性，也不修订记录。

完整四字段调用封装可直接用 `read-web-source` 分段阅读某个来源，避免整批显示截断：

```bash
uv run fund-research read-web-source data/capture.json --source-index 0 --max-characters 2000
uv run fund-research read-web-source data/capture.json --source-index 0 --start-character 2000 --max-characters 2000
```

按返回的 `next_start_character` 继续，直到它为 `null`；然后查看下一个来源。偏移为来源内Python Unicode字符索引，半开区间，不是UTF-8字节或网页行号。默认每页2000、最多4000字符；内容逐字符保留标题、引用、CRLF和正文，不另拆网站结构。输出包含原串、来源和本页哈希及全局／局部区间，重复来源和无URL错误块也可读。空搜索没有可选来源，越界或未知格式报错。

`entire_returned_source_in_this_page` 只表示本页包含整个已返回来源块；最后一页并不自动获得该标志。读完全部页也只覆盖工具实际返回的片段，不认证网页全文、作者或人工审阅完成；相应两个验证标志始终为false。审阅范围、选择及标签仍由Codex另记。Python入口为 `web_capture.read_web_source`；它与CLI均不联网、不写文件或账本。

`uv run fund-research inspect-web-response data/search.json` 接收含 `raw_response` 的 JSON，也可直接读取保存过的单条检索记录。可选 `results` 会与原串中有 URL 的来源标题逐项比较；重复保留，不检查摘要。检查成功输出 `sources` 的原字符串字符区间 `[start, end)`、各块哈希及 `results_audit`。清单不匹配时正常输出 `matches=false` 和差异位置；这些位置可能包含漏项导致的后续错位，不等于缺失条数。没有提供清单时 `results_audit=null`。

审阅长返回前，可将草稿交给此命令，先查看不含正文的来源清单，避免整份草稿中的`raw_response`和长摘要占满显示窗口：

```bash
uv run fund-research inspect-web-response data/search-draft.json > data/source-inspection.json
```

`source_count`包含无URL错误来源块，但不包含单列的`tool_notices`；传入草稿含`results`时，`results_audit.expected_url_header_count`给出有URL来源数。数量从完整JSON读取，不从终端可见行数估计。来源清单用于定位，选样仍需读取相应原始片段；若分批阅读，记录已审阅的`source_index`范围。只看前一段不能据此声称整批无合格候选。已有`prepare-web-capture`报告也包含相同`inspection`，无需重复解析或重新搜索。此步骤用于冻结前核对审阅结论，旧记录发现差异仍另存更正。

入口只支持本项目已观察到的 Codex 网页工具文本格式。它识别工具引用与来源头，支持多行标题，保留缺 URL 的错误块；不把正文长横线直接当来源分界。多个可能边界、未知格式、坏 URL 或超过1 MiB会非零退出，保留原文件人工核对。字符区间不是字节偏移，输入换行和 Unicode 均原样参与哈希。

来源头若明确写为 `URL ; rewritten summary of 原URL`，检查器将第一个URL用于来源清单，并单列 `source_representation={"kind":"rewritten_summary","original_url":"…"}`。分页及编号摘录也携带这一字段，原头部和哈希完整保留。该标记表示工具声明的重写摘要，原站措辞与日期仍需核验。原始空白或未知带空白附注会报错，正常分号路径及百分号编码继续支持。复解析旧失败或错误URL清单时另存新结果，原记录保持原样。

已保存页面只有工具链接编号时，可以复用原来源 `ref_id` 和实际链接 `id` 调用网页工具的 `click`。先保存选定引用与本阶段预算，随后从实际返回记录目标URL和表示类型。工具引用失效时保留失败；HTTP补读使用实际返回的明确URL，并分别保存获取时间、原字节及原站可读性。

正文末尾横线可能与工具80横线分隔符相连。没有独立80横线边界时，检查器只接受后接来源头的唯一相连候选，将末80横线解释为分隔符，其余横线保留在正文。`joined_separators`列出此解释、正文横线数和原串区间；这是已观察工具格式的解释，不是任意网页分隔规则。原有独立边界优先，正文长横线不会普遍成为边界，多候选仍拒绝。重解析旧失败返回只产生新的本地检查结果，不自动更正账本或登记新搜索。

返回开头已观察到的两行robots提示及其80个横线分隔符可以单独识别。`tool_notices`保留提示原文、声明域名、提示及分隔符的字符区间、提示哈希；后续来源区间仍指向完整原串。它只描述工具返回，不认证原站政策。正文中的同文不移除，未知提示边界报错。旧清单曾把提示合入首标题时，重新检查会报告标题差异，原账本不变；不能将这次本地重新解析登记成新搜索。

正文中已观察到的完整 ASCII 数字引用标记单列为 `body_numeric_citations`，包含所属 `source_index`、原样 `numeric_text` 与字符区间。来源引用同一行摘要中的数字标记额外记录 `placement="source_citation_line"`；后续正文保持原字段。重复标记及原字符区间全部保留，数字所指文号或事实由调用者核验。标题、行首、嵌套、残缺及其他未知格式继续进入边界或格式错误路径。

字母开头、字母数字组成并用短横线分段的完整行内编号（例如 `TR2025SH1000042-2`），会单列为可选的 `inline_identifier_citations`。该格式可出现在来源引用行附带的搜索片段，也可出现在后续正文；`placement` 分别为 `source_citation_line` 或 `body`。同时保存 `source_index`、原样 `identifier_text` 和字符区间，保留重复，不增加来源数，也不认证编号对应的文档身份。标题、嵌套、独立行（含缩进）及其他未支持格式仍拒绝。没有该类编号时不增加此字段，原数字诊断保持不变。

已观察到的汉字行内引用标签（例如 `消息面`、含CPI及百分数的财经标题）以 `inline_text_citations` 单列，包含原样 `label_text`、所属来源、位置及原串字符区间。支持1—128字符、至少一个基本汉字，可混用ASCII字母、数字、空格、小数点和百分号；位置限制沿用上述行内编号。标签作为原正文保留，来源计数沿用独立来源头。标题、嵌套、行首、残缺及字符集以外的格式进入明确的格式错误路径。

行首栏目引用与缺失格式的来源头可能歧义。审阅原串后，Codex可显式提供 `body_text_citation_offsets`，将指定位置解释为正文栏目；偏移单位为完整原串的Python Unicode字符，指向引用标记起点。该解释单独记录依据和时间，原封装及初次错误继续保留。三个CLI命令 `inspect-web-response`、`prepare-web-capture`、`read-web-source` 使用可重复的 `--body-text-offset`；Python检查、转换、分页和摘录函数接收同名列表参数。

入口检查整数、唯一位置、完整已知标签、同行后续文字及来源边界，分隔符、带尾空格或空行的URL标题、来源元数据冲突仍产生错误。`source_interpretation` 保存偏移及 `caller_declared_body_text_citations` 身份，来源计数随此解释成立。此模式输出完整报告，`--request-only` 要求改为保留完整报告；后续分页使用相同偏移。原始调用参数和返回字符串保持原样。

该命令不联网、不登记、不改写历史清单，也不自动生成调用时间、结果状态或证据。结构及清单匹配仍不证明全文可读、工具实际执行、全网召回或历史可用性。旧记录发现漏项时另存带原记录ID和原文区间的关联清单；不要重新登记成一次搜索或覆盖旧文件。实际工具结果转存失败时，按[转存恢复说明](../.agents/skills/fund-research/references/capture-transfer.md)恢复同一次返回或保留缺口，不重搜后冒充原调用。

登记方法时传入项目 Skill、相关研究代码或提示词文件。模型训练产物应把生成的 `.joblib.json` 清单也登记，清单记录模型哈希；正式预测用账本返回的 `method_id`，模型产物自己的 ID 作为方法内容保留。账本保存完整文本，不只保存会变化的路径。

预测 JSON 必须给出基金、基准与目标净值日期、信息截止 `information_cutoff`、提交截止 `deadline`、上涨概率、方法 ID、证据 ID、输入 CSV 的 SHA-256 和依据。涨跌幅估计可选；涨幅采用小数，例如 0.01 表示 1%。Schema 给出完整字段。前向预测只接受登记日之后的目标日期，输入、证据及方法必须在信息截止前取得或登记；`deadline` 用于区分准时和迟到。

实际使用账本舆情特征时，在预测 JSON 的 `sentiment_snapshot_ids` 列出对应快照，并在 `evidence_ids` 包含这些快照的证据。程序检查基金、基准日期、内容哈希及时间关系；后续标注修订不会改写已引用版本。截止后执行确定性的聚合可以接受，但聚合使用的证据、标注和方法必须在截止前已经存在。没有使用快照的预测保持空列表；这不证明未披露的输入不存在。

`model-predict` 返回本次实际读取净值字节的 `data_snapshot_sha256`，并在各基金结果中列出实际使用的 `sentiment_snapshot_ids`、`evidence_ids`。据此准备正式预测时，还需指定目标日期、账本方法 ID、截止时间和依据；推理结果本身不会自动登记。模型自己的 `method_id` 仍不是账本方法 ID。

基准日期是目标前一个适用估值日，可以尚未公布；日期需由 Codex 根据基金资料确定，当前程序不会把 A 股日历套给所有基金。程序拒绝已知存在中间净值日期的记录，但不能仅从缺少某日数据推断那天不是估值日。取数结果的 `observed_at` 只是本次采集时间，不能证明历史某刻已可用。

同一方法、基金、目标日期、运行模式只登记一次；相同请求返回旧记录，改变概率等字段会报错。方法改进登记新方法后进入独立比较，不覆盖旧预测。历史演练用 `mode="replay"`，评分始终与真实前向记录分开。

频率入口 `register_forward_method` 与 `issue_frequency` 共用方法定义。每次追加预测前，入口核对登记内容哈希，以及当前磁盘上的 `frequency.py`、`experiment.py`、`ledger.py`、`forward.py` 和协议文本。源码变化后须在新预测的信息截止前登记新方法；部分批次恢复还要求快照字节、信息截止和提交截止与已保存记录一致。完整批次通过原日期和协议检查后返回原预测，保留原方法、概率和身份。该校验描述磁盘文件的一致性；实际执行时间及进程证据由运行子会话保存。

## 直接计算近期上涨频率

研究结果仍支持保留频率基线时，可直接运行以下只读命令，无需训练价格模型：

```bash
uv run fund-research frequency-predict data/nav.csv --lookback-dates 252
```

输入仍须包含 `fund_code,nav_date,unit_nav,observed_at,source`。基金集合来自这个文件，不会写入监控配置。所有基金须有相同最新净值日期，所选窗口内每个目标日期须覆盖全部基金且收益起点一致；窗口不足或日期错位直接报错，不缩短窗口或忽略缺失基金。可显式传带时区的 `--information-cutoff`，默认当前时间；所有获取时间必须不晚于截止。事后下载的历史资料不能回填获取时间以冒充当时可用。

默认取目标日期严格早于共同最新净值日期的最近252日，沿用历史日更研究的五行特征预热、下一条已记录净值涨跌标签和按目标日期等权统计。零收益算不涨；最新基础日已经实现的涨跌也不进入窗口，以保持原研究口径。输出给每只基金相同的合并上涨频率，另存窗口日期、样本数、上涨标签数和代码／输入哈希。单一类别窗口允许返回0或1，这只是样本经验频率，不表示未来确定性。

该命令不读取舆情、不登记预测、不生成模型、不启用日程。`calculation_id`标识算法与参数，不是账本`method_id`；正式预测仍需先登记方法，再明确目标估值日、截止和依据。获取时间校验不认证历史公布版本或估值日历完整性，历史输入上的计算也不构成真实前向成绩。

### 当前基金队列的档案频率对照

[当前队列协议](../config/current-cohort-prior.toml)固定三基金、原净值快照、日期准备清单、252日窗口及评价区间。实际运行子会话先在新的运行目录保存 `run-freeze.json`，其 `files` 为协议、准备清单、行情、执行源码和锁文件的相对路径到SHA256映射。`method_id` 是调用者保存的本地研究清单身份，正式方法登记状态单独表示。冻结完成后执行：

```bash
.venv/bin/python autoresearch/classic-261028-2237/run_current_frequency_research.py \
  --data-dir data/forward/validations/current-cohort-prior-20261113/run \
  --protocol config/current-cohort-prior.toml
```

适配器先按评价上界裁剪净值，再构造共同案例，并核对冻结的完整目标日期列表。每个基准日分别调用现有合并及单基金频率函数，要求训练日期逐项相同；训练标签的目标日期严格早于基准日。结果包含合并频率、逐基金频率和固定0.5的整体及逐基金分数，以及逐基金相对合并的日期块比较。目标日期少于现有区间入口要求时，区间状态为 `insufficient_target_dates`。

运行沿用独占结果、FileLock和120秒计算预算，结果与失败分别保存在该目录。真实获取时间及冻结的分析截止保留，历史发布时间采用显式 `archive_assumption`。本轮评价覆盖4月8日至9月30日，10月起保留给后续研究；11月4日的正式预测结果已知，保留期整体的独立性仍待证。评分对象为原始单位净值方向，正式预测与账户继续通过前向入口管理。

## 结果与研究反馈

实际单位净值公布后取得新 CSV，再运行 `settle`。未取得两个日期的净值时保持 pending；相同结果不重复写入，更正通过 `previous_outcome_id` 关联旧结果。分红、拆分等事件须查证后用 `--event NAME --events-checked` 标注。默认重新结算保留已有事件信息；显式 `--events-checked` 且不传事件表示已核实无事件。

评分采用原始单位净值变化，零涨幅算不涨。Brier、方向准确率和可选收益率 MAE 使用 sklearn，按目标日期等权。报告分别列出准时、迟到、历史回放与方法，统计事件标记和未检查数量。`settlement_coverage` 只表示已登记预测中有多少得到结果；未提供计划 N 时，预测覆盖率保持 null。多方法分别计算覆盖率，不把不同方法的预测叠加。

`forecast-report` 用于复盘这些已登记预测，与读取实验开发折的 `case-report` 分开。报告的 `score` 直接复用上面的评分；可选 `--expected-count N` 含义相同。`cases` 按目标日期排列，每项保留完整 `forecast`（含当时依据、方法、证据和舆情快照引用）、`latest_outcome` 及逐例方向对错、平方误差和可选收益率绝对误差。`group` 区分方法、前向准时、前向迟到和历史回放，不跨组汇总准确率。

未结算的 `feedback_status` 为 `pending`，实际标签和误差为 `null`；从未提交结算时 `latest_outcome=null`，已提交但净值缺失时保留 pending 结算记录。零收益计为不涨，概率0.5按上涨判断。净值更正后，新报告引用最新追加结果及其 `previous_outcome_id`；旧预测和旧结算不改写，需要保留某次复盘时将输出另存新文件。逐例误差没有日期权重，不能将全部案例简单平均替代 `score`。原始依据供 Codex 比较成功与失败时阅读，不是自动生成的因果解释；报告本身不拟合、调整方法或晋升模型。

比较两个方法时，将 `forecast-report` 输出保存为新文件，再调用 `compare-forecasts`。默认 `--alignment strict` 选择 `forward_on_time`；可用 `--group forward_late` 或 `--group replay` 显式选择其他分组。严格模式配对相同基金和目标日、均已结算且基准日、信息截止、提交截止及两日净值完全一致的记录。`pairs` 保留双方预测／结算 ID，`excluded` 列出仅一方预测、未结算、日期／截止不一致及净值更正未同步等原因；不会悄悄缩小样本后声称全部预测有改善。

每个配对案例同时列出双方原始理由、证据及舆情快照 ID，以及根据实际净值和概率重新计算的方向对错、各自 Brier 与逐例改善量。改善量为参照 Brier 减候选 Brier，正值表示该案例中候选概率误差更小；0.5 预测按上涨判断，零收益按未上涨判断。逐例材料用于复盘正负案例，整体比较仍按目标日期等权，理由本身不能证明信号产生了差异。

显式 `--alignment same_deadline` 用于复盘两种方法在共同提交截止下的实际运行效果，适用于 `forward_on_time`。它要求共同基金／目标日／基准日、提交截止、声明行情快照SHA256及结算净值；双方信息截止分别保留。原始报告中的时间、快照和净值字段参与核对，输入文件的真实性依据其原采集与登记记录。

```bash
uv run fund-research compare-forecasts data/forecast-report.json \
  --candidate-method CANDIDATE_ID --reference-method REFERENCE_ID \
  --alignment same_deadline
```

输出 `alignment` 和 `comparison_scope` 标明口径。每对案例同时保存 `candidate/reference_information_cutoff`、`candidate/reference_issued_at`、双方声明快照哈希，以及候选减参照的两项秒差。公共 `information_cutoff` 只在双方一致时填写，其余为 `null`。两种模式均校验信息截止早于或等于实际登记时间。运行模式的分数包含资料、信息时点与方法的共同影响，具体因果贡献需另行研究；原严格模式的比较结果继续单独保存。

`point_estimates.direction_accuracy_gain` 为候选减参照的方向准确率，`brier_improvement` 为参照减候选的 Brier 分数，正数均表示候选较好。两项先在每个共同目标日期内平均，再对日期等权。少量案例也可输出描述性差值；没有可比案例时返回 `no_comparable_cases`、空列表和 `point_estimates=null`，不填零。选择数量只是此报告中对应组的记录数，不是计划预测覆盖率。入口复用原比较函数，不计算显著性或区间，不自动选择方法；共同样本上的改善也不能消除选择性出预测的偏差。输出 `source_sha256` 绑定本次读取的报告字节，原报告和账本不改写。

需要核对双方都缺失的位置时，加 `--expected-panel PANEL.json`。该文件为非空JSON列表，每行声明 `fund_code`、`base_nav_date`、`target_nav_date` 和带时区的 `deadline`，例如：

```json
[
  {"fund_code":"003096","base_nav_date":"2025-01-06","target_nav_date":"2025-01-07","deadline":"2025-01-06T20:45:00+08:00"},
  {"fund_code":"022653","base_nav_date":"2025-01-06","target_nav_date":"2025-01-07","deadline":"2025-01-06T20:45:00+08:00"}
]
```

比较范围固定为声明面板；`outside_expected_panel`保存范围之外的原预测身份。所选分组中双方均缺失的案例记为 `both_missing`，单侧缺失和待结算继续分别报告。双方一致但偏离清单的基准日或截止时间也会排除。`selected_candidate/reference_count`在此模式下计所选分组与面板交集。

`panel_coverage`给出声明案例数、目标日期数、可配对案例比例及完整日期比例，并列出每日期望与实际配对数量。该日所有声明基金均成功配对时才算完整日期；`complete_date_comparison`使用这些日期重算同一评分。顶层分数继续描述全部配对案例，两者各自保存案例数与日期数，空集合分数为 `null`。面板中未来日期及所选分组缺失仍体现在分母，实际应运行日期和逾期状态由计划另行审计。

CLI用 `expected_panel_source_sha256`绑定清单原字节。`panel_provenance`明确这是一份调用者声明清单，其事前登记和日历仍待核验。现阶段方法采用规则仍为 `not_configured`；清单覆盖结果为后续前向评审提供分母，计划登记时点、方法来源和采用资格分别核验。

### 事前登记方法评估计划

`evaluation-plan`把未来评估范围和数值门槛追加到同一账本的 `evaluation_plans.jsonl`。先登记候选、参照及所需标注／特征方法，再按Schema准备计划：

```bash
uv run fund-research schema evaluation-plan
uv run fund-research --data-dir data/forward/ledger evaluation-plan data/forward/review-plan.json
uv run fund-research --data-dir data/forward/ledger evaluation-review PLAN_ID
```

请求包含名称、假设、`candidate_method_id`、`reference_method_id`、`starts_at`、`expected_panel`、`alignment`及正数 `minimum_brier_improvement`。`dependency_method_ids`列出预测将使用的标注和特征方法；纯行情方法可保留空列表。目标固定为官方单位净值涨跌，主指标为日期等权Brier。门槛由具体研究方案在评估开始前确定，取值范围为(0,1]；比较使用“改善值大于或等于门槛”。

登记使用账本真实时钟，并在同一锁内完成最后时间检查和追加。开始时间须晚于登记，所有提交截止须晚于开始，目标须晚于上海登记日期。上海时间的截止日期须位于基准日至目标日前一日；具体开放日由运行配置另行核验。任一计划基金目标已有预测时，新登记会报错。相同请求重试返回第一次记录；开始和截止统一为UTC，基金日期及依赖方法排序后计算内容身份。计划修订产生新身份，并重新接受事前检查。

`evaluation-review`持同一锁读取计划、方法、证据、预测及最新结算。它重算方法身份，核对实际依赖是否已列入计划、预测开始时间、证据截止、归档行情哈希及可用日期，并复用已有舆情快照检查，将生成／登记上限绑定到预测登记时刻。结算修订链、获取时间与登记时间同时核对。报告保存依赖账本字节哈希、逐例预测和结算身份、事件检查状态，以及所有重叠基金日期的计划。

评审状态如下：

| 状态 | 含义 |
| --- | --- |
| `not_started` | 当前时间早于计划开始 |
| `incomplete` | 声明面板中仍有缺失、迟到、待结算或无法对齐的案例 |
| `meets_declared_rule` | 完整准时面板的日期等权Brier改善达到预定门槛 |
| `rule_not_met` | 完整准时面板的改善低于预定门槛 |

来源一致性或时间校验失败时，命令报错。规则状态是当前最新结算的投影；更正可以改变新评审，旧报告由调用者另存。`audit_scope=local_ledger_consistency`说明核验范围，原站真实性、方法实际执行和稳定改善继续依赖独立证据。`automatic_adoption=false`，评审输出供Codex决定后续研究。当前账户、订单、日程和全局自动采用配置沿用各自入口。

研究入口支持价格特征和额外数值舆情特征：

```bash
uv run fund-research experiment data/nav.csv \
  --hypothesis '检验恐慌传播量与价格反应的条件关系' \
  --sentiment data/features.csv \
  --model-output data/models/candidate.joblib
```

舆情 CSV 每行是一个基金/基准日期汇总，必需列为 `fund_code,base_nav_date,observed_at,cutoff_at`，其余列是数值特征。`observed_at` 取参与该行计算的材料中最晚获取时间，必须不晚于截止时间；截止日期必须早于目标日期。Codex 可以提出新的指标，用 pandas 等现成计算能力生成特征；不要求预先确定正向或反向符号。缺失舆情由仅在训练资料拟合的 sklearn imputer 处理。

实验按日期做时间切分并清除跨界标签，先在开发区间选候选，再评估末尾测试区间；比较历史上涨频率与行情模型。模型只用开发集拟合，推理输入须晚于其训练标签区间，且最新日期必须有完整价格特征。推理不重新训练，也不自动采用候选。模型仅加载本项目生成、目录可信且通过清单哈希核对的 joblib 文件；清单不能认证外来文件。

成功与失败实验均保存在账本，附输入和代码哈希、版本、参数、切分、指标与耗时。相同基金/目标日期的测试记录再次出现时标为 `development_reuse`，不能作为新的未见测试证据。每次候选数量与计算预算来自配置；预算在每折前后检查，不会硬中断正在执行的 `fit`。

## 已验证与待积累

恢复研究或检查旧假设时，可先读取实验索引：

```sh
uv run fund-research --data-dir data/research/ledger experiment-report > /tmp/fund-experiments.json
uv run fund-research --data-dir data/research/ledger experiment-report --experiment-id EXPERIMENT_ID
```

可重复传入`--experiment-id`，保留账本顺序，未知或重复ID报错。报告按原字段展示假设、评估范围、指标、失败信息和已有决定；逐例预测、原协议等未展开字段列在`detail_fields`中，需继续查原实验。输入指纹覆盖全部传入实验和方法记录，不只覆盖所选ID；没有写入、训练或评分。

`recorded_decisions`为空表示相关字段未记录，不代表候选已经拒绝；`auto_adoption=false`单独放在`controls`。方法ID未找到时保留`not_found`，不猜测模型产物ID与账本方法的关系。原评估状态只是历史声明，不会因再次查看变成独立验证。不同任务或样本的指标不可直接排名，分类准确率不是基金预测准确率。索引只覆盖所读账本，不扫描研究目录里尚未登记的失败文件。

本地离线测试使用合成行情，覆盖完整 CLI 交接、未来信息拒绝、结果更正、重复请求、时间切分、训练和推理。另用示例基金 `000001` 验证 AKShare 接口，可获取 6032 条记录，末尾净值日期为 2026-10-28；该示例未写入基金配置，未用于实际前向预测。

已有首个前向目标日的结算，见[研究记录](research.md#首个前向日期结算2026-11-04)；单日结果不足以判断方法效果，自动晋升规则未配置。模拟账户和运行方法见下文。

## 比较稀疏风险信号

`fund_research.risk_replay.evaluate_risk_window(history, signals)` 是归档研究函数，没有新增CLI。`history` 使用现有规范净值表，保留实际 `observed_at`；`signals` 为非空列表，每项仅含 `source_date`、`base_date`、`risk_share`。两日期采用 `YYYY-MM-DD`，基准日为来源次自然日，风险比例为0至1或 `None`。比例来自调用前已审阅的材料；0表示所选材料没有命中，不能解释为市场没有风险。缺失不填零，全部缺失时在读取净值前拒绝评分。

入口限制净值和基准日期早于2026年，每个基准日调用原252日频率计算，训练目标严格早于该基准日，不缩短窗口或删去缺失基金。目标是下一条共同净值记录，不能由此认证日历连续。六组固定概率包括频率、加减 `0.1 × risk_share`、恒定加减0.1和恒定0.5；四种修正均裁剪至 `[0.01, 0.99]`，极端频率下裁剪本身也可能改变零信号的概率。

结果分别保存共同有信号日期的六组分数、逐日分数、完整窗口的两个参照，以及信号日期数、不同信号值和实际改变概率的日期数。缺失日的风险概率保留为JSON null。训练窗口和逐例预测均可核对；四基金共用一天文本不是四次独立舆情验证。函数不认证文本语义或历史版本，不导出模型、不登记正式预测，也不采用候选。真实执行前须另存协议与输入哈希，由Terra子会话运行；实际计算时间不能回填为历史信息截止。

## 开发比较与不确定性

测试结果查看后，继续开发时使用 `--evaluation-mode development_only`。该模式保持原有开发/测试边界，使用开发折选择并训练模型，不计算测试预测或指标。完整输入仍参与日期边界、特征构造与哈希，不能把该模式说成从未读取原始测试数据。

```bash
uv run fund-research experiment data/nav.csv \
  --hypothesis '检验非线性模型和技术指标的开发区间表现' \
  --candidate-set extended --evaluation-mode development_only \
  --min-train-dates 252 --model-output data/models/extended-development.joblib
```

`default` 保留行情 LogisticRegression，以及有舆情输入时的行情加舆情候选。`extended` 比较行情 LogisticRegression、行情 HistGradientBoostingClassifier、加入 `ta` RSI/PPO/Bollinger 指标的同类树模型；此组不使用舆情输入，并在结果中标注。技术指标只使用净值序列，预热缺值由各训练折内拟合的 imputer 处理，不改变三个候选的比较日期。树参数固定且关闭内部随机早停。若开发 Brier 没有优于频率基线，结果建议保留基线；模型文件仍作为候选实验产物保存，不代表采用。

已有冻结结果可以运行 `compare RESULT.json`。输入可为原始实验结果，或 CLI 保存的 `{"result": ...}` 包装；该命令复用 `arch.bootstrap.StationaryBootstrap`，按目标日期整体配对采样，返回相对基线的方向准确率差和 Brier 改善区间。正值表示模型更好。默认平均块长 20 个观察日期、2,000 次重采样、种子 0、95% percentile 区间；可用 `--block-size`、`--reps`、`--seed` 修改。至少需要 `max(20, 2 × block_size)` 个目标日期，该接收条件不保证统计充分性。区间不修正数据可见性、测试集复用或候选选择带来的偏差，也不用于自动晋升。

## 核验净值跳变与基金事件

`fetch-events` 直接复用 requests 取得天天基金的事件页，不经过 AKShare 会同时下载最新净值的事件选项。每次只请求指定基金一次，不自动重试或跟随重定向；响应上限 1 MiB，连接/读取超时为 10/20 秒，并在收取数据时检查 45 秒预算。该预算不能硬中断正在阻塞的读取。输出目录保存 HTML 和 `source-manifest.json`；HTTP、内容类型、超限或网络失败时，保留已收取字节、错误与哈希，命令返回非零。下载成功仍需解析核验。

```bash
uv run fund-research fetch-events --fund-code 161725 \
  --destination data/events-161725
uv run fund-research audit-nav data/nav.csv \
  --event-directory data/events-161725 \
  --start-date 2015-01-01 --end-date 2025-12-31 \
  --destination data/nav-event-audit
```

净值文件中的每只基金都应有覆盖该区间的来源；多目录可重复传 `--event-directory`。审计核对下载状态、同一批字节的哈希、基金代码和事件表头。分红按表头与原文确认“每份”或“每 10 份”，折算保留 `1:x` 原始比例；不会按表格顺序猜类型。只有正确表内明确的“暂无”才表示该来源无事件，日期窗口内无记录不等于源页无事件。

新目录保存 `events.json` 和 `audit.json`。报告列事件日、相邻观察净值、原始变化、未匹配事件的大幅变化、日历待核实项，以及当前五日行情特征的影响窗口。只有事件日精确匹配净值记录时，窗口才取该行及之后四个观察行；这不是交易日日历，也不覆盖 RSI/EMA 等其他技术特征的全部影响。未匹配事件不据此补日或定位精确影响起点。

事件页是当前取得的历史归档，可能包含当前摘要；程序只解析指定日期的事件，不提取页面中的行情。源表并非基金管理人的原始公告，折算比例可能仅展示四位小数。审计只提供核验线索，不复权、不删除样本、不重算旧成绩。若需要改变目标或处理事件后的价格特征，应另存研究协议和方法版本。

## 检查消息与基金的关系

`fund-risk-coverage` 只读一份人工审阅JSON，查看同一批消息分别与哪些基金有关。它复用原文案例和逐段语境结构，保留原整条广义风险标签，再单独汇总每个讨论对象的风险标签。

```bash
.venv/bin/fund-research schema fund-risk
.venv/bin/fund-research fund-risk-coverage path/to/reviewed-relations.json
```

输入顶层为 `review_ref`、`fund_codes`、`messages`。每条消息含 `case`（`case_id/text/label/source_date`）、`source_ref` 和 `relations`。每个请求基金必须恰好有一条关系，未知也显式填写，不能通过遗漏使分母变小。不同ID的重复文本保留；同ID冲突拒绝。

关系分为 `product`、`tracked_index`、`disclosed_holding`、`sector_scope`、`general_market`、`unrelated`、`unresolved`。前四类须有 `basis_refs`、`rationale` 和包含逐字 `quote`、明确 `target` 的 `contexts`。基金代码标签可支持产品关联，但不能独自证明同文风险语句以该基金为对象；披露持仓关系保留报告期，不能当作消息当日的持仓认证。

`sector_scope` 表示证券行业观点与已核对的基金或指数行业范围有关，例如白酒股观点与白酒行业指数。它与某个证券已在披露持仓中是不同关系，不能推出当前持仓或组合权重。实物商品价格、企业经营和证券价格仍分别判断；笼统的股票投资范围不能据此关联所有个股。程序只要求依据引用和原句存在，是否有该行业关系由审阅者核实。

`risk_label` 是对该对象的 `present/absent/unresolved`，与原 `case.label` 分开。后三类关系必须为 `unresolved`；原市场风险判断仍保留在原标签中。`absent` 只表示选定语境没有定义内的风险表达，不代表看涨、投资安全或零损失。

报告的 `by_fund` 显示关系及标签覆盖，`by_fund_source_date` 按声明来源日期汇总。比例分母只含前四类关系中标签明确的消息；没有合格消息或日期未知时为 `null`，不会填零。已知关系但风险未知仍单独计数。原始与标准化输入分别用 `source_sha256`、`input_sha256` 绑定，标准化输入会补齐省略的可选空字段。

输出固定为 `semantic_review_only`，`forecast_feature_ready=false`。程序核对结构和引文存在，不认证实体关系、依据引用、历史版本、日期真实性或预测期限；没有取得这些依据前，不能直接作为历史回测或前向特征。实际材料读取及交接由Terra／medium子会话执行，开发主会话使用合成测试。当前研究方案见[逐基金关系协议](../config/fund-risk-relations.toml)。

## 检查分红登记至发放区间

`inspect-event-lifecycles` 只读取 `fetch-events` 已保存的来源目录，查找与指定窗口相交的分红区间。它不取新行情，不登记事件或推进账户；真实原件检查由Terra／medium子会话执行。

```bash
uv run fund-research inspect-event-lifecycles \
  --event-directory data/events-161725 \
  --start-date 2025-01-01 --end-date 2025-01-10
```

可重复传入目录，重复来源和原表重复行均保留。分红按闭区间 `[权益登记日, 分红发放日]` 与查询窗口重叠筛选，因而能保留除息日早于窗口、尚待发放的记录；拆分仍只按折算日筛选。`milestones_in_window` 列出窗口内的登记、除息或发放节点，区间相交但节点均在窗口外时为空列表，不表示无事件。表统计中的 `excluded_before/after` 分别按整个生命周期结束／开始计算。

此模式核验源表全部分红行的日期，要求 `登记日 <= 除息日 <= 发放日`；日期未知或倒置时整体拒绝，不默默排除窗外坏行。它复用原字节哈希、基金身份、表头和明确空占位检查；空表、窗内无事件和下载失败分别处理。输出带 `fund-research-event-lifecycles` 格式，不能传入旧 `audit-nav`。Python入口为 `parse_event_page(..., window_basis="lifecycle_overlap")`；缺省 `event_date` 仍沿用旧事件日协议及输出格式。

这是第三方表格的发现线索，仍需核验管理人公告、份额类别及权益规则。金额继续保留原文和原基数，浮点数不能直接作为精确结算依据。来源覆盖不证明事件清单完整，也不证明历史版本或渠道实际到账。

## 在看板查看预测验证

前向流程生成的报告新增 `prediction_scores`，直接保存同一账本 `Ledger.score()` 的结果及方法名称。看板按方法及准时前向、迟到前向、历史回放分开展示已验证日期数、已验证／待验证预测数、涨跌准确率和Brier。评分按目标日期等权；同日三只基金是三个案例、一个日期，不能作为三个独立日期。概率误差越低越好，但不同日期覆盖的方法不能仅凭此表排名，也不能将方向成绩当作扣费后的账户收益。

评分使用账本最新结算；尚无结算时显示“待验证”，不会填零。事件尚未检查或带事件标记时保留提示。旧报告没有评分字段时只说明尚未附带，不在浏览器从明细重新评分。报告超过24小时未更新会提示结果截至原报告时间；这只判断报告时间，不根据自然日推断基金应发布哪个净值日，也不代表定时任务是否启用。

报告顶部单独显示最近一次有记录的预测周期目标净值日、提交截止和报告生成时的应用状态。净值刷新可以更新报告而沿用较早的周期；是否已产生新预测以目标日及预测记录为准。周期缺失、旧报告未提供周期和周期核验异常分别提示，页面不推断日程状态。

网页每30秒重读文件，不取行情、生成预测或恢复日程。后续实际运行生成新报告时才附上评分；验证预览应写独立目录并保留原数据日期，不能为了测试界面改写已有账户报告。

## 比较已知事件的价格特征处理

`event_mask` 在相同样本和时间折上比较原价格模型与遮罩价格模型，继续复用 LogisticRegression。先由原有 `build_features` 固定全部样本，再复制四个价格特征；只将跨越已知过去事件的副本置为缺失。原净值、标签和原候选保持不变。

```bash
uv run fund-research --data-dir data/research/ledger experiment data/nav.csv \
  --hypothesis '检验已知折算事件造成的价格跳变是否干扰短期特征' \
  --candidate-set event_mask --evaluation-mode development_only \
  --event-archive data/business-announcements.json \
  --min-train-dates 252 --include-oof-features
```

公告 JSON 的 `kind` 为 `historical_event_announcements`，包含 `availability_assumption` 和 `events`。时间假设须显式给出 `lag_calendar_days`、`available_hour`、`cutoff_hour` 和 `timezone="Asia/Shanghai"`。每条事件需有六位 `fund_code`、`event_date`、`source_date`、HTTPS `source_url`、`source_role="business_announcement"`、真实且带时区的 `retrieved_at` 和响应 `response_sha256`。公告日期须查原文；不能从 URL 路径推断，也不能把事后结果公告回填为先前已知事件。

对完整基金观察序列中的基准日 `d[i]`，当事件日期落在 `(d[i-k], d[i]]` 且假定可用时刻不晚于该日 cutoff 时，才遮罩相应输入。1/3/5 日收益使用 `k=1/3/5`，5 日波动单独使用 `k=5`；不从已遮罩收益重算波动。重复公告按 OR 合并影响，但全部引用保留。迟到公告只影响后续仍覆盖该事件的窗口。

现有 SimpleImputer 在各训练折内拟合中位数，并设置 `add_indicator=True`。因此该候选同时检验遮罩与缺失指示信号，不能将效果全归于删除异常值。结果保存输入档案、源码与特征元数据哈希、各列遮罩数量及受影响样本引用。该模式只允许 `development_only`，不混入舆情输入；即使原价格候选胜出，整次产物仍为 `archival_research_only`，不能用于 `model-predict`。

## 查看开发验证的成功与失败案例

新实验默认保存各候选的 `oof_predictions`，直接记录原训练流程已经算出的验证概率。每行包含基金、基准与目标日期、实际涨跌、概率、该折频率基线和训练截止；不是训练内预测，也不是新的独立测试。失败实验仍保留已生成的案例，`feedback_status` 与覆盖信息区分完整和部分结果。

```bash
uv run fund-research --data-dir data/research/ledger experiment data/nav.csv \
  --hypothesis '固定方案的开发验证' --evaluation-mode development_only \
  --include-oof-features > data/development-result.json
uv run fund-research case-report data/development-result.json --summary-only
```

`--include-oof-features` 额外保存该候选输入的原始数值特征，缺值写为 `null`；它们位于 imputer/scaler 之前，不是模型系数或特征贡献。`case-report` 只读取结果 JSON，按基金、折、预测方向汇总日期等权指标，同时提供逐例正确性和 Brier 损失；它不重新训练、不选择方法、不写回旧实验。输出记录源文件哈希；省略 `--summary-only` 可查看案例。旧实验若未保存开发逐例预测，命令明确报错，不能从汇总准确率反推案例。

这些分组只用于提出改进假设。开发案例已参与方法选择，不能把某个表现较好的分组当作新验证；部分失败候选的汇总也不能直接与完整候选排名。改进方法后用新的方法记录保存变更，继续遵守原测试使用边界。

需要检查概率是否过于自信时，使用 `probability-report RESULT.json`。它先复用同一开发案例校验，再比较模型、该折频率基线和固定 `p_up=0.5` 的评分，按十个固定概率区间汇总平均预测与实际上涨比例。原始案例在整个候选内按目标日等权；分箱保留这组权重，不能把不同箱内的基金重新按日期放大。空箱仍输出，均值为 `null`；未完成候选保留部分状态，不自动排名。

固定 0.5 参照的 Brier 为 0.25；按当前 `p_up >= 0.5` 的规则，其方向判断是全部上涨，准确率并非恒为 50%。报告也给出相对于 0.5 的概率偏离项和与标签的对齐项，以核对 Brier 的代数关系。这不是 Murphy 校准分解，不拟合校准器、不改写旧预测。输入文件哈希与诊断代码哈希随报告保存；所有观察仍属于开发反馈。

### 对照已保存的概率列

小批研究若保存了`development_predictions`，可以显式比较舆情候选和固定修正的逐例输出：

```sh
uv run fund-research probability-report data/research/cross-source-white-liquor-cases/fit-result.json \
  --compare-column directional --compare-column constant_plus_step \
  --compare-column contrarian --compare-column constant_minus_step
```

该选项使用独立的只读诊断方式，不要求或补造验证折，也不读取标签、收益和`test_predictions`。输入须声明`evaluation_status`为`development_reuse`或`development_only`；每行带`fund_code`、`base_nav_date`、`target_nav_date`，身份组合不能重复。显式列须至少两列、名称不同，不能选身份列、`y_up`或`target_return`，已知值为0到1的有限数值。缺失键或`null`保留缺失，整列不存在视为参数错误。裸结果和账本`result`包装均支持；不传此选项时，原OOF报告行为不变。

报告按列顺序生成两两对照，分别给出共同案例数、目标日期数、单侧缺失及双方缺失数。`exactly_equal_on_common_rows`表示共同位置严格相等，`close_on_common_rows`使用固定绝对容差`1e-12`、相对容差0；无共同概率时两者均为`null`。同时报告差异幅度和0.5阈值方向变化。`covers_all_input_rows`只说明该对覆盖了所给全部行，不认证历史时间段完整；差异均值按原行等权，不是收益评分。

原始状态、档案说明、文件和代码哈希随报告保留。共同案例的输出相同不能证明模型机制相同；输出不同也不证明文本有效。该入口不核验生成过程、训练截止或历史版本，不能替代实验中的时间检查，也不据此自动排名或采用方法。

## 查看实际检索返回范围

```sh
uv run fund-research --data-dir data/research/ledger search-coverage \
  --search-run-id SEARCH_RUN_UUID_1 --search-run-id SEARCH_RUN_UUID_2
uv run fund-research --data-dir data/research/ledger search-coverage \
  --completed-since 2026-11-03T00:00:00+08:00 --as-of 2026-11-03T08:00:00+08:00
```

该入口帮助比较一轮小批检索中实际出现的来源。`runs`按输入账本顺序列出原`query`、`parameters`、调用状态、错误、返回条数及精确URL域名计数；`by_source_host`汇总条目数和涉及调用数。重复URL仍逐条计数，空结果与失败调用仍保留。子域名不自动合并为平台，查询文字也不自动解析成请求平台；可据原参数判断是否需要追加某个平台的单查询。

`--as-of`默认当前UTC；完成和登记时间均不晚于截止才可选入。`--completed-since`按调用完成时间筛选，包含边界，不按开始时间或网页发表时间筛选。可重复传入`--search-run-id`选择实际UUID；空、重复或不存在的显式清单会报错，合法清单仍与时间条件取交集。输入中重复调用ID或损坏记录也会报错，不因本次未选入而忽略。输出保留选择条件、选中ID和全部规范化输入的SHA256，不写账本。

返回URL不证明原页可读，`partial`中的错误页仍可能带URL；`outcome`描述整次调用，不能代替逐页判断。原串存在也不保证结构化结果清单完整，需要时用`inspect-web-response`核对。报告不计算相关讨论、人群覆盖率或情绪；已登记正文与摘录的范围用下面的`evidence-coverage`查看。

## 查看已采集材料的范围

```sh
uv run fund-research --data-dir data/research/ledger evidence-coverage
uv run fund-research --data-dir data/research/ledger evidence-coverage \
  --as-of 2026-11-02T20:00:00+08:00 \
  --observed-since 2026-11-02T00:00:00+08:00 --fund 161725
uv run fund-research --data-dir data/research/ledger evidence-coverage \
  --evidence-id EVIDENCE_ID_1 --evidence-id EVIDENCE_ID_2
```

`--as-of` 默认当前UTC，显式时间必须带时区。只有获取时间与登记时间均不晚于截止的证据可选入；`--observed-since` 限定获取起点，包含边界。这个窗口不是原帖发布时间窗口。`--fund` 只匹配已有 `related_funds` 标签；正文出现代码不会自动入选，缺少标签也不证明无关。

核对某轮小批材料或某次预测所引用的证据时，可重复传入`--evidence-id`。ID必须存在且不能重复；不同ID的重复原文仍保留。显式清单与时间、基金条件取交集，不能绕过截止检查；输出同时保存请求清单与实际选中ID，后者沿用账本顺序。未传该选项时仍查看全部满足原筛选条件的材料。`input_records`和输入哈希仍覆盖整个输入账本，`excluded_records`包含未选ID及其他筛选排除项，不能把它解释为采集失败数。

输出保留全部选入证据ID，按URL的精确host汇总材料层级和来源类型。账号键与来源记录键分别使用host及原始ID；同名账号不合并，跨host不推断身份，空白ID记为缺失。`repeated_source_record_entries` 是已知来源键的额外表示条数，不证明正文相同，也不会删除重复。条数和账号键数量都不是独立投资者人数或全网覆盖率。

`published_at` 未填就计为未知，不从 `source_times` 猜日期。`published_before_observed_since_records` 仅描述已明确发布时间的旧材料；没有采集起点时为null。输入哈希绑定全部规范化Evidence记录及其顺序，区别于原账本文件字节哈希。此命令不采集、不标注、不训练、不改写账本；按需使用，不能将补齐字段设为下一轮广域采集的前置条件。

`source_representation_counts` 按实际选择的证据分别统计 `rewritten_summary` 和 `not_declared`；后者表示来源表示字段未声明。整体及各域名分别计数，重复记录继续保留。`sentiment-report` 的来源覆盖使用相同统计，具体原URL及声明仍可在逐例 provenance 查看。

## 从证据生成舆情特征

先登记实际使用的标注说明；项目提供可修改的[标注起点](../.agents/skills/fund-research/references/annotation.md)。再登记当前聚合代码：

```bash
uv run fund-research method sentiment-annotation \
  --file .agents/skills/fund-research/references/annotation.md \
  --hypothesis '区分材料表达的态度与我们对未来方向的预测'
uv run fund-research method sentiment-aggregation \
  --file src/fund_research/sentiment.py \
  --hypothesis '检验所选表达的负面比例和恐慌程度'
uv run fund-research schema annotation
uv run fund-research schema sentiment
```

Codex 根据 Schema 填写标注 JSON，使用 `annotate data/annotation.json` 登记。输入引用证据、基金和标注方法，包含 `polarity`（−1 至 1）、`panic_level`、`relevance`（后两项 0 至 1）及依据；登记时间由账本产生，不能在输入里指定。相同请求返回已有记录；修订须通过 `supersedes_id` 指向旧标注，旧版保留。

需要保留逐段判断时，可加 `contexts` 列表。每项必须填写逐字出现在绑定证据中的 `quote`，可选 `speaker`、`target`、`horizon`、`condition`、`expression_type`；未知字段留空或填 `null`，不要从基金目标自动补成“明天”。例如原句确为“回本就卖”时，可将 `condition` 写为“回本后”，期限仍未知。字段保存 Codex 的解释，引用存在不认证说话者、语义或成交。登记、聚合和 `sentiment-report` 都核对引用；语境顺序与重复保留，但不增加聚合样本、改变分数或自动转换成特征。旧记录缺少该字段时按空列表读取，不改写原文件。

`polarity` 和 `panic_level` 可以分别显式为 `null`，但至少一项须有数值，两字段都不能省略；`relevance` 仍为必填数值。这样可以保留已明确的情绪维度，而不为未知维度编造中性分数。两项均无法判断时只保存原证据。依据中说明未知原因；作者没有给出次日预测本身不构成情绪未知。

`build-sentiment data/feature-request.json --destination data/features/example` 接受显式 `annotation_ids`、基金、基准净值日期、截止时间和两个方法 ID。导出目录必须不存在；省略 `--destination` 时仍把 CSV 全文和清单保存在 `sentiment_snapshots` 账本。若导出文件失败，命令返回非零和已经保存的快照 ID，可以继续从账本恢复。

默认 `feature_set="basic"`，聚合的数值列是负面表达比例、平均恐慌程度、平均态度、平均相关性；所有显式选入标注等权，不按相关性暗中筛选。重复内容的不同证据记录都参与计算；同一证据只能选一个标注版本。没有标注时报错，不把缺失伪装成情绪为零。来源域名、不同查询字符串和纳入条数单独作为诊断，不默认入模，也不是独立信息量或全网覆盖率。

查看某个已保存快照实际采用的材料和标注理由：

```bash
uv run fund-research sentiment-report SNAPSHOT_ID
```

报告返回原 `manifest`、逐条 `cases.annotation/evidence` 和复用 `evidence-coverage` 的 `source_coverage`。可直接看到原文或摘要范围、声明作者、来源日期文字、未知发布时间及原标注理由；相同正文的不同记录仍分别保留。统计只针对快照选中的证据，按原截止核验；无显式基金标签但原快照已采用的证据不会被额外筛掉。后来采集的证据、未选入标注和新修订不进入报告。

入口核对CSV哈希、标注与证据引用、基金和输入截止；缺失或不一致时报错，不静默缩小样本。它不重新聚合特征、不重放或认证旧方法，不自动判断假设情境、真实操作或材料质量。原方法源码已更新时仍可读取旧快照；原文件、标注和数值不回写。结合 `rationale` 与原文做语义审阅，不能将覆盖统计当作独立人数或预测效果。

请求中可选 `"feature_set": "dispersion"`，在原四列之外增加 `polarity_std`。它复用 pandas `std(ddof=0)`，描述选入的已知态度分数有多分散：`[-0.2, 0.2]` 与 `[-1, 1]` 的平均态度和负面比例相同，离散度分别为 0.2 和 1。重复表达继续等权计入，明确中性计入，未知态度排除；少于两条已知态度时留空，并在 `diagnostics.insufficient_feature_values` 中注明。有效条数仍是实际已知输入数，缺失条数仍是未知态度数，不把数量不足改记成输入缺失。该指标只描述所选材料，不能当作独立人群分歧或已验证的涨跌信号；不要求补足长样本后才开始采集。

部分标注按每个特征自己的已知子集等权聚合。`negative_share` 的分母是已知态度条数，明确中性计入、未知不计入；`panic_mean` 独立使用已知恐慌条数。清单 `diagnostics.feature_known_counts/feature_missing_counts` 报告所选列各自的有效和缺失条数，不默认入模。整列未知时 CSV 为空；研究加载器保留缺失，原训练 Pipeline 仅在训练折拟合 imputer。当前 `model-predict` 仍拒绝模型所需的最新特征缺失，不因支持部分标注而自动放宽。不同特征可能来自不同材料子集，比较日期或方法时应同时查看这些分母。

CSV 的 `observed_at` 取证据获取/登记、标注登记以及方法登记时间的最大值，任何一项晚于截止都会被拒绝。聚合方法须保存当前 `sentiment.py` 的完整文本；变更算法后不能借用旧方法的登记时间。生成时间单独留存，重新导出旧的已冻结标注不会改写历史预测。

实验与推理可用 `--sentiment-snapshot ID` 直接消费本账本快照；多个日期重复传该参数。它不能与 `--sentiment CSV` 同时使用，同一输入中的快照必须使用相同标注/聚合方法、特征集及列结构，不能混合 basic 与 dispersion。旧快照缺少 `feature_set` 时按 basic 读取，原清单不回写。CSV、源清单与快照 ID 会进入实验记录；真正使用舆情的模型也会保存训练来源。继续接受外部 CSV，但其来源标为 `caller_supplied_timestamps`。账本时间验证和内容哈希只用于本地可追溯性，不构成外部文件的签名认证。

完整输入来源保存在实验记录；模型的训练来源只保留实际进入开发训练样本的快照。推理遇到可核对的账本来源时，会比较训练和当前输入的标注/聚合方法 ID；方法不一致即报错，避免同名数值列改变含义。裸 CSV、来源不完整或旧模型仍可研究使用，但方法一致性标为未验证，不能把列名相同当作含义相同。

## 检查历史新闻归档

`audit-gdelt` 接受已有 GKG ZIP，默认限制压缩包 15 MiB、解压内容 100 MiB，仅接收单个数据成员。新输出目录保存 `manifest.json`、`valid-records.csv`、`rejects.json`、`scans.json`；已有目录不覆盖。清单包含输入和输出哈希、解析参数、包版本和行数。

有坏行时仍导出可检查的结果，但状态为 `partial`、退出码为 1。有效记录的内容重复不删除，破损记录不自动修复；不能将部分读取说成整个归档通过。损坏或超限 ZIP 直接拒绝。命令不下载数据，不训练模型；来源范围和时间限制见[历史舆情资料](historical-sentiment.md)。

研究函数 `autoresearch/classic-261028-2237/gdelt-probe/boundary_codec.py::decode_boundary_record` 接受边界已经由调用者确定的单条字节记录，复用 pandas 与标准 CSV 验证 27 字段及无损往返。它不寻找记录边界，也未接入 `audit-gdelt` 的自动修复路径。真实单段诊断、原归档状态和使用限制见[历史资料](historical-sentiment.md#显式隔离坏行)。

## 研究事后取得的日频指数

先保留原始 EPU 工作簿和下载清单（`sha256`、`bytes`、带时区的真实 `retrieved_at`、来源 URL），再显式选择研究日期：

```bash
uv run fund-research prepare-epu data/epu.xlsx data/nav.csv \
  --source-manifest data/epu-source.json \
  --start-date 2015-01-01 --end-date 2022-06-17 \
  --destination data/epu-prepared
uv run fund-research experiment data/epu-prepared/nav.csv \
  --hypothesis '检验滞后一天的报纸政策不确定性是否增加行情之外的信息' \
  --sentiment data/epu-prepared/features.csv \
  --archive-provenance data/epu-prepared/provenance.json \
  --sentiment-time-mode archive_assumption \
  --evaluation-mode development_only --min-train-dates 252 \
  --model-output data/models/epu-development.joblib
```

准备命令复用 pandas/openpyxl，导出限定日期的 `nav.csv`、`features.csv` 和来源清单，保留输入/导出哈希；输出目录不得存在。当前 CLI 固定一个自然日滞后、上海时间中午假定可用、23:00 截止。Python 适配入口允许显式设置其他正整数自然日滞后与小时，研究前应另存协议。

实验 CLI 从同一批字节读取并核对来源清单中 `manifest.research_input.exports_sha256` 的 `nav.csv` 与 `features.csv`；缺少哈希、文件改写或清单错配都会在训练前拒绝。哈希用于检查输入是否一致，不认证来源清单本身的真实性。

档案特征列是 `fund_code,base_nav_date,source_date,assumed_available_at,cutoff_at` 和数值因子。不得混入 `observed_at` 或账本快照；默认 `observed` 模式不自动接受这类资料。实验逐行校验声明的日期/小时规则，仍复用原来的切分、清除跨界标签和评分。实际下载时间只是当前取得档案的时间，不能用时间假设补出当年的发布记录。

目前档案模式仅支持 `default` 候选和 `development_only`，并保存 `archival_research_only` 限制；即使选中价格模型，该次产物也不能交给 `model-predict`。先使用开发结果判断是否值得补充真正可追溯的资料，不自动晋升。

来源时间出现明确问题时，在新的来源清单中记录 `temporal_integrity`，保留旧清单原样。例如：

```json
{
  "temporal_integrity": {
    "status": "challenged",
    "reason": "原条目日期与可核对事件冲突，尚未查清原因",
    "evidence_refs": ["data/source-review/row-and-event-evidence.json"]
  }
}
```

`status` 只接受 `unverified`、`challenged`、`rejected`；后两项须有非空原因和证据引用。准备及导出入口、档案实验入口会检查整个清单，包括集合中的单个文件；任一来源被质疑或拒绝，就不导出特征、不进入训练。引用按原文保存，不自动访问。缺字段的旧资料仍按未验证处理，只能在原有档案限制内研究。登记方法不能解除来源问题；此检查也不会自动识别错配或追溯撤销未携带新标记的旧副本。

## 研究本地新闻标题

`prepare-titles` 接受 CMIN 中文标题工作簿的本地清单，不负责下载。清单为 JSON 对象，`format` 固定为 `fund-research-cmin-source-manifest`、`status` 为 `completed`，`sources` 是非空数组。每项提供 `xlsx_path`、`repository_path`、完整 `commit_sha`、`git_blob_sha`、`sha256`、`bytes`、真实 `retrieved_at` 和来源 `url`；相对文件路径以清单所在目录为准。只有全部选定文件齐全后才能声明完成，程序不会替换或跳过坏文件。

```bash
uv run fund-research prepare-titles data/title-sources.json data/nav.csv \
  --start-date 2018-01-01 --end-date 2021-12-31 \
  --destination data/titles-prepared
uv run fund-research --data-dir data/research/ledger experiment data/titles-prepared/nav.csv \
  --hypothesis '固定标题样本的字面词频是否增加价格之外的信息' \
  --sentiment data/titles-prepared/features.csv \
  --archive-provenance data/titles-prepared/provenance.json \
  --sentiment-time-mode archive_assumption --evaluation-mode development_only \
  --min-train-dates 120 --include-oof-features
```

准备阶段核对原始字节及 Git blob SHA，使用 pandas/openpyxl 读取单表、无表头的三列日期/标题/来源。保留原行及重复，来源 `--` 单独计数。完整 commit 字段和本地哈希只是可追溯输入，不证明离线验证了远端 commit 归属或原始文章真实性。具体采样与原始 Git 对象关联仍须由采集记录证明。

输出沿用 `nav.csv`、`features.csv`、`provenance.json`。六个特征为 `title_log_count` 与五个 `literal_title_share_词语`（快跑、恐慌、暴跌、大跌、下跌）。每个标题对每词只判断一次字面包含，分母为当日所有选入标题行；“无需恐慌”仍命中“恐慌”，因此这些列不是语义情绪标签。不同基金使用同一标题集合，不能声称已做持仓匹配。

固定档案声明的 2018–2021 日历内，没有记录的日期使用 `log_count=0`、词频 `NaN`；下载失败、解析失败或日期超范围直接拒绝。零条档案记录不说明全网无消息。CLI 固定前一自然日标题、次日上海时间 12:00 假定可用、23:00 截止，仍只允许档案开发研究。完整来源清单、方法代码哈希和输出字节哈希均随结果保存。

## 研究日频原文

[文本协议](../config/text-research-protocol.toml)固定比较原价格模型与“价格 + 字符 TF-IDF”模型。现有数值 CSV 入口不能学习文本词表，因此增加了[研究适配器](../autoresearch/classic-261028-2237/text_baseline.py)和[运行脚本](../autoresearch/classic-261028-2237/run_text_baseline_research.py)。它们复用 sklearn 及现有评分，没有新增依赖或额外 LLM 调用。合成测试验证代码行为；真实成绩以[研究记录](research.md)为准。

每折分别拟合词表、IDF、价格插补与标准化。文本采用 2–4 字符片段，最多保留 5,000 项；这个数不限制构词阶段的峰值内存。保留重复原文，用同一日文本映射四基金；这种复制不代表四份独立舆情。当前固定 44 股档案是事后选取的单平台样本，缺原帖边界和可靠历史发布时间。

真实执行需要 `text-baseline-freeze.json`、已登记的方法全文、日期预检、完整取数与审计清单、独立来源判断以及全部 44 份原文件。冻结记录核对协议、代码、来源、逐文件审计和原文件哈希。研究脚本在加入文本前复核 2,140 个价格样本与三个固定折；两候选使用同样的 1,596 个验证案例。净值先裁至 2021-03-17，再构造特征；原保留区间不评分。

只有上述材料齐备并核验后，才执行 `uv run python autoresearch/classic-261028-2237/run_text_baseline_research.py`。它独占保存开始、成功或失败记录；已有任何运行痕迹就拒绝重跑。来源缺失、时间判断受质疑、空词表、收敛失败和预算耗尽均保留诊断；已产生的开发案例继续留存。参数修改须登记新研究，不能覆盖本轮记录。源档案、运行冻结、账本和结果仍只保存在本地忽略目录。

代码自检直接运行 `uv run pytest -q`，其中的研究测试只使用合成数据，不联网、不读取实际基金净值，也不启动上述真实研究。

上述 Zenodo 44 文件方案目前因结构与日期疑点暂停，不能执行真实拟合；见[来源核验](historical-sentiment.md#zenodo-全-44-文件核验与暂停使用)。方法已登记不代表来源通过。

CMIN 标题文本采用独立的[协议](../config/cmin-text-research-protocol.toml)与[入口](../autoresearch/classic-261028-2237/run_cmin_text_research.py)，保留 Zenodo 原协议。这个入口复用 `titles.read_cmin_titles` 读取原先固定的 30 份工作簿，再调用相同的文本流水线、档案时间连接和评分代码；不另写解析器或训练器。

标题按既有来源清单、Excel 行序拼接，用换行分隔，保留重复，不加入来源名称或股票名。字符片段允许跨过换行边界。只有全部文件解析完成后，声明日历内无标题的日期才生成空字符串；这不代表全网无消息，也不能代替缺失的下载文件。

运行前须完成 `cmin-text-date-preflight.json`、新方法登记和 `cmin-text-freeze.json`。冻结绑定旧来源清单、旧准备来源、代码和新协议，原工作簿继续逐一核对 SHA256、Git blob 与解析行指纹。净值先裁至 2021-03-17，恢复原来 3,100 个开发样本和 2,316 个验证案例，不重新划分测试集。条件齐备后运行 `uv run python autoresearch/classic-261028-2237/run_cmin_text_research.py`；其开始、结果及失败文件以 `cmin-text-` 为前缀独占保存，不能覆盖重跑。没有历史首次发布时间和当时版本的验证，结果仍只作档案开发研究。

## 查阅研究基金身份与投资范围

当前Codex可读取 [研究身份清单](../config/research-fund-identities.json)，查阅既有四基金的名称、份额、管理人及指数或投资范围。清单逐份保存基金公司原文件的URL、送出日期、实际获取时间、PDF哈希和已核对页码；这是指定历史文件版本的研究参照，CLI不会自动加载，也不会改动实际基金名单。

先区分原文明确产品、基金家族、标的指数和行业语境，再判断关联。产品目标不能替代实际持仓，合同中的比例限制不能作实际行业权重；主动基金的白酒暴露仍需相应日期的原报告。110022的本轮文件未标A/C，且晚于2025年6月文章，不能凭此回填当时范围。161725的A类身份和分级终止后的结构也不能未经核验用于更早年份。

这一清单不生成情绪数值、持仓快照或正式预测。需要实际证券暴露时再使用下述已有入口；资料缺失保持未知，不填零。[原文件核对与材料关联结果](research.md#基金身份与投资范围核对)

已有[两基金2025年一季报持仓参照](../config/research-holdings-2025q1.json)，可按证券代码核对110022与161725披露子集的候选关联。它保留基金净资产分母、原名称、报告期和来源哈希；161725的指数投资前十名与积极投资前五名分别记录。权重是报告期末的四舍五入值，“0.00%”不等于未持有，前十名之外也不等于零。清单不是完整组合，不能把2025年3月末权重直接用于较晚文章或2026年材料。

这两份报告按送出日期次日零时作档案可用假设，分别为2025年4月22日和23日；当前下载时间另存。已有选择器通过了各边界前一秒与边界时刻的四次检查。仅在所提供快照中选中版本，不证明历史上可取得该版本，也不证明没有更新报告；[本轮核对](research.md#两份同期持仓报告用于区分基金关联)没有训练或预测。

## 选择持仓快照

`fund_research.exposure.select_holdings_snapshots(requests, snapshots)` 是纯 Python 函数，输入为模型对象或字典列表，输出为按原请求顺序排列的字典列表。请求包含 `fund_code`、`base_nav_date` 和带时区的 `cutoff_at`；快照包含 `snapshot_id`、`fund_code`、`report_period_end`、带时区的 `available_at`、稳定字符串 `holdings_ref`，以及可选 `temporal_integrity`。

函数先限制 `available_at <= cutoff_at`，再选择最新报告期，最后选择该期最新可用版本。因此，旧报告的晚更正不会覆盖更新报告期；选择新快照只返回其整份引用，不前填旧证券行。无可用快照返回 `selection_status="unknown"`，ID 和引用均为 `None`。重复请求键、重复快照 ID、同基金同报告期同可用时刻的不同版本均报错。显式受质疑或被拒绝的时间来源沿用现有守卫阻断。

```python
from fund_research.exposure import select_holdings_snapshots

selection = select_holdings_snapshots(
    requests=[
        {
            "fund_code": "000001",
            "base_nav_date": "2018-04-22",
            "cutoff_at": "2018-04-22T23:00:00+08:00",
        }
    ],
    snapshots=[
        {
            "snapshot_id": "example-disclosed-q1",
            "fund_code": "000001",
            "report_period_end": "2018-03-31",
            "available_at": "2018-04-22T00:00:00+08:00",
            "holdings_ref": "data/example-disclosed-holdings.json",
        }
    ],
)
```

示例只演示选择，不读取引用路径。`selected_snapshot` 不代表原报告已核验或资料可用于训练。报告 ID、原字节、实际取得时间、可用时间规则、解析状态和披露范围仍由来源清单记录；仅有公告日期时，可另行声明次日 00:00 上海时间可用，但这仍是档案假设。函数不生成舆情特征、不调整权重，也没有新增 CLI、日程或交易入口。

固定取数探针位于 `autoresearch/classic-261028-2237/fund-relevance-probe/`。它复用 AKShare 查询 `000001` 的 2018 年持仓和定期报告列表首页，分别保存原响应与包输出；协议仅用于这次来源可行性检查。脚本的 `--output NEWDIR` 必须是不存在的目录；运行前由调用者核定并另存代码、协议、包源码冻结，CLI 本身不读取冻结文件。4 MiB 是每项保存上限，溢出检测可能额外接收一个不超过 64 KiB 的数据块；总进程预算 180 秒。真实来源发现和使用范围见[持仓核对](historical-sentiment.md#基金持仓与原报告的对应关系)。

## 按披露子集连接基金标题

`fund_research.title_links.link_cmin_titles` 接收 `read_cmin_titles` 的完整结果、上述请求与快照，以及调用者明确给出的 `subsets`。它复用快照选择和原档案检查，按基金、日期返回文本；没有额外搜索、模型或训练调用。

每份子集声明包含 `snapshot_id`、`scope_status="declared_subset"`、`scope_ref`、带时区的 `mapping_available_at`，以及非空 `links`。每条关联只包含 `security_ref` 与精确的 `repository_path`；函数不猜证券名称。`scope_ref` 指向解释披露范围、实体依据、权重分母和档案时间假设的记录，但函数不打开该引用。来源、快照和子集的显式时间质疑仍会阻断交接。

标题时间单独传入 `title_availability={"lag_calendar_days": 1, "available_hour": 12, "timezone": "Asia/Shanghai"}`。此例以基准日期前一自然日为标题日期，假定基准日 12:00 可用；这不证明历史发布时间。快照、映射和标题假定可用时刻均须不晚于请求的截止时间，标题日期也须在归档声明日历内。

输出 `rows` 保留每个请求及其顺序，包含 `daily_text`、`title_count`、`source_row_refs` 和快照/范围引用；`provenance` 保存档案审计、子集声明及时间规则。同一原行被多条证券关系选中时只拼接一次，不同原行的相同文字全部保留。当前不按持仓权重复制或归一化文本。

声明子集中的文件全部完整读取后，该子集的零记录日可以输出空字符串和数量零。没有可用快照、缺少子集或文件、未知范围、晚到信息等情况会报错，不能填空或悄悄退回旧版本。例如明确只关联报告中五只证券时，不要求另外五只也有文件；成功返回也只表示这五只证券的档案子集完成交接。`source_row_present=True` 不代表全基金、全网或历史时点覆盖已成立，结果仍仅用于档案研究。

首次真实交接检查使用已核对的一季报和完整五文件子集，查询 2018-04-23 至 2018-06-30 的 69 个自然日，得到 1,367 个原始标题行引用，包含两个零标题日。逐日文本、数量和引用与独立筛选一致。该检查没有读取 NAV、生成预测或训练；这些自然日也不代表基金交易日。[输入、范围与结果](../data/research/fund-title-subset-smoke/manifest.json)

## 整理社区 HTML 证据

整理来源返回的 HTML 时，可用 `fund_research.evidence_text.extract_html_evidence(raw_html)`。返回原始HTML及SHA256、可读 `text`、逐个图片的 `alt/title/src` 和链接清单。表情优先保留非空 `alt`，其次 `title`；没有说明的图片保留未知占位。重复内容保留，脚本、样式和模板文字从可读文本移除，原始输入不变。函数不访问图片、执行脚本、标注情绪或登记证据；仍需按已有 `EvidenceInput` 保存来源URL、实际获取时间和材料范围。图片属性可能是误标，不等于看过图片或确认反讽。

对于包含 `text/description/title/truncated` 的已解码帖子对象，可用同模块的 `extract_post_evidence(source_record)`。它复用 Pydantic 严格校验文字和布尔字段，分别解析正文、摘要和标题，并深拷贝完整原对象；不拼接或覆盖原字段。`body_status` 区分 `missing/blank/present`，`selected_text_kind` 为 `body/description/null`，展示优先正文、其次摘要，标题不代替正文。`source_truncated` 原样保留，`full_text_status` 始终为 `unverified`：源端标志不能证明全文。该接口不认证来源、时间、作者身份或字段以外的内容；仍由既有证据账本完成交接。

东方财富 `postCenterList` 的已解码响应可用 `fund_research.eastmoney_evidence.extract_eastmoney_author_list(source_response)` 整理。它不请求网络，保留完整 `source_response`、逐行 `source_record`、原顺序及重复。`re` 必须为布尔真，`result` 必须为列表；缺失结果、失败或任一坏行都会报错。成功的空数组仅代表这次来源响应，不能证明作者没有帖子。`source_count` 原样保留，不解释为总帖子数。

新浪 `comment5 /page/info` 响应可用 `fund_research.sina_evidence.extract_sina_comments(source_response, expected_channel="cj", expected_newsid="页面声明的ID")` 离线整理。预期绑定值来自已读取的页面；函数检查 API 成功状态、新闻及评论行绑定，分别保留 `cmntlist` 和 `hot_list` 的位置及重复，原响应和未知字段仍在输出中。源计数不等于已读评论或独立人数；缺失正文不借用新闻标题。原始时间不推断时区、历史可用性或基金归属。新接口的“非法请求”、缺失列表及坏行会报错，不填成零情绪。材料按未认证全文的摘录交接，其他嵌套回复仍留在原响应中，未作为逐条评论解析。[协议核验](reuse.md#新浪评论的协议复用与离线交接)。

每行分别解析 `post_content/post_abstract/post_title`、`source_post_content/source_post_title`、`ask_question/ask_answer`。`selected_text` 优先使用非空 `post_content`，其次 `post_abstract`；标题、引用和答复不填补缺失内容。问答并列出现时仍需人工判断各自说话者。全部列表材料标为 `excerpt`，全文及说话者归属保持 `unverified`。`source_time_fields` 保留日期原文，不推断时区、历史可用时间或 `post_last_time` 的含义。源图片地址保留但不下载；未知字段（包括 `qa`、基金标签及文章来源ID）保存在原记录中，不自动关联基金或生成证据URL。

已核验的[雪球客户端复用路径](reuse.md#雪球原始数据客户端的复用核验)只使用数据HTTP入口。接入其他工具前继续检查其真实调用链；带“面向模型输出”的文本格式化并不表示有LLM调用，但匿名客户端也可能默认读取本地登录凭证。当前探针取到的是搜索返回的正文与来源标记，没有另取帖子详情、评论或图片，也未证明旧帖从未修改。请求写 `sort=time` 后仍应核对实际逐条时间，不能据此假定分页严格有序。

## 研究人工态度标签

`fund_research.attitude.evaluate_development(frame)` 接受 `title` 原文和整数 `label`：0 看跌、1 看涨、2 中性。它用固定三折、原文分组的 sklearn 交叉验证比较训练频率先验与字符 TF-IDF 逻辑回归。重复行保留，同一原文不跨训练/验证折；没有作者、时间或近似文本隔离保证。输出每行原序号、三类概率、混淆矩阵、macro-F1、准确率和 log loss，不导出模型，不写 Codex 语义标注。

真实语料研究使用[固定协议](../config/attitude-research-protocol.toml)和 `uv run --locked python autoresearch/classic-261028-2237/run_attitude_research.py`。运行前本地目录须有来源、方法、preflight 和冻结记录。来源或折身份变化会拒绝执行，已有开始/完成/失败记录会拒绝重跑。`cross_val_predict` 无法返回失败候选已完成折的部分概率；该候选保持无 OOF，先前完成候选保留。

当前语料来自 [HikasaHana/eastmoney_guba_title](https://huggingface.co/datasets/HikasaHana/eastmoney_guba_title/tree/78db6595a14181fa6a8ab6c2902f2de719c61ca0)，只有标题与标签，没有日期。此入口检验与发布者人工标签的一致性，不能据此计算基金日频情绪、恐慌程度或预测涨跌效果。数据文件和运行产物留在本地忽略目录。

`attitude.evaluate_publisher_test(train, test)` 复用相同候选与评分，只在全部训练行上学习词表、IDF 和分类器，再对测试行计算概率。完全相同的标题跨集合出现时拒绝拟合，集合内部重复保留；测试集可以缺少类别，训练集仍须有三类。返回原行号、全部概率及指标，失败保留已完成候选。这个函数不判断调用者是否已看过测试结果。

本轮官方测试用[独立协议](../config/attitude-test-protocol.toml)和 `uv run --locked python autoresearch/classic-261028-2237/run_attitude_test_research.py`。本地新目录须保存下载前协议、真实来源回执、preflight、方法和运行冻结；入口校验这些绑定，并复用开发运行器的锁、时限及防重跑记录。该轮已完成一次测试，后续修改不得把相同测试集再次称为未见验证。复现旧成绩使用当时方法快照或 Git 提交，不修改旧冻结以适配新代码。结果见[研究记录](research.md#官方固定测试集一次评分)；没有导出或启用模型。

## 使用已有词典计数

`fund_research.lexicon.count_lexicon_texts` 复用 `cnsenti 0.0.7` 的 `sentiment_count` 和 `jieba 0.42.1`。输入为字符串列表及明确的正、负词条列表；输出顺序不变的 `counts`、包版本和输入哈希。文本重复保留，自定义词典替代内置情绪词典。每批在独立 Python 子进程中运行，避免 jieba 的全局用户词典在多次调用间累积。

```python
from fund_research.lexicon import count_lexicon_texts

result = count_lexicon_texts(
    ["业绩改善", "业绩改善", "业绩下滑"],
    positive=["改善"],
    negative=["下滑"],
)
```

正负词典包含同一词时默认报错。调用者明确指定 `overlap_policy="positive_first"` 后，沿用上游先判断正面、再判断负面的规则，并在结果中列出冲突词。词典条目不得包含空白；若来源 XLSX 单元格自带换行，调用者应保留原文件，记录 `.strip()` 转换后再传入。词条行和文本都不在适配器中去重。

`words` 是上游分词结果的长度，包含空格、换行和标点。`pos/neg` 只表示字面命中次数，不处理否定或反讽，也不代表看多/看空人数。空字符串可以计为零，但只能由完整采集子集的无记录日产生；`None`、失败或未知内容会报错。子进程默认限时 120 秒，失败和超时原样抛出，不能用零替代。

此函数不下载词典、不训练、不生成交易预测。词典来源、许可、历史版本与可用时间需由研究协议另外记录；输入哈希不能证明历史可用性。数值特征、缺失语义与验证日期须在后续实验前另行固定。

`lexicon_features.build_lexicon_features(rows, counts)` 将已关联标题行与同顺序的计数转换为四个固定特征：标题数和 token 数的 `log1p`、命中词正负差除以总命中数、总命中数除以 token 数。无命中时极性方向为 NaN；无 token 时命中率也为 NaN。函数检查空日、原行数量、严格来源标记和基金日期唯一性，保留重复文本的计数。调用者需另外绑定计数输入哈希，以证明计数与这些原文对应。

研究原型 `text_baseline.evaluate_development` 新增 `extra_numeric_columns=("lex_...", ...)`，仅允许与 `include_text=False` 一起使用。它沿用原来的日期切分、逐折 Pipeline、概率评分和失败案例记录，不再划分一份测试集。额外列随原行一起排序；缺失值由每个训练折的 imputer 处理，禁止无穷值及将标签、日期列作为显式特征。默认 TF-IDF 接口保持原有行为。真实拟合仍需独立协议和运行冻结；旧协议记录不随代码修改回写。

固定词典研究入口为 `autoresearch/classic-261028-2237/run_lexicon_research.py`。它消费本地 `data/research/lexicon-holdings/run-freeze.json`，核对原样本及三折身份，再调用已有 `evaluate_development`。任何已有拟合开始、完成或失败记录都会阻止重跑。真实研究数据和运行记录继续留在忽略目录；仓库只托管入口与合成测试。复现旧结果应使用对应方法快照或 Git 提交，不能修改旧冻结哈希来适配新代码。

新的固定树对照复用同一入口，调用 `main(data_dir=Path("data/research/lexicon-tree"))`。新目录须有独立 `run-freeze.json` 和 `evaluation-preflight.json`，二者声明同一 `estimator="hist_gradient_boosting"`，preflight 的 `classifier` 必须等于现有 `TREE_PARAMETERS`。`features_path` 可引用已冻结的旧特征文件；特征、原样本及本次 preflight 都须绑定哈希。三候选、708 样本和531验证案例仍固定；该入口不是任意数据集的训练 CLI。参见[本轮协议](../config/lexicon-tree-research-protocol.toml)。


### 构造研究队列的滞后价格上下文

`fund_research.cohort_context.build_cohort_context(history, fund_codes=(...), max_nav_age_days=7)` 接收现有净值表和显式固定的基金集合，返回数值特征表与逐日来源审计。均值、下跌比例、总体标准差和交互均由pandas计算；收益沿用 `experiment._price_features`。原样本不因队列缺失而删去，来源日期不一致或过旧时不输出该日特征。

返回的 `source_date` 是派生日历快照日，`base_nav_date` 为下一自然日，假定可用时间为该日北京时间12时、截止23时。这是当前研究适配器的固定档案约定；真实获取时间应由调用者放入来源清单，不能改成历史获取时间。来源审计不作为数值特征传入训练器。

数值表可交给既有 `experiment.run_experiment(..., sentiment_time_mode="archive_assumption", evaluation_mode="development_only", sentiment_provenance=...)`；内部候选名 `price_plus_sentiment` 是通用数值入口名，本次内容只有价格。运行前固定基金、日期、假设与方法，按[协议](../config/cohort-context-research-protocol.toml)绑定输入哈希。该函数不负责检索、训练、登记或采用模型，也不改变监控配置。[本轮结果](research.md#滞后四基金价格状态未改善概率预测)

### 研究原始论坛归档

`fund_research.forum_archive.read_v2ex_events` 接收固定 gzip 路径、预期 SHA256/行数、带时区的归档上限、候选节点/字面词元组及显式 `temporal_integrity="unverified"`。它完整验证每行，包括非候选；损坏、时间倒置、版本晚到、超预算或来源身份不符均报错，不返回部分训练集合。返回候选事件表和来源摘要，原行号与哈希可追溯原始文件。

正文与补充分开。正文取源端 `last_modified`；补充取自身创建和父正文修改的较晚时间，防止依据后来正文选择更早补充。标题仅随正文加入，`last_touched` 不参与时间判断。补充没有编辑时间；标题、节点历史版本也未独立核实，因此这些仍是档案假设。`daily_forum_text` 按北京时间聚合，每个有事件日期的文本在下一自然日12点假定可用；无事件日期没有空行，也不前填。重复与原行顺序保留。

[固定论坛协议](../config/v2ex-text-research-protocol.toml)使用原四基金的共同日期。研究入口 `autoresearch/classic-261028-2237/run_forum_text_research.py` 消费已准备的 `data/research/v2ex-text/daily.jsonl`、来源判断和 `run-freeze.json`，重建样本并核对代码、产物、方法及分折身份后，复用现有 TF-IDF、训练和评分。入口不负责下载或自行冻结；已有开始、成功或失败记录时拒绝重跑。研究文件继续留在忽略目录，复现需取得相同来源及对应方法快照，不修改旧冻结哈希来适配新代码。

筛选范围可用 `candidate_fields=("title",)`、`excluded_nodes=(...)`、`excluded_title_pattern=...` 显式调整；默认仍为原标题/正文发现规则。排除正则只看标题，补充不会反过来选择更早的正文；入选主题的原文及重复仍完整保留。返回审计保存实际筛选参数。节点和字面规则不是基金情绪认证，宜同时检查入选及排除的材料。

新实验复用同一 `main(data=Path(...), protocol_path="config/...toml")`，冻结清单须绑定该协议及当前代码。分折数与最少训练日期由协议传入同一个 `make_folds`/`evaluate_development`，默认保持3折/120日。此次[标题范围预检](../config/v2ex-relevance-research-protocol.toml)因首折只有118个训练日而未拟合，另存[两折协议](../config/v2ex-relevance-twofold-protocol.toml)，保留120日门槛、gap与标签purge，未改写旧结果。

## 研究暂定投资表达类别

`fund_research.expression.evaluate_expression_split(train, test)` 接收事先固定的两个 DataFrame，必需列为 `topic_id/source_date/text/label`。日期为严格 `YYYY-MM-DD`，训练最后日期须早于测试首日。主题或完全相同原文跨集合时拒绝拟合，集合内重复保留。类别为 `finance_other/investor_expression/nonfinancial`；`unresolved` 计入覆盖但不拟合或评分，训练各确定类别至少三条。元数据和标注理由不作模型输入。

计算复用原 `attitude.build_candidate` 的训练频率基线与固定字符 TF-IDF/逻辑回归。仅在训练文本拟合，返回逐条概率、混淆矩阵、宏 F1 和各类别召回率；不返回模型，也不生成历史舆情快照。标签描述作者投资表达或材料用途，不是基金涨跌方向；Codex 暂定标注也不是独立人工真值。

[试验协议](../config/expression-pilot-protocol.toml)在标注前固定60条来源及日期划分，标注与模型都只读相同的前1,000字符。`autoresearch/classic-261028-2237/run_expression_research.py` 核对样本、标签、代码、协议及预检哈希，再委托原运行器。其 `main(data_dir=Path(...))` 可指定新的运行目录；`run-freeze.json` 绑定输入，样本仍来自固定 `DATA` 目录。已有运行记录时拒绝重跑。当前结果位于 `data/research/expression-pilot/loader-fix/`，最初对象读取器不接受数组的拟合前失败保留在父目录。更换样本或方法须另存冻结和运行目录，不更新旧哈希。

函数可显式传入 `class_weight="balanced"`。权重仅由排除 `unresolved` 后的训练标签计算，返回 `training_class_weights`；训练频率基线不加权，词表学习及默认 `None` 保持不变。运行器接收冻结清单中的 `variant_protocol` 和一致的 `expression_options`，核对变更协议引用的基础协议、样本、标签及先前结果后才传递选项；没有变更协议时拒绝覆写。当前仅支持[已见资料上的平衡权重比较](../config/expression-balanced-protocol.toml)，结果显式标为 `development_reuse`，位于 `data/research/expression-pilot/balanced/`。

新标注集合使用 `main(data_dir=..., source_dir=..., protocol_path=...)`，分别指定运行目录、输入目录和冻结协议。`source_dir` 内仍须有 `samples.json/sample-freeze.json/annotations.json/preflight.json`；协议和代码都必须出现在运行冻结中。原参数缺省值不变。[扩充协议](../config/expression-expanded-protocol.toml)在标注前固定新增60条旧训练截止日之前的材料；原45条训练、15条测试及全部原标签保留，仅重建合并行号并保存原行号引用。输入与结果位于 `data/research/expression-expanded/`，新增批次在 `new-labels/`。冻结清单显式声明 `evaluation_status="development_reuse"`，无权重模型的结果也保留此状态。

[后续日期评价协议](../config/expression-later-protocol.toml)沿用同一入口，分别以 `data/research/expression-later/original` 和 `expanded` 作为输入及运行目录，两次都传入该协议。两个既定训练集合共享同一批新标注测试材料，旧15条测试不会加入训练；两套采样冻结均在新标注前保存，运行冻结均在任何拟合前保存。对比结果在 `data/research/expression-later/comparison.json`。这是暂定文本类别评价，分层抽样不能代表自然舆情比例；模型当前漏掉全部19条投资表达，不应用来排除舆情材料。

### 仅诊断训练拟合

`expression_diagnostics.prepare_training(frame)` 接收同样的 `topic_id/source_date/text/label` 列，按全部输入的唯一日期执行两折 `TimeSeriesSplit`，gap为一个日期。同日不拆分，未知标签保留在日期与覆盖统计中，拟合及评分只用确定标签；每折各训练类别至少三条，跨折主题或完全相同文本重叠时拒绝。返回确定标签表、sklearn行号及可冻结的身份审计。

`evaluate_training(frame)` 用原两项候选执行 sklearn 交叉验证，分别保存每折的训练分数、验证分数及逐条概率；然后对全部确定训练行另拟合一次，输出 `full_training.role="resubstitution_not_validation"`。后者只能说明模型对已学例子的拟合，不能当作验证或基金涨跌表现。交叉验证若抛错，包尚未返回的折结果不可取得；候选标记失败，保留此前完成候选，不重试或换参数。

当前[诊断协议](../config/expression-training-diagnostics-protocol.toml)仅使用预先投影到 `data/research/expression-training-diagnostics/train.json` 的105条训练记录，其中101条标签确定。`autoresearch/classic-261028-2237/run_expression_diagnostics.py` 核对来源、截止日期、参数和预检折身份，再复用现有独占运行器；拟合入口不加载旧15条或新60条评价文件。结果明确标为 `training_only_diagnostics`，不导出模型或自动采用。

`evaluate_training(frame, candidate_set="include_unigrams")` 在原两项候选之外增加 `char_1_4_tfidf_logistic`，仅将字符范围从2–4改为1–4，默认仍为原集合。运行器支持独立 `data_dir/protocol_path`；运行冻结的 `evaluation_options` 必须与协议相同，未声明时使用默认候选。[单字对照协议](../config/expression-unigrams-protocol.toml)及结果位于 `data/research/expression-unigrams/`。加入单字也会影响TF-IDF归一化，不能把效果单独归因于“我”等某个字符。

`evaluate_training(frame, candidate_set="include_complement")` 保留原2–4字TF-IDF，增加固定 `ComplementNB` 对照，复用同一运行器、时间折和评分。[协议](../config/expression-complement-protocol.toml)与实际结果位于 `data/research/expression-complement/`；该选项不包含单字变更。训练期开发判据通过只允许进一步评价，不能直接导出或采用模型。

后续日期评价可调用 `expression.evaluate_expression_split(train, test, candidate_set="include_complement")`，继续使用同一来源加载与分类评分。此选项不能与 `class_weight="balanced"` 组合；独立变更协议须声明 `classifier.candidate_set`，运行清单必须一致。[后续评价协议](../config/expression-complement-later-protocol.toml)复用原105条训练和60条后续材料，结果在 `data/research/expression-complement-later/`。ComplementNB构造移至共享 `attitude.build_candidate`，原发布者态度研究的默认候选不变。

## 投资表达特征与基金回测

`expression_features.prepare_daily(train, events)` 复用固定 ComplementNB 和 `daily_forum_text`，仅处理晚于分类训练截止的main原文前1,000字符。返回逐帖概率、原文引用和按日的 `expression_log_posts`、`expression_probability_mean`，保留重复，不填无记录日。分类器输出不是看空或恐慌评分。

`autoresearch/classic-261028-2237/run_expression_financial.py` 分两阶段复用现有独占运行器：`prepare(data_dir)` 先准备特征，`main(data_dir)` 再读取已冻结的特征结果、净值与折身份，调用原数值评估器。两阶段各使用新目录和冻结清单；失败不重跑。`text_baseline.make_folds/evaluate_development` 可显式传入 `validation_dates`，对应 sklearn `TimeSeriesSplit.test_size`；默认None保持旧切分，gap和目标purge不变。额外数值列支持明确的 `expression_` 前缀。

[固定协议](../config/expression-financial-protocol.toml)与实际结果位于 `data/research/expression-financial/`。本轮267个共有日期、两个各60日验证窗口，共480个四基金验证案例；未优于相同日期的价格对照，因此不采用。来源时间仍是假设，结果只属开发回测。

词频诊断可给 `count_lexicon_texts(..., include_matches=True)`，额外取得与各条计数同顺序的 `matched_terms`，每行包含 `pos`、`neg` 命中词列表。重复命中保留，正负重叠仍按显式 `positive_first` 处理；列表条数必须与上游计数一致。默认False保持原返回结构及输入哈希。追踪用于核对“哪些词贡献了计数”，不解释否定、说话者或恐慌，也不改变原评分。

### 当前亏损焦虑的源文本预检

[标注协议](../config/loss-distress-annotation-protocol.toml)为原105条训练材料新增独立字段 `loss_distress`（present/absent/unresolved）和 `exit_state`，不替换原分类标签。`data/research/loss-distress-training/` 保存事前冻结、七批原行号标注、合并标签与数量预检；每行绑定原文SHA256，并保留理由。此集合目前只有2条正例，两个时间训练折均不满足每类至少3条，不能送入分类或收益拟合。新增材料须另存抽样协议；当前标签不得回填为历史舆情快照。

另行冻结并完成的90条分层补样及30条早期候选分别位于 `data/research/loss-distress-expansion/`、`data/research/loss-distress-early-census/`。后者的 `combined-annotations.json` 保存全部225条及原集合/行号，`preflight.json` 保存新日期折和类别数。独立投影的 `data/research/loss-distress-diagnostics/train.json` 保留225条、其中215条确定标签；对应[诊断协议](../config/loss-distress-diagnostics-protocol.toml)与首次结果见下文。旧105条不足的预检结果不覆盖。

`loss_distress.prepare_training(frame)` 与 `evaluate_training(frame)` 现已实现，输入仍为 `topic_id/source_date/text/label`，标签限定absent/present/unresolved。它们复用原日期分折及训练引擎，返回明确的二分类概率顺序、正类精确率/召回率、混淆矩阵和逐条身份；默认三分类接口不变。`autoresearch/classic-261028-2237/run_loss_distress_diagnostics.py` 核对代码、协议、标注原文哈希和折身份后调用同一独占运行器。首次实验已完成但未通过继续条件，结果目录不可重跑；新方法须另行冻结，不能覆盖失败结果。

广义风险表达另用[试标注协议](../config/market-risk-pilot-protocol.toml)。`data/research/market-risk-pilot/` 保存同30条材料的独立判断、表达渠道、资产范围、时态、退出提及及支持引文；不替换自身亏损焦虑标签，不直接送入既有二分类训练入口。下一批协议须补商品期货等资产类型；本批冻结保持不变。检索记录位于 `data/research/market-risk-discovery/`，原帖客户端核验位于 `data/research/xueqiu-market-risk-original/`。新取得正文的编辑时间晚于训练截止，因此仍只作为来源诊断材料。

### 分开读取讨论页中的主帖与回复

`discussion_html.extract_jisilu_page(raw_html, source_url=...)` 接收已下载并正确解码的集思录问题页，返回 `posts`。主帖、各回复分别保留ID、正文、引用区域、原始日期文字和DOM序列化片段；回复作者取发布者位置，主帖作者目前未知。`source_times.role` 区分明确的发表/修改标记，未说明性质的回复时间为 `unspecified`；不补时区或创建日期。引用仍在正文内，附加的 `quoted_regions` 不能再计为独立帖子。

页面问题ID与URL不符或主结构不唯一时拒绝解析；坏回复保留片段和 `errors`，整体返回 `partial`。重复回复不删除，重复ID另列。`parsed` 仅表示当前HTML结构已读，不证明完整讨论、原始发表版本或历史可用性。HTTP原字节与实际获取时间由调用方另存，不能用DOM序列化哈希替代原始响应哈希。真实来源与独立结构核验见 `data/research/market-risk-cross-source/`；解析本身不赋予标签或生成基金特征。

V2EX当前页面使用 `discussion_html.extract_v2ex_page(raw_html, source_url=...)`。它沿用正文、引用、图片与重复保留方式，校验主题URL与页面 `topic_<id>_votes` 标记，返回主帖及回复DOM ID。作者取各帖自己的元数据位置；`source_times` 同时保留可见的相对日期和 `title` 中的完整时间文字，不把相邻回复时间或当前时钟当作发帖时间。附言暂保存在 `unparsed_supplement_html` 并使状态为 `partial`，不混入较早的主帖正文。缺失、空白正文或元数据异常也返回诊断，不能把缺失解释为中性。两份当前真实页面的核验见 `data/research/current-discussion-pilot/verification.json`；此入口不访问网络、不补历史版本、不自动入库或标注。

V2EX 回复支持正文同级元数据和双层 `flex-one-row` 头部。作者与时间从同一候选容器读取；多个候选或重复字段返回结构错误并保留正文。2026-11-13 保存页面的19条回复已通过本地复解析恢复作者和时间，原内容及顺序保持一致，记录位于 `data/research/current-community-context/gold/reparse/`。

其后按[独立抽样协议](../config/market-risk-cross-source-annotation.toml)完成42条源文本标注，保存在 `data/research/market-risk-cross-source/annotation/`。每行绑定来源页、原块序号、帖子ID、显示日期与正文哈希，包含风险渠道、资产说明、时态和退出方向；旧标签不覆盖。它们是开发语义材料，未成为历史快照或基金特征。`transfer-feasibility.json` 只记录跨社区分类的数量和复用方案，尚不是可执行训练协议。

### 检验风险表达分类的跨社区迁移

`market_risk.evaluate_transfer(..., candidate_set="weight_comparison")` 可显式并列比较训练频率、原字符逻辑回归和balanced字符逻辑回归。运行器 `run_market_risk_transfer.main` 的同名参数必须与冻结协议 `diagnostic.candidate_set` 及候选清单一致；缺省仍使用原固定候选。balanced权重只由确定训练标签计算，每个逻辑回归分别记录实际权重，共用相同特征与argmax。调用时不传另一套阈值；该入口仍只做语义研究，不导出模型或采用候选。示例协议见 [cross-platform-weight-comparison.toml](../config/cross-platform-weight-comparison.toml)。

`market_risk.prepare_split(train, later)` 校验 `topic_id/source_date/text/label`，标签为absent/present/unresolved，返回两个集合与身份审计。日期必须严格分开，未知标签仍参与跨集合ID/原文重叠检查；每个确定训练类别至少3条。`evaluate_transfer(train, later)` 复用共享固定切分引擎，返回三种候选的概率、类别指标及词表哈希，明确标为开发分类，不是基金预测。

`autoresearch/classic-261028-2237/run_market_risk_transfer.py` 按[固定协议](../config/market-risk-transfer-protocol.toml)核对两套原始标注、样本、代码与预检，再调用同一独占运行器。实际输入、20文件冻结、结果与无重拟合核验位于 `data/research/market-risk-transfer/`。首次运行已完成且未通过继续条件，该目录不能重跑；修改方法须另行冻结。`vocabulary-coverage.json` 使用原sklearn字符分析器及文档频次核对词表，没有重新训练或改写概率。

其后按[补充标注协议](../config/market-risk-training-expansion.toml)完成训练截止前的另外63条判断，位于 `data/research/market-risk-training-expansion/`。新记录保留原225条中的行号、主题ID、日期及正文哈希，字段 `market_risk_expression` 独立于旧本人亏损标签；共有2条存在、59条未见、2条未知。原30条标签不变。两批来源独立保存，扩充实验通过新协议声明各自投影，并使用新的冻结运行目录。

扩充实验现已完成，使用 `main(data_dir=Path("data/research/market-risk-expanded-transfer"), protocol_path="config/market-risk-expanded-transfer-protocol.toml")`。新协议的 `train.cohorts` 逐批声明原文、标签及哈希，运行器按声明顺序拼接，并核对各批确定标签数、总行数、截止日期和批次间主题重叠；保留不同主题的重复文本。单批协议与默认入口行为不变。代码更新不回写旧冻结，复现旧实验应使用其方法快照或Git提交。

本次结果再次未通过继续条件，运行目录不可重跑。`comparison.json` 保存与原结果的全部类别变化，`vocabulary-coverage.json` 只用分析器核对实际词表覆盖；不改变分类概率或标签。后续研究先解决来源覆盖，不在这3条正例上调整阈值。

### 检查EMM原始股吧工作簿

[来源契约](../config/emm-forum-source-protocol.toml)绑定作者仓库固定提交下的10份原始 `.xls`。本地 `data/research/dated-investor-source-search/emm/` 保存采集前协议、HTTP回执、Git blob/SHA256、原表与读取审计；`calamine-collection-audit.json` 为当前完整结构审计，早期xlrd失败保留在 `first-audit-failure.json` 和 `collection/600605.audit.json`，不覆盖。

读取复用pandas的 `read_excel(path, engine="calamine", dtype=object, keep_default_na=False)`，现有锁文件包含 `python-calamine==0.9.0`。原始字段包括作者、标题、正文、完整时间、阅读数、评论数与月日；日期字符串校验不认证时区或获取时间。重复和空字段全部保留。`coverage-assessment.json` 仅做日期预检；日频研究有下述独立入口，尚未接入正式预测。实际文本抽样和金融评价须各自冻结协议，不能将现有发布者标签或分数直接作为本项目恐慌特征。

已完成的30条语境检查使用[独立协议](../config/emm-context-audit-protocol.toml)。本地 `context-audit/` 保存事前方法与哈希冻结、`sample.py`、`samples.json`、`reviews.json` 和独立核验。采样保留Excel原行号与标题/正文边界；空内容不会被替换，原表保持不变。逐条判断只针对实际展示范围，不能作为整份语料的标签，也不能把新闻中的机构警告计为作者本人恐慌。该目录已有结果，脚本独占写入，勿覆盖重跑。

### 研究EMM日频全文

[全文协议](../config/emm-text-research-protocol.toml)固定10份原表、217个共同日期、四只既有研究基金，以及两折各40日的验证窗口。`fund_research.emm_archive.read_workbooks(files, local_paths, temporal_integrity="unverified")` 读取并核验全部工作簿；`daily_text(events, base_dates=..., stocks=...)` 按显式日期保留完整原文、重复和空字段。二者无下载、写盘或训练副作用。时间采用北京时间及源日期下一自然日12点可用的档案假设，缺少任一股票源行直接失败，不前填。

本地 `data/research/emm-text/` 保存事前方法、准备冻结、`events.jsonl`、`daily.jsonl`、原始行身份和日期清单。生成实际金融样本后冻结全部输入与折哈希，再由 `autoresearch/classic-261028-2237/run_emm_text_research.py` 复用既有评价器。默认运行目录为绝对路径；程序化传入其他目录时也使用绝对路径。已有 `started.json/result.json/failure.json` 的运行不能覆盖重跑。累计阅读数、评论数、语义试标注和作者姓名不进入模型；共享文本不表示基金真实持仓或全网舆情。

若协议显式设置 `candidate.text_logistic_c`，共享评价器将其传给现有sklearn逻辑回归；默认值1.0保持原行为，纯行情对照保持C=1。该参数影响文本与价格组合模型的全部系数，并非单独缩小文本权重。非正数、无穷值、布尔值与字符串均拒绝，纯数值/HGB路径也不接受非默认文本参数。结果保存实际分类器与文本参数。

[单一正则化协议](../config/emm-regularized-text-protocol.toml)固定C=0.1，使用独立目录 `data/research/emm-regularized-text/`，以符号链接复用原日频全文和日期文件，另存方法、准备说明与运行冻结。金融样本和折哈希必须与原实验相同；已经看过的80个验证日继续标为开发资料。它不是在验证集上校准概率或搜索最优C，也不覆盖原结果。

### 检查有语境的风险与退出表达

[100条试标注协议](../config/emm-contextual-risk-pilot.toml)固定训练期抽样、原文范围与四类信号，不访问金融结果。`data/research/emm-contextual-risk-pilot/` 保存事前冻结、样本、五批逐条判断和汇总。`labels.py` 复用Pydantic校验体裁、归属、时态与正例引文；它不生成判断、不调用模型。`annotations.json` 的哈希绑定完整样本；旧批次与标签保持不变。

`risk_warning`、`loss_distress`、`fear_exit` 与 `cheaper_entry` 分别记录存在、未见或未知。`fear_exit` 需要明确多头方向和退出渠道；卖出事实、主力心理推测、平空、获利轮动与过去恐慌不会自动变成当前恐慌。逐条依据同时说明实际讨论对象，文件股票代码不替代实体核验。源日期、今天的判断时间及历史可用性假设仍分别保存；这些标签不作为过去已存在的正式舆情快照。

[完整日期覆盖协议](../config/emm-contextual-risk-coverage.toml)扩展到217日、2,170条，仍使用相同抽样种子和逐股票选择规则。`data/research/emm-contextual-risk-coverage/` 保存事前冻结及完整 `samples.json`；`reused.json` 原样引用100条旧判断，`batch-*.json` 独占保存新批次。此目录的本地 `labels.py` 复用旧Pydantic `Review`，只补全样本索引绑定、重复标注拒绝、覆盖汇总与未完成原文显示，不生成标签。

继续时先调用 `progress()` 查看计数、`pending(10)` 读取下一批原文，再用 `row(index, ...)` 与 `save(indices, rows)` 保存会话明确判断。不要重跑已保存批次或将未读材料填为未见。阶段快照 `annotations-0300.json` 与 `verification-0300.json` 固定前300条的结果；后续使用新的检查点文件，不覆盖它们。`time-context-notes-0300.json` 保存观点参考日疑点；下一次金融使用前须复核并另立协议，不能仅凭帖子源时间推断正文“今天”所指日期。

当前700条检查点为 `annotations-0700.json` 与 `verification-0700.json`，原300/500条文件保持不变。新增判断复用同一规则；核验先确认冻结输入、样本、前一快照及批次未变，再检查新增索引、身份、引文与实际保存时间。原2,170条独立重选证据仍由未变化的哈希绑定。后续复用本地 `verify-checkpoint.py PREVIOUS_COUNT EXPECTED_COUNT`，两个计数必须与保存记录一致，已有输出不能覆盖重跑；原300/500条核验代码也保留。

`time-context-notes-0700.json` 关联此前两份时间记录，补充盘后文字在周日上午出现、旧公告引用及各日期字段的区别。旧疑点未因补充说明自动解决，后续金融使用仍需独立协议。`semantic-case-notes-0500.json` 和 `semantic-case-notes-0700.json` 是标注后的说明案例，不用于挑选训练/验证样本。

## 研究单条买卖动作

动作案例支持四种明确范围：默认 `action_scope="fund_product"`，行业股票代理采用 `sector_stock_proxy`，共同指数代理采用 `tracked_index_proxy`，黄金资产类别代理采用 `gold_asset_proxy`。三类代理均填写 `action_target` 和 `relation_basis`。报告的 `action_context` 保留实际动作对象、关联依据和时间口径；证券行业与基金的关系由审阅者核实。

`development_target_before` 在案例与协议中固定目标日期的排他上限，缺省为 `2026-01-01`；显式扩展最多到 `2026-10-01`。预检核对两者一致，运行结果携带相同上限，累计回顾复核三方一致。2026年10月起为当前研究保留范围。输入净值先按字符串读取，再按基金和目标日裁剪，随后进入原数值特征与严格时间切分。黄金资产代理保留具体ETF未知等关联条件。

`cutoff_date` 显式指定信息观察截止所属日，默认采用 `base_date`。周末或休市期间发帖可将截止日放在基准日（含）至目标日（前）的区间；源时间须属于该截止日且截至23:00，基准与目标须为相邻两条净值。协议与案例共同保存该日期。训练继续采用目标日期严格早于基准日的样本。

时间口径默认 `timestamp_policy="publication_required"`。对于显示时间角色为 `unspecified` 的档案材料，可另立研究协议选择 `displayed_time_archive_assumption`。案例与协议须采用相同范围及时间口径；原证据的时间角色和 `published_at` 保留原值。该选项将明确到分钟或秒的显示时间视为档案可用时间，要求显示时间与观察截止日同日、截至23:00，全部已声明首发和选定角色时间一致，已声明修改位于源时刻至截止之间。报告显示所用假设及待核验的历史可用性；`unknown`、`modification` 和日期缺时分的输入继续触发校验错误。具体方案见[行业动作档案实验](../config/sector-action-archive.toml)。

当原帖明确自述买卖、但未给出可判断的后市情绪时，可用研究模块 `autoresearch/classic-261028-2237/run_action_case_research.py` 检查动作信号。`ActionCase` 保存基金、基准／目标日、证据ID、原文哈希、来源时间、支持片段和人工声明的 `buy/sell`。买入映射为+1，卖出为−1；这是动作方向，不是恐慌或情绪标注。文字包含支持片段与已有基金标签只证明输入绑定，不能认证语义、成交或基金归属。

`prepare_case(history, evidence, case)` 用已有价格特征模块构造训练和单例目标。训练标签日期严格早于基准日，目标须为该基金下一条净值。当前研究约定为2026年前、观察截止日23:00截止。默认首发口径要求所选时间绑定 `publication`，且所有明确首发时间解析后相同。日期时间接受 `YYYY-MM-DD HH:MM[:SS]`、以 `T` 分隔的同类格式及 `YYYY年MM月DD日 HH:MM[:SS]`，使用明确到分钟或秒的无时区值。首发属于截止日，时刻截至23:00。全部 `modification` 时间须能解析并位于首发至截止之间，包含端点。

`unknown/unspecified` 仍作为原始元数据保留，但不能用作首发。无修改记录不表示网页从未修改；实际时区及历史版本可用性仍需协议声明为档案假设。未读搜索摘要、缺失时间、错误基金关联或哈希会拒绝。这些检查不把回顾文章中的年份当作发布时间，也不能认证作者自述发生于当时。

`load_samples(DATA)` 要求新目录中的 `protocol.json`、`case.json` 和 `run-freeze.json`。清单使用仓库相对路径，绑定证据、NAV、入口、模型／证据契约及共享运行器源码。协议显式写 `selection_closed: true`、`signal_kind: self_reported_action`、`probability_step: 0.1`、`max_compute_seconds: 120`，以及 `nav_path/evidence_path/blindness/source_scope`。`evaluate` 直接调用原价格模型及评分器，保留开发状态并补充动作口径；没有自动晋升或模型导出。

共享运行器同时要求冻结清单顶层的 `method_id`。动作加载器首先校验该字段为非空字符串，再读取清单绑定的证据和行情字节；解析行情前还校验 `blindness` 和 `source_scope` 为非空字符串，供原评价器保存结果说明。采用本地研究指纹时，保存其规范化输入和计算规则，并将账本登记状态记为待登记。运行前同时检查协议、案例、文件哈希及该标识。准备阶段失败保留原日志；后续执行修订明确开始时间、原失败原因、沿用参数和新执行目录。

动作模块提供两个直接命令。先准备并冻结独立研究目录，再运行预检：

```bash
.venv/bin/python autoresearch/classic-261028-2237/run_action_case_research.py preflight --data-dir data/research/YOUR_CASE
```

`preflight` 复用 `load_inputs` 检查所有冻结文件哈希、协议、Evidence/ActionCase 结构、原文绑定和来源时间，向标准输出返回 JSON。净值在这一步作为字节参与哈希检查。结果的 `checks_completed` 列出已完成检查；`checks_pending` 列出净值结构、相邻净值日期和训练标签，这些检查在运行时完成。预检保持输入文件原样。

实际运行由获授权的 Terra 子会话执行：

```bash
.venv/bin/python autoresearch/classic-261028-2237/run_action_case_research.py run --data-dir data/research/YOUR_CASE
```

`run` 向已有 `run_attitude_research.main` 交接加载器和评价器，沿用独占记录、120秒计算时限与失败留存。已有拟合记录的目录会触发原运行器保护。每次新实验封存独立选择、输入及方法身份，结果作为档案开发证据保存。`data/research/consumer-action-case/run.py` 保留为既有实验的执行记录。

时间检查更新后，旧动作实验冻结的源码哈希与当前入口不同是预期行为；保留旧冻结和结果，不重新绑定或覆盖。早期 `run_small_window_sentiment.py` 的专用加载器未增加此检查，仅保留为原实验实现，不能据此宣称新来源已通过时间核验；动作入口只复用其评价函数。

已完成动作案例可按[累计回顾协议](../config/action-case-review.toml)整理原结果、案例、协议及冻结清单。先核验逐例五项原始分数，再用现有 `experiment._metrics` 按目标日期等权汇总，使用 `probability_contrast` 比较概率列。固定±0.1对照由原价格概率在本次回顾中派生，保留其生成身份。报告同时包含逐例差值、移除单例后的汇总、买卖方向及目标涨跌构成；数据目录为 `data/research/action-case-review/`。

## 累计回顾动作案例

后续小批次可以使用共享入口，将已保存动作概率接到同一评分及敏感性检查：

```bash
.venv/bin/fund-research action-case-review data/research/YOUR_REVIEW/request.json
```

请求的字段如下。文件路径相对请求文件所在目录解析，文件字节须与所填SHA256一致。

| 字段 | 内容 |
| --- | --- |
| `evaluation_status` | 固定为 `development_reuse` |
| `selection_basis` | 本次案例集合的选择依据 |
| `probability_step` | 大于0且至多1的数值，与各例原协议一致 |
| `inputs` | 至少一个案例，各项具有唯一 `name` |
| 每项的 `result`、`case`、`protocol` | 三个对象，各有 `path` 与64位小写 `sha256` |
| 每项的 `provenance` | 至少一个同格式文件引用，保存原冻结、执行修订与审阅记录 |
| 每项的 `expected_method_id` | 审阅原执行绑定后取得的方法标识 |
| 每项的 `execution_history` | 原失败、重跑、数据暴露及修订说明 |

入口核对完成状态、动作与概率符号、基金日期、声明的训练界限，以及五列原始评分。原文件字节核验与调用者审阅的方法身份分别留存；历史页面版本、原执行绑定与基金关系的依据由 `provenance` 交接。旧案例的 `action_scope` 缺省值沿用 `fund_product`，两类代理保留实际对象及关联依据。结果带有 `action_context` 时，其动作、范围、对象、依据和时间口径须与案例一致。截止日期缺省或为 `null` 时采用基准日；显式日期按原日期格式和先后关系校验。

报告包含五列保存概率与本次派生的 `constant_shift_down/up`，恒定对照使用请求中的同一步长及 `[0,1]` 截断。整体评分按目标日等权；同日各基金分享当日权重。`per_case` 保存逐例差值，`leave_one_target_date_out` 每次移除整个目标日，单日期集合的剩余评分为 `null`。`changed_from_price` 分别计数概率改变的行与目标日期，阈值为绝对差大于 `1e-12`。同基金目标日出现多条预测时，先明确比较单位，再形成请求；原始材料继续保存。

此次计算只消费保存概率及上下文，拟合数为0。五列原分数按 `1e-8` 容差核对，适应已有JSON概率的序列化精度；缺失或冲突产生错误。新报告保存完整案例、协议、执行说明及代码指纹，四例验证方案见[入口验证协议](../config/action-review-entry-validation.toml)。

同一入口也接收 `annotated_outlook` 案例。协议与结果须声明相同 `signal_kind`；观点案例的 `annotation` 复用 `AnnotationInput`，绑定基金和证据，保存方法引用、理由、含明确对象的原句语境及关联依据。结果须含一致的完整 `outlook_context`、`annotation_field_used="polarity"` 和 `annotation_method_status="caller_supplied_reference"`。原句对应原文及历史时间可用性的核验由原执行资料交接。

旧观点协议的 `relation_basis` 可能是一段来源说明，回顾将该文字原样保存到行内的 `protocol_relation_basis_note`，以 `protocol_relation_basis_status="narrative_provenance"` 标明其身份。协议使用结构化列表时，列表须与案例一致；案例与结果中的关联依据始终使用结构化列表并相互核对。协议中的标注也通过同一 `AnnotationInput` 规范化，合法的可选默认字段保持等价，原句、对象和期限的实质差异产生错误。

观点方向支持−1至1的连续值，中性为0；同向和反向概率分别采用价格概率加减“步长×方向”，再截断至[0,1]。恒定对照始终采用完整步长。每行保留 `signal_kind`、`signal_value` 和 `signal_scope`，动作行继续携带买卖字段，观点行携带观点范围。

`by_signal_kind` 保存各类的案例名称、目标日期、目标涨跌构成与评分。每组在自己的日期集合上重新等权；同一天出现两类信号时，该日期会分别出现在两组中。整体权重仍按所有目标日期计算，整日移除同时移除该日所有类型的案例。同基金同目标日的多种信号需要先明确比较单位。五案例协议见[混合信号回顾](../config/mixed-signal-review.toml)。

## 研究单条观点方向

同一 `run_action_case_research.py` 入口现在也接收 `signal_kind="annotated_outlook"`。协议以该字段选择 `OutlookCase`，并显式填写 `outlook_scope`。取值为 `fund_product`、`sector_stock_proxy` 或 `tracked_index_proxy`。案例保存共同的基金、基准日、目标日、证据ID、原文哈希、来源时间、支持片段及时间假设，另附 `annotation` 和 `relation_basis`。

`annotation` 直接采用现有 `AnnotationInput`，包含基金、证据、方法引用、`polarity`、`panic_level`、`relevance`、理由及逐段 `contexts`。本入口要求 `polarity` 为−1至1之间的已知数值；0表示明确中性。`contexts` 至少包含一段，每段填写原句和对象，原句在绑定证据中逐字核对。基金及证据身份须与案例一致，关联依据须含有效文字。人工语义判断和方法登记状态由研究记录说明。

价格修正只采用 `polarity`，计算价格概率±0.1×方向并裁剪到[0,1]。完整标注随 `outlook_context` 保存，`annotation_field_used` 显示实际使用的字段，`annotation_method_status="caller_supplied_reference"` 说明方法引用的核验层次。中性值产生原价格概率，其他标注字段继续作为解释材料保存。

新冻结清单同时绑定 `src/fund_research/sentiment.py`，其余输入使用与动作案例相同的哈希读取、元数据预检、相邻净值检查、严格训练截止和120秒共享运行器。用相同的 `preflight --data-dir ...` 和 `run --data-dir ...` 命令执行，任务名为 `investment_signal_case`，结果的 `signal_kind` 区分观点与动作。

来源时间还支持 `YYYY年MM月DD日 HH:MM[:SS]`。原中文字符串与显式规范化字符串若同时存在，入口分别解析并核对同一时刻，保留原始值和时间角色。日期缺时分、相对时间及带时区字符串继续触发输入错误。历史显示时间采用 `displayed_time_archive_assumption` 时，原文版本和真实可用性保持待核验。

## 检查已审阅的风险表达案例

少量网页只有相对时间时，可用 `fund_research.market_risk_cases.evaluate_reviewed_cases(train_records, review_records)` 检查固定分类器。每条记录包含来源限定的字符串 `case_id`、可见 `text`、暂定 `label`（`absent/present/unresolved`）及可选 `source_date`（`YYYY-MM-DD` 或 `None`）。日期不是必填项，也不会被补造；结果明确标记 `temporal_validation=false`、`source_chronology=not_evaluated`。

使用前冻结原文、人工标签、出处、协议和代码。`prepare_cases` 检查两集合的ID及精确原文重叠，未知标签也参加检查；集合内相同正文保留，但ID不能重复。训练每类至少三条，审阅至少一条确定标签。未知标签不参与拟合或评分，在输出中保留其ID及覆盖数量。近似改写、同帖不同摘录及共同上游来源仍需人工核对，精确重叠检查不能证明独立性。

三个固定候选与原风险分类器相同，只有训练原文进入TF-IDF和分类器；理由、日期、来源和审阅标签不参与训练。输出逐例概率、混淆矩阵、Macro F1及Log loss，案例ID使用 `case_id`。大量负例时高准确率可能来自全判负类，先查看漏检和误报。只有一条正例不能估计稳定召回，更不能据此选阈值。

这是一项已审阅案例的开发诊断，不是按时间划分的验证。`market_risk.evaluate_transfer` 仍要求完整日期且训练早于评价；不得用本入口替代历史金融实验的截止检查。运行与失败保存复用既有 `run_attitude_research.main`；本轮实例在 `data/research/reviewed-risk-execution`，已完成目录不可重跑，没有模型导出或自动采用。

后续个人讨论诊断保存在 `data/research/personal-exit-small-batch`，仍使用原训练资料与参数，标签在输出前冻结。该批明确风险表达仍有漏检，不能把分类结果为 `absent` 的原文自动删除或排除出Codex审阅。分类准确率只描述所选语义案例，与基金涨跌评分分开报告。

## 研究脚本的结果可保存性检查

新研究脚本复用历史独占运行器时，将评价函数包裹为 `json_checked_evaluator(evaluate)`：

```python
from fund_research.research_output import json_checked_evaluator

result = runner.main(
    data_dir=DATA,
    loader=load,
    evaluator=json_checked_evaluator(evaluate),
    task_name="my_research",
    max_seconds=120,
)
```

其中`runner`仍为已有`run_attitude_research`，`DATA/load/evaluate`由新脚本定义。适配器只在原计算时限内检查返回字典能否以有限JSON数值和UTF-8保存；不能序列化的对象、NaN/Inf或非法编码在合并结果前抛出原异常，由运行器保存任务、方法、预算、耗时和错误。坏结果不作为完成候选保存；合法的部分失败结果仍沿用原行为，保留已完成候选。不要用`default=str`把结构问题变成文本，按含义显式使用`int(...)`或`model_dump(mode="json")`。

把`src/fund_research/research_output.py`及实际调用脚本纳入新方法冻结。旧脚本不会自动获得检查，已完成目录不得重跑或更新哈希。这个入口没有改写锁、时限、结果写入和防重跑规则，也不能保证磁盘故障或进程强制终止时留下失败文件。

## 回放已保存概率的模拟交易

`paper_replay.replay_saved_probabilities` 将已保存的逐基金、逐基准日概率交给现有模拟交易引擎。输入须覆盖完整共同面板，每条目标日期为配置中的下一开放日。函数先裁出基准起点至末目标日的净值，再逐日暴露当日及以前的数据；实际下载时间单独留存，历史可得时间采用显式晚间假设。

[当前三基金协议](../config/current-cohort-paper.toml)固定三组已有概率、0.55／0.45阈值、五个各10万元账户，以及原配置的费用和时延。研究运行子会话先按运行器要求写入 `data/research/current-cohort-paper/run/run-freeze.json`，再执行：

```bash
PYTHONPATH=src .venv/bin/python autoresearch/classic-261028-2237/run_current_cohort_paper_research.py
```

该运行器复用已有研究外壳；外层同时独占保存命令、真实起止、stdout、stderr和退出码，覆盖输入加载阶段失败。源码、协议、概率、净值和配置先核对字节哈希，现有运行记录阻止重复执行。新研究数据库位于 `run/replay/simulation/`，结果包含完整订单、权益曲线和期末待处理状态。模型训练次数为0，当前参数沿用冻结配置。

研究区间为2026年4月7日基准至9月30日目标。末日按已给净值估值，待确认及待到账事项保持当时状态。单位净值场景的历史分红、份额事件和临时申赎规则仍待完整核验，报告保留 `provisional`；实际总收益及前向策略贡献需进一步验证。原预测的日期切分与概率评分见[当前三基金研究](research.md#当前三基金的逐基金频率仍需保留为研究候选)。

## 前向预测与模拟账户

配置在 `config/forward.json`，基金为 003096、022653、023520；三个账户各以 100,000 元起始。20:30 运行 `.venv/bin/fund-research forward-cycle` 获取净值并登记频率预测及模拟订单；Codex 可在某只基金的舆情预测登记后，以 `.venv/bin/fund-research forward-apply METHOD_ID --fund-code 003096` 逐只交接，也可在三只预测齐备时使用不带基金参数的全量入口。同一目标日固定一种申请方式和一个方法。逐基金申请保存冻结预测、概率、动作和账户门限；截止后恢复已有申请，不创建新的申请。当前周期的初始行情仍要求三只基金齐全。`.venv/bin/fund-research forward-refresh` 更新净值、结算及估值，不生成新订单。刷新保存逐基金采集批次及版本交接；部分基金失败时，成功基金的已有订单及预测继续结算，受影响持仓估值为未知，本批暂停权益曲线，原完整行情快照保留。全部采集失败时，已有成交的确认、到账和登记分红仍按模拟规则推进，并返回采集错误。每日 20:30 预测和 08:30、22:30 刷新的两个 Codex 任务目前暂停；这些时间均为北京时间。休市只刷新，20:45 后不补造预测。操作细节见[前向运行 Skill](../.agents/skills/fund-research/references/forward.md)。

配置已打开逐建议影子模拟和日度监督。每条买入建议使用 1,000 元假设；卖出场景假设持有 100 份、持有 30 个自然日，成本基准为份额乘以截止当天已取得的净值。缺少符合截止条件的净值时，该卖出场景保持未知。上述参数独立于已有账户政策；只有后续运行会生成对应记录。

持有意图记录为持有，不生成影子买卖订单。周期切换前，系统核验旧周期并记录截止后买卖建议的未执行诊断；已有订单按原关联恢复，无法确认的状态保持未知。

影子库缺失时，账本单独保存绑定旧周期原始文件哈希、冻结配置及逐条意图的未知诊断，报告以 `missing_database_diagnostics` 展示；后续新库不会改变这条历史诊断。诊断记录不认证首次发现时间；账本出现不完整 JSONL 时暂停恢复并保留原件。

本地只读看板可用 `.venv/bin/python -m streamlit run src/fund_research/dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true -- --report data/forward/report.json` 启动，每 30 秒读取报告，地址为 `http://127.0.0.1:8501`。它展示数据源提供的日频净值；主机和 Codex 必须可运行才能执行计划任务。

逐建议每日反馈显示策略建议、最新估值日、关联批次的暂定价格变化与待核验原因；展开明细可查看各日记录和影子卖出假设。报告未包含该区块或来源核验失败时，页面会显示相应状态。

账户收益对照前逐基金列出最新净值所属日；缺失日期显示“未知”。下方行情时效表的获取时间对应各基金最新净值日期的记录，报告生成时间单独显示。页面只展示已取得数据的时间，不推断基金应在何时公布净值。

新生成报告的预测表包含账本原有预测理由和信息截止时间，便于结合概率理解当时依据。旧报告缺少这两个字段时显示“未记录”；下一次授权的正常报告更新会包含它们。

模拟假设 T+1 交易日确认、T+2 可赎回、T+7 交易日到账；按配置的原费率、无渠道折扣计算，I 类申购费为零仍待核实。实际申赎限制须另行核对；现金分红已有显式选择和登记入口，再投资与拆分尚未实现。账户规则冻结，不能通过静默修改配置重置账户。

前向报告的 `cycle_status` 描述最近保存周期，包含该周期的基准日、目标日、生成时间、固定截止、快照哈希、基线状态和舆情应用身份。`baseline_status=preparing/ready` 分别表示基线准备中／已完成；舆情状态从对应 `applications/目标日.json` 和账本预测绑定派生，使用 `baseline_preparing`、`awaiting_codex_forecasts`、`planned`、`applied` 或 `unknown`。`unknown` 附带具体错误。周期日期用于识别这份历史进度；`cycle-latest.json` 中旧的 `sentiment_status` 保留其创建时语义。

同一目标日重复 `forward-cycle` 会校验并复用冻结的快照、基准／目标日和截止。首次准备时先保存 `preparing`，窗口内恢复沿用既有订单幂等键，完成后变为 `ready`。下一目标日遇到过期的准备中周期时，先将其原始字节独占归档至 `cycles/目标日.json`，再保存新周期及归档引用；原预测和已存在订单继续保留。基线预测登记和逐笔订单提交分别检查固定截止；部分完成记录用于后续核查。`forward-apply` 使用该周期的冻结行情及完整准时预测，报告依据应用记录显示实际完成阶段。

新建或恢复 `planned` 舆情申请前，`forward-apply` 在账本锁内复核预测方法、直接证据及所引用快照依赖；失败保留已有订单和应用记录。在有效周期窗口内重试已 `applied` 的记录时，入口恢复摘要和报告，原订单保持不变。该检查核对读取时的本地记录，外部不遵循账本锁的文件修改仍须通过备份和审计处理。

实际运行交给用户的 Dot，在其云端电脑执行。开发主对话负责开发、审查和离线测试。`forward-apply` 核对基金、日期、截止、证据和行情 SHA256，舆情预测与同轮频率基线使用同一行情快照。校验通过后才创建应用记录和模拟订单。

新增预测直接引用的证据若声明了非空 `related_funds`，该列表须包含预测基金；空列表表示关联尚未声明。舆情快照中的证据沿用相同检查。标签由调用者提供，具体原文、资产对象及关联依据仍需审阅；已登记预测按原身份保留，相同请求继续返回原记录。

新增预测消费舆情快照时，账本还重新检查标注的逐字引文与绑定证据、标注及特征方法内容与其身份哈希。相同预测的幂等重试返回已登记记录；需要检查既有记录时可另行读取 `sentiment-report`，重试本身表示原记录已存在。

命名候选 `codex_context_bounded_adjustment` 的新预测及应用须绑定机器策略。使用已有方法登记入口同时保存以下三个文件：

```bash
.venv/bin/fund-research --data-dir data/forward/ledger method codex_context_bounded_adjustment \
  --file config/forward-sentiment-method.md \
  --file config/context-adjustment-policy.json \
  --file src/fund_research/context_adjustment.py \
  --hypothesis '以固定幅度检验Codex语境判断对同轮频率基线的增量'
```

新预测的 `context_adjustment` 例如 `{"baseline_prediction_id":"同轮同基金预测ID","delta":0,"support":"insufficient"}`。`support` 保存当前Codex的判断；程序核对基线记录、方法身份、信息时间、基金、日期、期限、快照、允许步长及最终概率。方向支持不足时步长为0，最终值仍执行 `[0.01,0.99]` 截断。可复用 `context_adjustment.read_policy/adjusted_probability` 计算结果，理由保留原文依据。其他候选方法可通过绑定同名策略文件采用这套契约，也可继续使用通用预测结构。

原自然语言方法版本和历史预测继续保留；相同请求返回已登记预测。新预测使用新增策略后产生的新方法ID，原无策略记录的契约状态仍由原方法文本解释。程序校验覆盖数值与记录关系，方向支持的语义判断及其预测效果继续由来源审阅和后续评估验证。

分红与拆分的实现边界见[事件处理设计](paper-events.md)。`PaperStore.confirmed_units_at` 可只读重建历史收盘确认份额及订单依据；未决订单导致无法确定时拒绝计算。它尚不产生分红现金或再投资份额，不解除收益暂定状态。

`PaperStore.register_cash_dividend` 可为显式配置现金分红的研究账户登记核验后的公告与份额，再由 `advance` 推进应收和模拟到账。`register_cash_dividend_batch` 将多个账户的登记放入同一事务，任一失败全部回滚。接口字段、截止时间和旧净值保护见上述设计。

对三个已有前向账户，先用 `forward-distribution-status` 检查原政策哈希和选择；`schema cash-election` 给出选择JSON格式，`forward-elect-cash PATH` 保存一次性、生效日15:00前的现金分红选择。`schema cash-dividend` 给出公告格式，核验原件后用 `forward-register-dividend PATH` 原子登记三个账户，后续 `forward-refresh` 推进应收与模拟到账。这些显式入口不下载公告、生成订单或改写初始政策；错误数据库路径不创建空库。[完整说明](paper-events.md#旧账户选择与前向登记)列出范围及重试行为。三个前向模拟账户已于2026-11-07登记11月9日起的现金分红选择，原政策、资金、订单及历史曲线保持不变，详见[方案与执行证据](forward-distribution-rules.md#本次执行结果)。

## 记录前向采集覆盖

`schema collection-plan` 和 `schema collection-review` 输出输入结构。先登记评价计划和采集方法，采集方法文件应写明查询范围、预算、语义与基金关联的判断规则；然后在评价开始前通过 `collection-plan PLAN.json` 固定一个基金目标日、信息截止及有序查询槽位。每个槽位填写实际查询和审阅结果位置上限；不同槽位可以使用相同查询。计划不启动搜索。

按计划采集时，`search-run` 使用同一采集方法 ID 登记每次实际调用。审阅者通过 `collection-review REVIEW.json` 指定已完成的槽位、检索 ID、实际审阅的零基结果序号、观点标注、原句、基金关系依据，以及完成声明或缺口。审阅须在计划的信息截止前登记。相同 URL 的不同结果位置和独立证据均保留；一个证据的多个标注版本只能选择一个。前向材料发布时间可未知，获取及登记时间仍须满足截止。

检索须在评价计划开始时或之后发起。`prepare-web-capture` 生成的单查询参数 JSON 可与槽位的原查询文本匹配，查询参数及原文仍按实际调用保留。多查询合并返回可作为一个完整参数槽位使用，不能将返回位置自动分配给其中某一查询。已知网页搜索封装通过原有解析器检查原始返回与结果清单；`source_audits` 分别报告匹配、不匹配、无法核验或其他格式自报。已知封装无法核验或清单不匹配时覆盖状态保持不完整；`slot_saturated` 表示可见结果数达到槽位上限，不代表搜索引擎收录范围。

正文由独立页面调用取得时，先用同一采集方法登记单次 `open`，并通过 `prepare-web-evidence` 登记页面摘录。观点的 `opened_page` 指明已审阅发现槽位及结果序号、页面来源序号和半开行区间；程序核对搜索结果 URL、直接打开参数、页面 URL、原始返回、摘录、方法和时间链。直接打开发现 URL 时，可在 `opened_page.url_equivalence` 显式记录 `discovery_url`、`open_url`、`page_url` 和 `reason="url_equivalent"`，关联仅非 ASCII UTF-8 路径编码不同的页面；其他 URL 成分保持一致。重定向、工具内部引用 ID 和多页面调用须另行核验并保留缺口。已登记页面的改写摘要声明会随原摘录核对，实际正文完整性继续由审阅者判断。

结果中的 `views_present` 表示已选择观点，`reviewed_no_views` 表示声明完成的范围通过检查且无选中观点，`incomplete` 表示范围不足且无选中观点。`coverage_complete` 独立显示范围是否完成，因此有观点仍可能覆盖不足。完成范围由事先登记的槽位、结果上限、实际检索状态及审阅声明共同限定；程序无法认证人工审阅、网页真实性、作者身份或语义判断，也不推断全网观点比例。后续材料继续按真实时间登记；当前入口只接受截止前的审阅，不回写旧记录。

预测登记后可执行 `collection-compare REVIEW_UUID PREDICTION_ID`，检查计划位置、候选方法、截止、审阅时序与观点证据 ID 包含关系；`aligned` 只汇总这些字段检查。`annotation_snapshots` 逐条列出审阅标注所在的预测声明快照、未被快照引用的标注及快照中的其他标注，并以单独状态表示全部、部分、均未引用或没有审阅观点；没有声明快照时，审阅标注在缺失清单中。该检查复用账本的快照内容、方法、时间与哈希校验，并要求快照登记不晚于预测登记，损坏时直接报错。快照引用描述账本依赖关系，算法是否实际读取特征须另行核对。三项入口使用 `--data-dir` 选择账本，不自动生成预测、特征或订单。

## 查看逐条模拟建议

前向策略在生成频率或舆情订单前，将每只已有预测转换为买入、卖出或持有意图，并在模拟账户中保存 `advices`。每条意图保留预测 ID、基金、目标日、概率、截止和稳定请求键；结果标记 `submitted`、`hold`、`blocked` 或等待处理。`submitted` 关联已有订单 ID；持仓、可用份额、资金、未决订单、交易关闭及截止等受阻原因与该意图一起保存。买入持有对照账户沿用原流程。

订单提交与意图结果分两次事务；中断时按同一请求键及基金、方向、日期和预测身份恢复。刷新先在本地恢复已提交关联和过期意图，再获取行情；未完成基线周期还会在核对冻结快照与方法后补记已保存预测的意图。过期意图记录实际恢复时间，已提交订单保持原身份。报告可展示逐建议暂定价格观察及独立影子模拟；认证净收益依赖公司行为覆盖核验。

`.venv/bin/fund-research forward-shadow-daily-cases --live-config config/forward.json` 将已有影子建议的日度观察归档为独立研究样本。买入样本使用持仓价格盈亏，卖出样本使用卖出与继续持有的价格差；版本、来源及写后标签时间随案例保存。影子假设和公司行为覆盖保留未核验状态，影子案例不计入主账户完成交易胜率。

`.venv/bin/fund-research forward-shadow-learning --action buy --horizon 1 --live-config config/forward.json` 为指定买卖方向和开放日期限准备影子样本及逐日期隔离折。`--action sell` 使用卖出相对持有的价格效果；样本不足时输出 `insufficient_data`。每折清除尚未可用的标签、重叠收益区间和共享来源，保留不同记录中的重复正文。

`.venv/bin/fund-research forward-shadow-research --action buy --horizon 1 --live-config config/forward.json` 在上述隔离折上评价非 LLM 数值、文本候选及同日期频率基线；卖出使用独立的 `--action sell`。输出标记影子假设、期限和样本质量，并在拟合后重验输入；结果用于开发观察。

### 本地交易案例开发评价

`forward-trade-research` 读取既有前向配置和策略账户，核验并归档当前模拟交易案例，执行非 LLM 候选的开发折评价。账户必须显式指定，可多次传入：

```bash
uv run fund-research forward-trade-research --account frequency --account sentiment --n-splits 2 --min-train-samples 4
```

研究入口在执行期间持有原目录句柄，并在取得账本锁后及读写前检查目录设备号与 inode，以检测目录身份变化；平台不支持打开目录句柄时该入口明确报错。文件锁协调遵守项目锁约定的进程；其他进程绕过该锁并同时替换目录时，文件锁不提供原子防替换保证。

输出包含案例版本、输入和源码指纹、开发折结果及状态。`insufficient_data` 表示数据不足。`failed`、`partial` 和 `stale` 以非零退出码保留原因。命令追加案例与研究归档，开发分数用于候选研究，未来日期验证单独执行。实际运行交给用户的 Dot。

`forward-signal-supervision` 只读展示已冻结研究信号与指定模拟策略账户的批次关联。显式指定 `--account frequency` 或 `--account sentiment`；账户参数可重复。输出区分来源重叠、模型概率与策略使用状态，未买入、持有及待到账保持未知标签。

公司行为覆盖的可信核验仍在建设中。该研究监督入口的已清仓批次目前以 `coverage_verification_unavailable` 标为未解决。舆情策略的暂定账本胜率可通过下方 `forward-provisional-decision` 查看。

`forward-provisional-trade-research` 使用舆情账户的模拟账本暂定收益构造案例，并复用既有时间隔离折与非 LLM 候选：

```bash
.venv/bin/fund-research forward-provisional-trade-research --live-config config/forward.json --n-splits 2 --min-train-samples 4
```

入口保存案例版本、标签写后时间、输入和环境指纹、逐折评价与暂定标签质量。持仓区间从买入执行日开始；训练完成后重验账户和案例版本。`insufficient_data` 表示暂时缺少足够样本；`failed`、`partial` 和 `stale` 返回非零状态。研究结果用于开发候选评价，正式策略切换另行接线。

研究状态为 `completed` 后，可使用返回的 `run_id` 按开发策略选择候选：

```bash
.venv/bin/fund-research forward-provisional-select --run-id <研究运行ID> --live-config config/forward.json
```

该命令复用 `config/trade-candidate-development-policy.json`，重建输入及开发折，重算候选并与同案例日期等权频率基线比较。结果目标是已结清且收益非零的模拟买入最终净盈利概率；选择结果用于未来观察，独立于次日净值涨跌预测和账户交易胜率。

选择结果包含非基线候选时，可登记模型并检查其训练案例：

```bash
.venv/bin/fund-research forward-provisional-publish --run-id <研究运行ID> --live-config config/forward.json
.venv/bin/fund-research forward-provisional-models --live-config config/forward.json
.venv/bin/fund-research forward-provisional-model-status <模型ID> --live-config config/forward.json
```

登记复用现有 sklearn Pipeline 与内容寻址存储，固定训练案例、收益预测目标、策略和方法身份。新增案例可继续积累；历史训练案例被修订时，状态检查会标出变化。模型登记完成后，未来信号和策略切换由后续流程处理。

已有模型及当轮已冻结舆情预测时，可登记未来模拟收益信号：

```bash
.venv/bin/fund-research forward-provisional-profit-signal --model-id <模型ID> --intent-id <预测意图ID> --prediction-id <预测ID> --live-config config/forward.json
```

输出分别保留 `net_profit_probability`、原始 `nav_p_up` 和训练频率基线，并固定模型、输入和写后时序。信号用于独立的未来收益比较；策略切换采用后续的独立评价。

`.venv/bin/fund-research forward-provisional-future-evaluation --live-config config/forward.json` 对已结清模拟买卖关联的未来信号进行日期等权配对评价，比较模型与同案例的冻结频率基线。持有、未成交、待到账、零收益及关联未知分别展示；这项评价和主账户 20 笔交易提醒分别统计。

### 双臂模拟比较

使用 `.venv/bin/fund-research schema provisional-comparison` 查看协议字段。`forward-paired-prepare` 按 `config/provisional-comparison-defaults.json` 和现有开发筛选策略准备下一份协议；符合条件的模型或唯一方法尚未登记时返回 `waiting`。默认比较窗口为 180 个自然日，每臂本金总计 100,000 元，按基金代码分配到分。窗口中的协议沿用已绑定模型。协议固定配置中的基金和规则、各基金预算、NAV 方法、已登记模型、未来窗口、动作门槛及评价范围。命令如下：

```bash
.venv/bin/fund-research forward-paired-prepare --live-config config/forward.json
.venv/bin/fund-research forward-paired-list --live-config config/forward.json
.venv/bin/fund-research forward-paired-initialize policy.json --live-config config/forward.json
.venv/bin/fund-research forward-paired-action PROTOCOL_ID --intent-id INTENT_ID --prediction-id PREDICTION_ID --signal-id SIGNAL_ID --live-config config/forward.json
.venv/bin/fund-research forward-paired-apply PROTOCOL_ID DECISION_ID --live-config config/forward.json
.venv/bin/fund-research forward-paired-refresh PROTOCOL_ID --live-config config/forward.json
.venv/bin/fund-research forward-paired-evaluation PROTOCOL_ID --live-config config/forward.json
.venv/bin/fund-research forward-paired-cases PROTOCOL_ID --live-config config/forward.json
```

`forward-paired-list` 展示已登记协议、窗口、账户绑定和待结算状态；自定义协议可通过 `forward-paired-initialize` 在窗口开始前登记。逐基金按协议中的代码顺序申请；汇合后资料缺失的基金可用 `forward-paired-skip PROTOCOL_ID FUND_CODE TARGET_DATE REASON` 固定跳过原因。收益信号缺失或模型不可用时省略 `--signal-id`，比较臂回退 NAV 动作。已冻结的动作在申请前因依赖失效或截止而无法执行时，`forward-paired-abandon PROTOCOL_ID DECISION_ID` 保留原动作和原因，并让后续基金继续处理。刷新命令使用最近一次 `forward-refresh` 报告保存的已有净值批次；两臂和共同批次在同一事务推进。评价命令读取已保存批次，计算两臂权益、收益和回撤；缺少有效观察时保留未知状态。双臂属于独立模拟账户，主账户交易胜率保持独立。

新自动协议会在窗口开始前登记清算计划和条款，默认选择逐批清算。自定义协议可通过 `forward-paired-register-liquidation PROTOCOL_ID` 固定全仓条款，`forward-paired-liquidation-terms PROTOCOL_ID` 显示状态；到期后 `forward-paired-liquidate PROTOCOL_ID` 提交独立模拟赎回，后续刷新推进成交和到账。可用 `--redemption-status-file` 提供逐基金 `open`、`closed` 或 `unknown` 状态；未提供时按协议冻结的模拟规则处理，须在运行记录中说明公告核验情况。无条款的历史协议保留 `legacy`。清算后的最终比较仍在开发，准备和发现命令用于离线验证及已登记协议的维护。

自定义未来协议也可在开始前选用逐批清算：`forward-paired-register-lots PROTOCOL_ID` 固定条款，`forward-paired-lot-terms PROTOCOL_ID` 读取，`forward-paired-liquidate-lots PROTOCOL_ID` 按 FIFO 为每批分别申请赎回并等待到账后继续。两种条款只能选择一种；每批以实际模拟成交日的净值和持有期计算费用。逐批清算的案例审计仍在开发。

`forward-paired-cases` 审计两臂逐笔买入、FIFO 卖出、费用和到账，并核验订单与每日决策的关联。已结清、持有、待到账与关联未知分别显示；结果用于配对模拟研究。

`forward-paired-terminal PROTOCOL_ID` 在两臂持仓、订单和已登记分红均完成后，核对现金与费用并计算清算后的各臂净收益和差额；待到账或证据不足分别保持 pending 或 unknown。该结果与窗口内权益曲线、主账户胜率分别统计。

### 固定期限双臂研究接口

使用 `schema fixed-horizon-paired` 查看策略字段。自动准备读取固定期限未来评价和基金配置，事前登记通用载体、v2 逐批清算条款和固定策略；手动登记使用与影子评价匹配的 NAV 方法、基金规则和结束日。当前执行器仍在验证，未就绪时返回 `waiting`。这些命令供开发与离线验证使用。

```bash
.venv/bin/fund-research forward-fixed-paired-prepare --live-config config/forward.json
.venv/bin/fund-research forward-fixed-paired-list --live-config config/forward.json
.venv/bin/fund-research forward-fixed-paired-register PROTOCOL_ID policy.json --live-config config/forward.json
.venv/bin/fund-research forward-fixed-paired-action PROTOCOL_ID FIXED_POLICY_ID --intent-id INTENT_ID --prediction-id PREDICTION_ID --live-config config/forward.json
.venv/bin/fund-research forward-fixed-paired-skip PROTOCOL_ID FIXED_POLICY_ID FUND_CODE TARGET_DATE REASON --live-config config/forward.json
.venv/bin/fund-research forward-fixed-paired-apply PROTOCOL_ID FIXED_POLICY_ID ACTION_ID --live-config config/forward.json
```

策略事件的 `record_id` 是 `FIXED_POLICY_ID`，动作事件的 `record_id` 是 `ACTION_ID`。有效 v2 评价信号用于冻结的买入门控；信号缺失时按策略中固定的回退规则处理。跳过与动作按基金、目标日和策略互斥。已登记账户可继续使用 `forward-paired-refresh`、`forward-paired-cases`、`forward-paired-liquidate-lots` 和 `forward-paired-terminal` 查看或推进对应模拟记录。

通用 v2 载体在窗口前使用独立晋升研究政策。自动准备读取 `config/fixed-horizon-promotion-defaults.json`，结合载体冻结的阈值，先固定自动计划再登记政策与评价实现；已有计划始终沿用原阈值、最小提前量和评价器身份。手动登记的 `thresholds.json` 完整填写与载体一致的 `min_completed`、`min_dates`、`min_excess_return`、`max_drawdown`、`max_unknown_fraction`，以及事前指定的 `min_opportunities`、`min_opportunity_dates`、`max_single_loss`。登记政策后再事前绑定评价实现；两者均使用实际观察时间。评价器尚未就绪时绑定返回等待状态。

```bash
.venv/bin/fund-research forward-fixed-promotion-v2-prepare PROTOCOL_ID FIXED_POLICY_ID --live-config config/forward.json
.venv/bin/fund-research forward-fixed-promotion-v2-register PROTOCOL_ID FIXED_POLICY_ID thresholds.json --live-config config/forward.json
.venv/bin/fund-research forward-fixed-promotion-v2-read PROTOCOL_ID PROMOTION_ID --live-config config/forward.json
.venv/bin/fund-research forward-fixed-promotion-v2-bind PROTOCOL_ID PROMOTION_ID --live-config config/forward.json
.venv/bin/fund-research forward-fixed-promotion-v2-binding PROTOCOL_ID BINDING_ID --live-config config/forward.json
.venv/bin/fund-research forward-fixed-promotion-v2-evaluate PROTOCOL_ID PROMOTION_ID BINDING_ID --live-config config/forward.json
```

政策和绑定分别使用返回事件的 `record_id`。评价保留每只基金与目标日的完整机会、缺失和跳过，输出账户现金变动、逐批利润及已核验的数值舍入差。结果是本机模拟研究，独立时间、外部来源和历史数值上下文各按实际证明状态报告。

旧模型载体完成固定期限配对策略登记后，可在策略窗口开始前登记原版本本机晋升评价口径。`PROTOCOL_ID` 是受控配对载体身份，`FIXED_POLICY_ID` 是已观察固定期限策略事件的 `record_id`：

```bash
.venv/bin/fund-research forward-fixed-promotion-register PROTOCOL_ID FIXED_POLICY_ID --live-config config/forward.json
.venv/bin/fund-research forward-fixed-promotion-read PROTOCOL_ID PROMOTION_ID --live-config config/forward.json
.venv/bin/fund-research forward-fixed-promotion-evaluate PROTOCOL_ID PROMOTION_ID --live-config config/forward.json
```

登记结果的 `event.record_id` 为 `PROMOTION_ID`。协议沿用载体事前冻结的收益差、回撤、缺失比例和样本门槛，计算完整基金与开放日机会窗口，并按不同目标日统计时间组。候选净收益须严格超过基线且达到冻结收益门槛；完整回撤需要每个预期估值日可比。结果属于本机模拟研究，来源、公司行为及独立时间的认证状态分别保留；登记和评价均不改变主账户。当前固定执行器逐笔案例适配尚未完成，窗口结束后的评价返回 `waiting` 及对应原因。

### 固定期限共同影子场景

`forward-counterfactual-prepare` 按 `config/shadow-counterfactual-defaults.json` 准备未来无模型计划；默认窗口为 180 个自然日，持有 10 个基金开放日，基金及每次模拟金额来自前向配置。使用 `schema counterfactual-protocol` 查看绑定模型的固定期限观察协议，使用 `schema counterfactual-cold-protocol` 查看无模型冷启动协议；自定义计划可在窗口开始前以 `forward-counterfactual-register policy.json` 登记，再用 `forward-counterfactual-plan PLAN_ID` 读取事前证明。`forward-counterfactual-list` 展示协议窗口、场景和待推进状态。对符合协议的准时 NAV 买入预测，使用 `forward-counterfactual-create PLAN_ID --intent-id INTENT_ID --prediction-id PREDICTION_ID` 建立独立场景；绑定模型的协议可通过 `--signal-id` 记录已有收益信号，信号缺失的预测也可纳入。每次净值刷新后，`forward-counterfactual-refresh SCENARIO_KEY --redemption-status 状态` 使用最近的已保存批次推进买入、固定期限退出、确认及到账；状态可为 `open`、`closed` 或 `unknown`，需依据实际公告记录。

`forward-counterfactual-audit SCENARIO_KEY` 检查影子场景的净值来源、成交、费用、剩余份额和资金，并将按期到账后的暂定净利作为固定期限观察结果。`forward-counterfactual-archive SCENARIO_KEY` 保存审计版本及实际写后确认；中断留下未确认版本时，可用 `--fresh-review` 重新审计并记录新的实际确认时间。`forward-counterfactual-cases --training-cutoff 带时区的时间` 读取严格早于该截止时间确认、当前仍可核对的正负案例；`forward-counterfactual-research PLAN_ID --training-cutoff 时间` 进行本地候选开发评价。将评价保存后，可通过 `forward-counterfactual-publish 评价文件 --plan-id PLAN_ID --training-cutoff 时间` 复核并登记符合冻结门槛的候选，以 `forward-counterfactual-model-status MODEL_ID` 检查其状态。场景的固定期限净盈利与现有模型预测的主账户最终净盈利是两个不同目标；独立未来验证和自动晋升仍在开发。

`forward-counterfactual-signal PLAN_ID --intent-id INTENT_ID --prediction-id PREDICTION_ID` 记录独立未来观察机会；可选 `--model-id MODEL_ID` 生成固定期限收益概率。`forward-counterfactual-signals` 列出机会、准时状态及失败原因。当前信号的模型选择时间尚未认证，结果用于研究；未来评价需另行固定模型选择和评价窗口。

`forward-counterfactual-evaluation-prepare` 按 `config/shadow-counterfactual-evaluation-defaults.json` 为可用固定期限模型准备未来评价，`forward-counterfactual-evaluation-list` 列出已有窗口。也可用 `schema counterfactual-evaluation` 查看协议，按需通过 `forward-counterfactual-evaluation-register policy.json` 在开始前固定模型、计划和基线。`forward-counterfactual-evaluation-plan ID` 读取协议，`forward-counterfactual-coverage ID` 展示基金和开放日的预期窗口及逐层覆盖；`forward-counterfactual-evaluation-signal ID --intent-id INTENT_ID --prediction-id PREDICTION_ID` 记录事前协议绑定的信号。`forward-counterfactual-score ID` 对可核验的相同信号和到账案例计算日期等权评分；事前绑定信号结果位于 `signal_versions.v2`，覆盖缺口及来源状态单列。当前评价属于暂定研究结果，策略推广仍在开发。

```bash
uv run fund-research forward-signal-supervision --account frequency --account sentiment
```

入口读取现有前向数据库和账本，文件锁可创建锁文件。目录身份检查与文件锁协调遵守项目锁约定的进程；研究信号输出用于开发监督。

### 管理人公告发现

显式指定管理人、基金、页码、预算和输出目录，入口按页保存原始响应并报告解析状态。实际采集由 Dot 协调，覆盖和份额适用性保持待核验。

```bash
uv run python -m fund_research.official_announcement_cli --site huaan --fund-code 022653 --page 1 --output-dir data/research/official-notices --max-pages 1 --total-seconds 30 --page-seconds 20 --max-bytes 1048576 --connect-timeout 5 --read-timeout 10 --user-agent 'Mozilla/5.0'
```

支持 `huaan`、`bosera` 和 `zofund` 对应的已配置基金。采集期间生成独立原件记录；持久化失败时状态为未知，覆盖结果始终为 `unknown`。

`forward-publish-model` 对已有研究运行按本地 JSON 策略文件拟合并登记开发候选；显式账户集合须与该研究冻结的账户集合一致：

```bash
uv run fund-research forward-publish-model --account frequency --run-id <研究运行ID> --policy-file <策略JSON路径>
```

`forward-freeze-signal` 使用已登记模型冻结指定前向预测的开发概率，账户集合须与模型关联研究一致：

```bash
uv run fund-research forward-freeze-signal --account frequency --prediction-id <预测ID> --policy-file <策略JSON路径>
```

这两个命令由用户显式执行，使用既有配置及账户。信号截止后可读取已有 `frozen_history`；没有事前记录时返回错误。信号入口在推理前和写入前持周期锁核对模型和账户范围；推理在锁外执行。

`forward-model-evaluation` 只读评价指定账户的冻结前向研究信号，按目标日期等权输出模型指标、训练基线及未完成、来源重叠和未知等排除数：

```bash
uv run fund-research forward-model-evaluation --account frequency --account sentiment
```

该结果是开发阶段模型观察；模拟交易胜率使用单独的交易账本口径。

开发候选筛选可显式使用 `config/trade-candidate-development-policy.json`：配对开发折外样本至少 20 笔、至少 10 个目标日、正负标签各至少 5 笔；相对同例日期等权频率基线的 Brier 分数改善至少 0.01。候选按改善幅度选择，幅度相同时依次选择 `numeric_logistic`、`char_tfidf_logistic`。该策略在研究前固定，属于暂定开发筛选；前向测试和模型推广使用独立依据。模拟交易胜率采用单独的交易账本口径。

`forward-daily-decision` 读取一个指定策略账户，输出日常候选提醒门槛和覆盖状态：

```bash
uv run fund-research forward-daily-decision --account frequency
```

当前公司行为覆盖保持待核验，输出 `notify: false`；命令只读账户和账本，并通过项目文件锁协调访问。

`forward-provisional-decision` 使用舆情账户的已到账模拟买卖、逐笔冻结证明与当前申请记录，输出完整审计和暂定胜率：

```bash
.venv/bin/fund-research forward-provisional-decision
```

`decision.sample` 单列已完成、持有、待到账和关联未知的批次；已完成且成功关联的买入批次计一次，模拟净盈利为成功，零收益计入分母。至少 20 笔且盈利数严格超过一半时，`provisional_alert_eligible` 为 `true`。`audit` 保留买卖订单、预测和周期的关联身份及逐笔原因，供复核和保存。公司行为覆盖、来源和独立时间等状态保留在 `limits`；`alert_authorized` 描述正式认证口径，当前为 `false`。此只读命令输出决策。文件锁按需创建锁文件。

将当前观察写入本地提醒事件库，并列出待处理事件：

```bash
.venv/bin/fund-research forward-provisional-alert-refresh
.venv/bin/fund-research forward-provisional-alert-ack <事件ID>
```

首次达到暂定门槛时生成事件，连续达标复用待处理事件。调用方处理事件后可按 ID 确认，重复确认保持幂等；确认只记录调用方已处理，`delivery_status` 保持 `unknown`，用户送达结果由实际投递渠道确认。历史批次修订生成更正事件。`forward-shadow-paid-research-cycle` 的 `workflow_alert` 阶段也会执行检查并返回 `pending_events`；运行会话负责交接和通知。提醒日程接入仍在开发。

### 日常研究交接

Terra 运行子会话可在基线周期完成后登记一次交接计划。预算文件是包含 `search`、`open`、`read` 三个非负整数的 JSON；这些上限统计已登记交接的调用。计划使用现有配置中的基金和周期，核验快照及频率基线：

```sh
.venv/bin/fund-research forward-handoff-plan path/to/budget.json
.venv/bin/fund-research --data-dir data/forward/ledger search-run path/to/search-run.json
.venv/bin/fund-research forward-handoff-capture PLAN_ID SEARCH_RUN_ID path/to/raw.txt search
.venv/bin/fund-research forward-handoff-status PLAN_ID
```

`search-run` 输入可由 `prepare-web-capture` 生成；`raw.txt` 保存账本 `raw_response` 的完整 UTF-8 字节。独立调用分别登记；同一 SearchRun 和原件的重试复用已有记录。失败及迟到状态保留。摘要分别列出登记证据、来源文件当前状态和预测依赖；来源声明与证据语义由运行子会话核对。`historical_or_unknown` 表示计划与当前周期的关系未能确认为当前周期。正式预测和模拟建议仍使用已有 `forward-apply` 校验。交接命令只使用已有前向目录与账户，由原生 Terra 子会话决定工具调用。

### 广域采集派发与汇合

现有 handoff 计划可分配给多个原生 Terra 子会话。计划 JSON 指定 `handoff_plan_id`、`output_root`、带时区的 `information_cutoff` 和 `join_deadline`，以及 `workers` 列表；每个 worker 指定唯一 `worker_id`、开放文本 `scope`、`output_dir` 和 `budget`（包含非负整数 `search`、`open`、`read`）。各输出目录须位于根目录下且互不重叠，总预算须在 handoff 预算内。范围可以随发现扩展，重复来源保留。

```bash
.venv/bin/fund-research forward-collection-plan plan.json --live-config config/forward.json
.venv/bin/fund-research forward-collection-result result.json --live-config config/forward.json
.venv/bin/fund-research forward-collection-summary DISPATCH_ID --live-config config/forward.json
```

结果 JSON 包含 `dispatch_id`、`worker_id`、`status`、`started_at`、`completed_at`、`usage` 和 `capture_ids`；失败或超时附 `error`。时间采用带时区格式，未知用量及失联时间使用 JSON `null`。材料须先通过 `forward-handoff-capture` 登记。汇合分别报告预算一致性、汇合截止和信息截止；迟到原件保留供后续研究。三个命令管理计划和记录；原生子会话的派发由 Codex 执行。

汇合逐条返回 `worker_report_status`：`reported_before_cutoff` 表示报告的写后观察发生在信息截止前，`reported_after_cutoff` 表示观察发生在截止后，`report_observation_missing` 表示报告已有引用但写后观察缺失，`unreported` 表示已有采集登记但子会话结果未引用。发现遗漏时，在仍可操作的时间内核查交接；预测材料继续以 `prediction_input_status` 和实际截止为准。

冻结输入包前运行 `.venv/bin/fund-research forward-collection-preflight DISPATCH_ID input.json --live-config config/forward.json`，使用与 `forward-sentiment-input` 相同的请求和附件预检逐条证据、完整快照依赖及既有输入身份。冻结后可运行 `.venv/bin/fund-research forward-collection-input-audit DISPATCH_ID BUNDLE_ID --live-config config/forward.json`，复核证据、SearchRun、原件与写后时点。直接资料可重复传入 `--direct-evidence EVIDENCE_ID`；其来源标为调用方声明。两项检查输出本地关联状态，来源真实性与独立时间保持未知。

### 逐基金只读观察

`fund-research forward-daily-observation 2026-11-19 --live-config config/forward.json` 按配置列出指定目标日的冻结基础预测和研究信号状态。逐条展示不同方法的预测，同一基金同一方法存在多条记录时标记冲突。分别展示账本记录的 late、按发布时间和期限计算的 derived_late 及二者一致性。快照 `hash_matches` 表示当前文件与记录的哈希一致。训练标签公司行为覆盖保持 `unknown`，专库证明显示 `not_connected`，结果的 `execution_authorized` 为 false。该入口使用既有前向账户和账本的只读会话；FileLock 会按需创建周期和账本锁文件。

### 离线解析证监会公告查询原件

已保存的响应字节与同次请求元数据可交给离线入口，基金代码由调用者显式提供：

```sh
.venv/bin/python -m fund_research.csrc_discovery_cli path/to/open01.body path/to/open01.json --fund-code 003096
```

元数据使用已保存记录的 `method`、`status`、`url`、`parameters`、`completed_at` 和 `sha256` 字段。入口校验成功 GET、原件哈希及请求代码，输出 JSON；`position` 是零基页内位置，缺失链接与空字符串分别保留。代码关联为待核验候选，来源真实性、覆盖及公告份额适用性保持未知。

### 离线核对证监会候选与公告原件

`.venv/bin/python -m fund_research.csrc_candidate_review_cli --schema` 输出 JSON 输入结构。准备输入文件后执行：

```sh
.venv/bin/python -m fund_research.csrc_candidate_review_cli path/to/review-input.json
```

输入示例中的路径使用绝对路径，哈希替换为对应文件的 SHA256：

```json
{"manifest_args":{"capture":{"metadata":{"path":"/path/open.json","sha256":"<sha256>"},"body":{"path":"/path/open.body","sha256":"<sha256>"}},"query_code":"123456","target_share":{"fund_code":"654321","share_class":"I"},"mapping_evidence":[{"path":"/path/mapping.pdf","sha256":"<sha256>"}]},"position":0,"reviewed_at":"2026-11-18T12:00:00+08:00","announcement":{"file":{"path":"/path/announcement.pdf","sha256":"<sha256>"},"url":"https://example.org/announcement.pdf","observed_at":"2026-11-18T11:00:00+08:00","location":"page 1"},"share_location":"page 2","association":"调用方填写关联依据"}
```

入口输出声明、原件引用、人工审阅准备度和缺口；时间仅比较调用方声明的先后顺序，关联、份额适用性与覆盖保持待核验。结果输出至标准输出，入口不写账本。

`inspect-web-response` 可从来源引用元数据行提取唯一的 `Source: open(...)` 与 `Redirected to URL`，在该来源的 `tool_reported_redirect` 中保留原行、字符区间及哈希。它描述工具报告；HTTP 状态、Location 和逐跳链仍需独立证据。正文中的同样文字保留为正文，证据来源身份沿用原有校验。

### 按声明时间回放预测研究反馈

```bash
uv run fund-research forecast-research-feedback 2026-11-18T15:00:00+08:00
```

参数为显式带时区的 `as-of`。报告按账本声明时间选择预测和结算版本，历史持久化时间为 `unknown`；同一声明时间的结算按 JSONL 追加顺序选择。结算版本链出现声明时间回拨时，该案例的时间顺序标为 `unknown`，结算保持待核验。入口只读，并检查完整版本链；未来版本存在断链或其他链损坏时也会拒绝报告。零涨跌归为 `not_up`，同时在汇总中单列。

### 审计实验标签时间

```bash
uv run fund-research audit-label-times data/label-times.csv \
  2026-11-18T14:00:00+08:00 2026-11-19T18:00:00+08:00 \
  --n-splits 3 --test-fraction 0.2
```

三个位置参数依次为样本 CSV、模型选择截止 `selection_cutoff` 和评价时点 `as_of`，时间须带时区。CSV 包含 `sample_id`、`fund_code`、`base_nav_date`、`target_nav_date`、`prediction_cutoff`、`label_observed_at`、`label_recorded_at`。基金代码按字符串读取；样本身份和基金日期组合须唯一。预测截止的上海日期须处于基准日至目标日前；选择截止须不早于开发预测截止，且不晚于最早测试预测截止。

报告按基准日期分组，沿用开发折、间隔和跨界清除口径。每折训练标签以该折最早验证预测截止审计；验证标签及最终拟合候选标签以选择截止审计。输出保留纳入样本、排除样本和原因，并记录 CSV 字节哈希。观察与登记时间均为调用者声明，`as_of` 也是调用者声明；历史持久化及实际公布时刻待独立核验。该入口只审计，不执行拟合，报告不能单独证明训练过程满足时间约束。

Python 函数 `versioned_nav_folds.build_versioned_folds` 是独立离线构造器：它按声明截止选择净值版本，分别生成开发折、最终拟合候选与测试样本，并保留版本身份及输入哈希。构造器输出 `training_authorized=false`；下述独立评价入口可在离线开发研究中消费其结果。来源真实性、历史持久化和净值日历完整性保持未知。

### 离线评价版本化净值

```bash
uv run fund-research evaluate-versioned-nav data/nav-versions.csv data/predictions.csv \
  2026-11-18T14:00:00+08:00 2026-11-30T18:00:00+08:00 \
  --n-splits 3 --test-fraction 0.2 --min-train-dates 2
```

位置参数依次为净值版本 CSV、预测样本 CSV、带时区的模型选择截止及评价时点。净值版本包含 `version_id`、`previous_version_id`、`fund_code`、`nav_date`、`unit_nav`、`observed_at`、`recorded_at`；预测样本包含 `sample_id`、`fund_code`、`base_nav_date`、`target_nav_date`、`prediction_cutoff`。入口重新构造版本链与开发折，固定逻辑回归候选和日期等权频率基线；输出输入与代码哈希、运行环境版本、逐例版本引用、排除原因、分折和独立测试结果。

开发折全部完成并固定候选后，入口才构造测试特征和标签；开发评价失败时测试构造保持未开始。原始输入 CSV 在开发前仍整体读取、校验和哈希，输出的 `input_read_scope` 记录这一范围。 版本净值的涨跌标签使用 Decimal 比较输入值；CSV 按字符串读取，Python 输入若已为浮点数，结果将原始精度标为未知。价格特征使用浮点数，微小差异可能丢失。

评分的 `metric_scope` 为 `eligible_subset`，基线与候选使用相同可用案例。`case_fraction` 是可用案例占总案例的比例；`target_date_fraction` 是至少有一例可用的目标日期占总目标日期的比例，基金与日期的完整覆盖需另行核验。来源真实性、历史持久化和净值日历完整性保持 `unknown`。该入口用于离线开发评价，不导出生产模型，也不自动晋升候选。

### 离线舆情方向对照

```bash
uv run fund-research evaluate-versioned-sentiment data/ledger \
  data/nav-versions.csv data/predictions.csv data/sample-snapshots.json \
  2026-11-18T14:00:00+08:00 2026-11-30T18:00:00+08:00 \
  --delta 0.1 --n-splits 3 --test-fraction 0.2 --min-train-dates 2
```

位置参数为已有账本目录、净值版本 CSV、预测样本 CSV、`sample_id` 到 `snapshot_id` 的 JSON 对象，以及带时区的选择截止和评价时点；`--delta` 固定修正幅度。输入 CSV 字段沿用上一节。入口读取已有账本，文件锁可能按需创建锁文件；它不会创建账户或保存模型。调用方须控制账本及其祖先目录并遵守同一文件锁；目录身份检查对绕锁的外部替换只能尽力检测。

开发前完整读取、校验和哈希原始输入表及映射；开发折全部完成并固定候选后，才构造测试特征、标签和舆情。每折在共同可用案例上比较价格、同向、反向及同幅常数修正，缺失舆情保留未知。来源、语义、日历和历史持久化保持 `unknown`；结果不自动晋升。

### 逐基金净值版本研究交接

Python 函数 `versioned_nav_handoff.handoff_snapshots(ledger, sources, allowed_funds=..., cutoff=...)` 接收已有账本和逐基金文件声明。每条声明包含 `fund_code`、`path`、原文件 `sha256`、调用方声明的 `observed_at` 和 `source`；名单及截止须显式给出。入口复用版本存储检查单基金范围、来源、观察时间与文件哈希，按基金报告事件完成观察上界、截止状态和失败原因。登记中断时，入口可在同步与核验后为唯一缺回执的尾事件追加弃用记录；损坏或无法确认的账本会阻断后续登记，原事件继续保留。`observation_time_authentication=caller_declared` 表明观察时间由调用方声明。文件是归一化 CSV，原始 HTTP 与来源真实性为 `unknown`；缺回执的原登记保持未知。前向刷新使用此入口保存日常净值版本；预测周期的初始采集沿用完整行情入口。调用方须控制账本及文件目录并遵守锁。

日常观察可显式传入 `cutoff=None`，结果标记 `not_applicable` 并保留声明观察时间和账本回执时间。之后按预测截止重用时，入口仍根据原回执时间判定时效。

前向刷新将逐基金快照固定在配置对应的 `nav-captures/snapshots`，批次清单与各次尝试分别保存。相同观察在相同采集根目录下复用快照和原账本回执；不同采集根目录的相同观察会产生身份冲突。已保存批次可供审阅，账户推进中断后，当前刷新会进行新一轮采集。

调用方可以用 `{"fund_code": "000001", "failure": {"stage": "fetch", "reason": "实际失败原因", "started_at": "带时区的开始时间", "completed_at": "带时区的结束时间", "source": "实际来源", "parameters": {}}}` 交接已知失败。返回值保留声明原文、参数和时间，并标记 `failure_time_authentication="caller_declared"`；失败不创建净值事件。调用方负责保存包含失败的返回值。登记失败后，返回值记录恢复状态及尾事件身份；只有完整校验通过的缺回执尾事件可以追加弃用终态。恢复失败时后续基金的登记保持未知，并保留实际错误供排查。

### 前向证据链开发入口

`forward_cycle_registry.freeze_cycle(ledger, paper, context)` 固定周期上下文，`read_cycle` 和 `read_cycle_for_target` 核验已完成登记。登记要求在目标基金相关预测、建议和订单之前完成，并保存事件、同步回执和完成时点证明。新 `forward-cycle` 在生成预测前调用该入口；登记受损时保持错误并阻止新动作，刷新继续维护已有订单。历史无登记周期标为 `legacy_unverified`，仅维护和读取已有记录。

`settlement_input_registry.register_settlement_input(ledger, payload)` 固定候选净值 CSV 字节、解析器依赖源码和运行环境；`read_settlement_input` 重验登记和文件。`Ledger.settle_registered` 将已登记输入身份与新 Outcome 同行绑定；旧已结算结果和无法确认净值版本先后的差异单独保存为比较观察，原评分保持不变。输入登记时点描述文件持久化，登记事件先后仍标为未知。前向刷新按基金登记该轮实际快照，完整周期使用冻结的共同快照；单基金登记或结算失败会分别报告。未解决的候选净值差异在报告中持续提示。

`records('outcomes')` 展示原始账本中的结算状态；评分入口另行核验已绑定输入和解析环境。原始行显示 `settled` 时，应结合评分中的核验状态判断是否可用于统计。

结算观察的独立锚用于发现单侧丢失、截断及不一致。旧无锚观察标为待核验；观察与锚同时回滚的情况保持未知。存在未解决的净值差异时，报告继续展示旧结果和候选差异，直到有可核验的处理依据。

`sentiment_input_registry.freeze_sentiment_inputs` 可在舆情预测前固定逐基金方法、证据及其检索依赖；`read_sentiment_inputs` 重验内容。重复表达继续保留，来源真实性和推理实际采用情况分别标为未知及调用方声明。逐基金 CLI 使用这条冻结链登记新预测；现有舆情应用流程继续使用原有记录。

`sentiment_forecast_intent` 提供事前预测意图及预测写后观察；跨截止写入标为迟到，缺少写后观察或时序无法判定时标为未知。该时序资格尚未接入 `Ledger.score`，旧有原始评分仍采用既有口径。

#### 逐基金登记舆情预测

Dot 运行任务可用三个命令操作已有前向周期、账本和 sentiment 模拟账户。三个请求均使用显式 JSON。先用 `schema` 查看完整字段与约束。

```bash
.venv/bin/fund-research schema forward-sentiment-input
.venv/bin/fund-research schema forward-sentiment-intent
.venv/bin/fund-research schema forward-sentiment-predict
```

第一步准备输入包请求，例如 `input.json`：

```json
{
  "cycle_id": "已登记周期的64位哈希",
  "fund_code": "003096",
  "method_id": "已登记舆情方法ID",
  "evidence_ids": ["证据ID1", "证据ID2"],
  "sentiment_snapshot_ids": [],
  "information_cutoff": "2026-11-19T20:38:00+08:00",
  "raw_artifacts": [
    {"evidence_id": "证据ID1", "kind": "tool_response", "path": "source.txt", "sha256": "附件实际字节的64位哈希"}
  ]
}
```

把示例中的身份、基金、时间和哈希替换为本轮实际值。`raw_artifacts` 可为空；提供附件时，`path` 相对请求 JSON 所在目录解析，或填写绝对路径。程序读取原字节并先核对 SHA256，再交给输入包保存。`evidence_ids` 指向已在前向账本登记的证据；不同 ID 的重复表达都可保留。信息截止必须带时区，并应留出足够时间完成输入包的实际持久化。

```bash
.venv/bin/fund-research forward-sentiment-input input.json --live-config config/forward.json
```

输出包含 `bundle_id`、事件、回执、证明、完成观察及来源和推理认证状态。根据该输出准备 `intent.json`，其中 `request` 是完整的 `ForecastInput`；可通过 `schema forecast` 查看字段。请求中的基金、方法、证据、舆情快照和信息截止须与输入包一致，行情快照哈希及日期须与周期一致。

```json
{
  "bundle_id": "上一步输出的bundle_id",
  "request": {
    "fund_code": "003096",
    "base_nav_date": "2026-11-19",
    "target_nav_date": "2026-11-20",
    "information_cutoff": "2026-11-19T20:38:00+08:00",
    "deadline": "2026-11-19T20:45:00+08:00",
    "p_up": 0.55,
    "method_id": "已登记舆情方法ID",
    "evidence_ids": ["证据ID1", "证据ID2"],
    "sentiment_snapshot_ids": [],
    "data_snapshot_sha256": "周期行情快照的64位哈希",
    "rationale": "本轮实际判断和依据",
    "mode": "forward"
  }
}
```

```bash
.venv/bin/fund-research forward-sentiment-intent intent.json --live-config config/forward.json
```

输出包含 `intent_id`、完整冻结事件及完成观察。输入包完成时间与意图事件时间相等时，`input_order_authentication` 为 `unknown`。完整请求已冻结后，按实际时钟到达信息截止时间，再以 `predict.json` 调用预测登记；命令本身不会等待。

```json
{"intent_id": "上一步输出的intent_id"}
```

```bash
.venv/bin/fund-research forward-sentiment-predict predict.json --live-config config/forward.json
```

输出包含预测 ID、写后观察、`prediction_persistence_status`、原始 `timing_score_eligibility`、`cycle_order_authentication` 和 `authenticated_timing_score_eligibility`。认证资格还要求周期写后观察与后续输入具有可核验的严格先后；旧周期或同刻时保持 `unknown`。未到实际信息截止、基金不在所选配置、请求冲突、附件哈希不符或截止后新增预测均以非零退出码返回。相同请求可重试并复用已保存记录；缺少写后观察的旧预测保持未知，重试不会补造观察时间。

这三个命令使用 `--live-config` 指定的已有前向目录，`--data-dir` 不改变该目录。它们持有周期锁及账本锁，并在需要时取得模拟账户 SQLite 写事务来核验既有动作。预测登记沿用周期保存的真实行情文件路径；用户需保留该文件。`forward-apply` 使用已登记的预测意图冻结建议，并在符合当前周期和截止条件时提交模拟申请；`Ledger.score` 沿用原有评分口径。来源真实性保持 `unknown`，推理是否实际采用材料为 `caller_declared`。

`sentiment_timing_score` 可单独核对舆情预测的时序并计算可验证子集评分，原始评分仍单列。它在 SQLite 只读快照内记录观察时点，账户在复核期间变化时将结果标为未知；来源真实性、实际推理采用情况及旧账户历史政策保持各自的未知或声明状态。该入口尚未接入前向日程。

`sentiment_advice_freeze` 在逐基金申请执行前固定建议及其预测、周期和账户策略。当前周期和建议满足本机受控时钟的暂定条件时可执行模拟；历史持久化和独立时间认证分别保留各自状态。过期状态记录本地水位，同域文件整体回滚仍属于未知。

`workflow_trade_audit.audit_workflow(session, account_id, cycle_verifier=...)` 将已结清的本地账本批次与买入及每笔参与平仓的卖出建议、请求、订单、预测和周期声明关联。验证器由调用方提供，结果标为 `caller_declared`；当前申请清单及证据只能核验现存内容，账户总额守恒、行情来源及公司行为覆盖保持待核验。该入口尚未接入日程或提醒，`alert_authorized` 保持关闭。

### 独立采用研究配对账户

采用研究达到既定门槛并存证后，可通过以下入口准备独立配对模拟账户。`CARRIER_ID` 是已经登记的通用配对载体，归档 ID 来自 `forward-shadow-paid-adoption-archive`；计划和账户绑定须在载体窗口开始前完成。

```sh
fund-research forward-shadow-paid-adoption-carrier-plan CARRIER_ID --buy-archive BUY_ARCHIVE_ID --sell-archive SELL_ARCHIVE_ID
fund-research forward-shadow-paid-adoption-carrier-bind PLAN_ID
fund-research forward-shadow-paid-adoption-carrier-read BINDING_ID
fund-research forward-shadow-paid-adoption-action-freeze ARCHIVE_ID SIGNAL_ID
fund-research forward-shadow-paid-adoption-fallback-freeze BINDING_ID PREDICTION_ID
fund-research forward-shadow-paid-adoption-execute BINDING_ID ACTION_ID
fund-research forward-shadow-paid-adoption-advance BINDING_ID
fund-research forward-shadow-paid-adoption-refresh BINDING_ID
```

计划至少选择一个方向的归档。已选方向的买卖信号使用 `action-freeze`，候选动作可以保持原方向或持有；未选方向和基线持有使用 `fallback-freeze`，两臂保留相同基线动作。`execute` 在截止前核验账户、预测和冻结动作，并在独立 SQLite 事务内提交两臂；重复调用先读取已有回执。结果为 `unknown` 且 `transaction_may_have_committed` 为 `true` 时，保留原身份重试以核对回执。该路径用于独立研究，主账户和用户要求的已结清交易胜率由既有主账户入口维护。研究周期可自动推进已绑定账户；真实运行验证仍待完成。

主账户模拟申请统一经 `forward-apply`、`forward-missing-decision`、`forward-missing-apply` 和 V3 命令处理。`LiveSession.apply_sentiment` 及 `main_strategy_cli_interlock` 提供使用同一周期锁的 Python 入口。占位及冻结动作保护对应交易机会，其它基金可继续申请，已提交订单由常规刷新推进。V3 计划须先于配对窗口登记，手动或自动冻结前复核独立配对资格。直接读写 SQLite 属于账户维护操作。

`forward-apply` 发现同基金、同目标日的 V3 冻结动作时，沿用该动作、原计划及原预测。资格或动作证明待核验时返回 `future_pending` 和已知的动作 ID。因当时缺少模型信号而冻结的基线动作，在进程重启后仍以原冻结时间核对信号登记。

### 用户接入方式

展示端读取 `data/forward/report.json` 中的预测目标日、生成时间、依据和模拟订单状态。已结清笔数与扣费后胜率读取 `forward-provisional-decision` 的 `decision.sample`。对外摘要标明目标日和模拟状态。

看板提供“基金历史与逐日检视”页面，按关注基金、日期及方法查看单位净值、逐条预测和模拟申请。报告生成端通过 `market_history` 保存规范化 CSV 哈希、数据取得时间和净值来源，通过 `forecast_cases` 保存同次账本核验的最新结算，并通过 `trade_audits` 提供逐批账务与关联状态。页面消费已保存报告；缺少新字段的历史报告等待下一次云端报告更新。[数据契约与展示验证](issue-7-8-dashboard.md)

Harness 的只读 stdio 服务可通过 `.venv/bin/python -B -m fund_research.readonly_mcp --report 绝对报告路径 --paper-db 绝对模拟库路径` 启动。固定 SDK 依赖为 `mcp==2.2.0`，四个工具提供预测依据、订单进度、方向准确率和模拟交易审计。查询结果同时提供数据时间、读取时间、原件哈希与未知状态。[固定版本、完整配置及协议验证](issue-12-harness.md)

反馈改进使用 `.venv/bin/python -m fund_research.feedback_cycle inspect/register/bind/review`，通过 `--ledger-root`、`--request` 和独占新建的 `--output` 交接历史反馈、候选方法及未来评审。每轮固定已阅读反馈哈希、改动依据、父版本、声明预算和研究产物；数值训练继续调用现有研究入口。[预算、Dot 命令与真实样本继续条件](issue-9-feedback.md)

Dot 的真实前向运行、预测日报和结算更新按 [云端验收交接](issue-6-11-cloud-acceptance.md) 留存命令、时间、账本引用及渠道记录。当前云端状态以实际取得的运行证据核对。

- **ChatGPT Dot** 在自己的云端电脑运行。将预测和净值结算任务登记为该云端电脑上的日程，沿用北京时间 20:30、08:30 和 22:30。云端需可读取私有仓库，并使用持久化模拟账本。切换前先核对账本状态、依赖和云端行情访问，再按实际运行说明验收预测、结算和反馈；本机任务的执行位置由任务创建时的环境决定。[Dot 云端电脑](https://learn.chatgpt.com/docs/dots/computers-and-apps) · [Dot 日程管理](https://help.openai.com/en/articles/20001530-getting-started-with-your-dot#scheduled-tasks)
- **DeepSeek Harness** 适合按基金追问判断依据和订单进度。接入设计为本机只读 stdio MCP，读取保存报告并调用现有只读审计命令。Harness 的 `@deepseek-ai/dsh-mcp-client` 从指定工作目录启动该服务。项目的预测登记和模拟订单仍由现有工作流提交。启动 Harness 和模型对话需要单独配置运行环境。[DeepSeek Harness MCP 客户端](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md)

账户绑定包含执行代码指纹；相关代码变更后，旧绑定的动作执行复核返回 `unknown`。历史结算入口依据已保存的绑定和载体证明复核已有订单。

`advance` 使用指定绑定扫描当前截止前的预测，并逐基金执行已验证的匹配信号或基线回退。相同基金和目标日出现多个预测时，该项标为冲突；缺少已选方向信号时保持等待。结果逐项包含执行或等待状态。`forward-shadow-paid-research-cycle` 在登记信号后发现并推进已绑定的当前账户，再使用最近一次已验证净值批次结算已登记账户；逐账户保存返回状态。现有日程的启用状态保持原样。

研究周期还会恢复 V3 影子场景，调用已有发现入口登记期限绑定，对新绑定重试一次未来信号登记，再推进已绑定场景的日度监督。逐场景日度观察的等待或未知状态会体现在阶段结果中；每个绑定沿用原截止及实际净值观察。周期需要由已配置的运行入口触发。

`daily_freshness` 比较场景日度快照与报告指向的已验证刷新批次，核对净值日期、数值和来源摘要；基金数据缺失或快照未跟上时保留原因。场景已结束时检查退出执行后的本机快照与订单净值；付款认证、退出净值的原始来源关联和中间日期完整覆盖分别保持未知。该字段描述本机已取得的数据，官方后续发布情况由实际刷新确定。

`daily_coverage` 逐日检查最新已验证刷新批次实际包含的持有期净值日期，将已有快照的基金、日期、净值和记录时间与批次比较，并标记缺失、数值差异及无法核验的记录。已执行的本机退出订单确定暂用的检查终点；卖款等待到账时使用退出执行日。结果记录各日期最新版本快照相对于净值日期的自然日延迟；首次观察时间需另行核验。退出订单对全部份额的覆盖、批次之外的日期、官方发布完整性、原始来源行关联和每日及时完成情况保持未知；数值一致表示本机记录一致。

期限协议按场景冻结预测的信息截止时间选择；V3 场景沿用创建时固定的协议。已有绑定继续使用其原协议，绑定入口再次核验预测、建议、订单与协议证明。预测截止和建议截止分属不同日期时，按预测截止对应的协议处理。

信号扫描先处理已有完成绑定、尚无完成信号且实际截止未到的候选计划，随后完整检查所有计划。快速排序依据协议、动作、基金和实际截止时间；绑定提示读取失败时立即回退完整扫描，并记录原因。每个计划仍执行原有覆盖和截止核验，运行耗时会影响能否在截止前登记。

研究周期末尾的 `historical_rearchive` 阶段发现审计方法变化前已确认的正负影子案例，并调用原归档器重新核验。新版本追加到原事件链，旧事件保留；新确认时间作为标签可用时间，早于该时刻的训练截止不使用新版本。复核结果未知时保留原因，证据恢复后继续重试。

研究周期完成采用评价后，会检查已登记的未来载体。每个买卖方向先按结束时间选择最近的已结束评价窗口，再检查该窗口是否达到事前门槛，并查找同一模型、基金及期限规则的后续信号窗口；同一最新时间存在多个政策、评价未完成或信号窗口缺失时保留等待。通过的评价在载体开始前存证，随后固定计划并初始化独立账户。各阶段要求严格的本机观察先后；返回等待时由后续运行继续准备，窗口开始后保留原状。

准备后续信号窗口时，最近政策达到研究门槛或仍在等待评价，沿用该政策模型；评价结果为未达门槛或样本不足时，选择最新已登记模型。评价异常或最近政策有歧义时保留未知。选择记录在窗口开始前冻结请求、政策身份、评价快照和代码哈希；中断后按原选择恢复，同一起始时间的计划冲突保持未知。计划和选择通过方向及起始时间关联，独立时间认证仍为未知。账户准备继续检查期限规则和载体起始时间。

`refresh` 使用最近一次前向净值刷新保留的批次，复用双臂原子结算并记录共同估值；重复调用同一批次返回已保存结果。历史绑定通过复核时推进已有订单，缺价基金按批次结果继续等待。历史结算使用本机保存的账户、计划及载体证明；当前执行源码身份和研究归档原始证明在结算时标为未重新核验。
