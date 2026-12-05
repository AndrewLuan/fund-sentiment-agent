# 复用与适配决策

新版周期登记在同一账户事务中固定基金规则、账户政策和当前资金配置，并记录周期文件的写后观察。旧版登记继续保留原有身份和记录。

暂定 workflow 胜率复用模拟账本逐批净盈亏和预测、建议及订单关联审计：至少 20 笔完成买卖并到账，扣除模拟费用后净盈利的笔数超过一半时，纯函数返回暂定达标。持有中、待到账和关联未知的批次分别统计；提醒和日常运行接线仍在开发。

暂定交易案例复用 workflow 审计、账户写保留锁和现有时间隔离准备器；独立版本链保留收益修订与写后标签时间。持仓区间从买入执行日开始，样本携带模拟账本暂定标签，供后续开发评价使用。

暂定交易研究复用现有 sklearn 候选、时间切分与日期等权基线；独立事件记录案例版本、训练协议和环境，拟合完成后重验账户及案例。样本不足保持可重试状态，未来验证和模型切换继续建设。

多子会话采集复用 handoff、SearchRun 和原件记录；派发计划固定各任务预算、独立目录及截止，汇合核对写后时间、路径与原件。开放来源和不同 SearchRun 的重复表达继续保留，实际调用和模型身份由子会话声明。

影子建议日度案例复用建议视图、日度监督及影子卖出复算；独立版本链记录买入价格盈亏和卖出相对持有价格差，观察时间使用写后回执。影子样本与主账户已结清交易胜率分别统计。

未来收益信号复用冻结舆情输入、已登记 sklearn 模型及日期等权训练基线；已结清交易评价复用 workflow 和逐批净盈亏审计。收益概率与次日净值涨跌概率分别保存，信号及评价均采用独立暂定身份。

影子开发评价复用 sklearn 候选和日期等权指标，按动作与开放日期限分别准备样本，并在每个时间折清除尚未可用标签、重叠持仓和共享来源。连续观察保留在归档，同一场景在固定期限下最多贡献一个样本。

暂定配对账户复用 paired_store 的资金布局与 PaperStore 的账户、请求和订单结构；动态基金配置和独立 SQLite 同时固定两臂的规则与本金。账户初始化的写后观察和损坏恢复保留各自状态。

暂定比较协议复用既有基金规则、NAV 动作和模型登记，另存协议及窗口开始前的写后观察；收益概率只用于比较臂的买入门控。配对收益投影复用 PaperStore 报告计算共同净值下的收益和回撤，并保留缺价与账户身份的未知状态。

前向周期登记复用 Ledger 同步追加、PaperStore 写锁、现有基金规则和内容寻址保存，固定预测前的行情、时点、基金及策略上下文。新前向周期在生成预测前核验登记；旧周期保持未认证并维护已有记录。

Workflow 交易关联复用逐批账本审计、预测依赖、建议与订单请求，逐笔核对买入和参与平仓的卖出。周期核验由调用方提供，申请清单及证据的历史原貌尚待证明；当前结果标为调用方声明。独立证明审计和暂定胜率事件提供本机模拟账本口径。

结算输入登记复用 pandas 规范 CSV 解析、Ledger 和内容寻址存储，保存输入字节、解析源码及运行环境。独立结算入口可将登记身份与 Outcome 同行绑定；前向自动刷新接线与可核验净值版本排序另行实现。

舆情输入包复用周期证明、Ledger 依赖校验、PaperStore 请求事务和内容寻址，冻结逐基金方法、证据、检索和可选原件；来源真实性及实际推理采用情况分别保持未知和调用方声明。预测接线另行实现。

舆情时序评分复用预测意图及写后证明、账本评分与 SQLite 一致快照；原始评分和可核验子集分开，缺证明或先后未知不进入子集。

舆情申请冻结复用周期、预测意图、PaperStore 账户和内容寻址存储，固定申请前的建议内容与策略状态。逐基金模拟执行在账户事务内重新核对冻结内容、账户及截止时间；历史本金认证保持未知。

部分行情刷新复用 AKShare 净值适配、Ledger 版本交接及 PaperStore 订单推进；新增逐基金批次与来源清单。成功基金继续结算，缺价时报告保留未知，本次暂停组合权益曲线。

模拟账本净盈亏审计复用 PaperStore 规则与分红权益重建、现有监督反馈和 Decimal 上下文；新增 FIFO 与到账核对，逐买入批次区分完成、持有、待到账及未知。该本地口径记录公司行为覆盖和行情来源待核验，尚待绑定预测与建议后用于 workflow 提醒。

逐基金舆情申请复用现有周期快照、Ledger 预测、PaperStore 意图及 SQLite 事务；新增清单固定每只基金的完整意图和账户阈值，支持按基金恢复并核对已有订单。原全量申请入口继续保留。

版本净值中断恢复复用 Ledger 的文件锁、追加记录和目录同步；新增尾事件弃用终态，保留原事件与真实恢复时间。逐基金交接复用恢复入口，无法核验账本时报告阻断。

配对组合身份投影复用模型加载、基线登记、账户政策和协议版本核验，关联已固定的模型与基线；动作规则仍待认证，执行授权保持关闭。

连续配对组合协议复用 Pydantic、FundRules 和 Ledger 版本链，固定基金、资金、动作声明及未来评价窗口。模型和规则身份尚待认证，协议当前仅用于登记研究范围。

配对基线登记复用已认证模型、日期等权先验及 Ledger 追加；旧方法不可复算时保留历史并标为未知，不以当前算法替换历史结果。

未来配对基线复用已登记模型加载与现有日期等权训练频率计算；新增身份绑定模型、训练清单和方法，并在返回前重新核验来源。逐信号冻结与未来评价另行接入。

候选晋升研究复用 Pydantic 协议校验、Decimal 金额及现有配对评价结果；新增纯状态提议，固定未来窗口、样本和风险门槛，优先报告已认证超限风险。真实策略切换与覆盖证据认证另行实现。

逐建议看板复用 Streamlit 与已有报告原子写入；报告生成时核对账户、影子及日度监督前后视图，页面读取最新观察和每日明细。公司行为覆盖尚未认证的最终净收益保持未知。

逐建议日度视图复用现有账户建议、订单请求和已复算监督报告；新增只读投影按身份关联买入批次及卖出 FIFO 分配，并保留影子假设。身份或金额不一致时显示未知。

公司行为逐批次对账复用审阅记录、模拟分红登记和 PaperStore 权益重演；新增只读对照报告关联差异、待到账与未处理折算。目录覆盖和公告语义仍为未知。

公司行为审阅记录复用 Ledger 追加锁和三站公告解析器；新记录绑定捕获原件、公告正文、份额与时间，并保留版本及撤销链。该层只重放原件引用，覆盖与公告语义继续待核验。

日常提醒决策复用模拟批次审计结果，重新核对账户、批次数量和精确净收益；新增纯函数生成稳定事件身份。公司行为覆盖尚未认证时，发送状态保持关闭。

前向开发评价包装复用监督关联、案例审计和既有日期等权评价；账户读取前后复核同一视图，未通过关联的批次保持未知。已结清路径继续依赖净值、到账和公司行为来源核验。

前向信号开发评价复用现有日期等权评分；新增适配对齐信号与已完成模拟批次，并单独报告来源重叠、零收益和未知情况。该评价与交易胜率提醒使用各自口径。

前向信号监督复用既有模拟账户、建议请求、批次案例与收益审计；新增只读关联按记录时间和身份核对，未到账或证据不足时保留未知标签。关联结果标明来源重叠与策略使用状态。

公告原件 sink 复用 FileLock、JSON/Base64 和标准文件同步机制，每次交接生成独立记录并保留重复；目录同步失败时保存状态为未知，由调用方核查后续处理。

管理人公告发现复用现有三站解析器和有界单页采集；新增有限分页编排，按采集顺序交接原响应，再解析并保留重复、失败及未请求页。持久化由调用方的 sink 完成，覆盖状态保持未知。

本地前向研究信号复用模型推理、预测认证和 Ledger 追加；新增编排在截止前重验来源并固定概率，同一预测与策略只保存一次，过期重试返回冻结历史。账本尾行损坏时保留原件并报错。

公告单页采集的硬截止复用标准库 `subprocess.run(timeout=...)` 和现有 requests 单页入口；父进程核对返回的请求、时间、状态和原字节哈希。超时后未返回的响应保持未知，进程创建及操作系统调度开销单独存在。

开发模型的未来机会推理复用已登记模型加载、前向预测特征和 sklearn `predict_proba`；新增编排在锁外推理前后复核案例与预测，并单独标记训练来源重叠。输出区分条件净盈利概率和基金净值上涨概率，供未来独立评价使用。

管理人单页公告采集复用 requests 流式读取；现有天天基金入口固定单一来源，因此增加限域 GET/POST 适配，保留响应原字节、状态和失败。块边界时间预算需由上层有界进程补充硬截止。

未来预测的研究特征复用 Ledger 依赖检查、行情快照核验与训练共享的特征投影；新增入口补充模型登记、截止时间和前向日期的交接检查。模型训练来源仍由加载入口复核，该投影不创建订单。

中欧公告发现复用标准库 JSON、URL、日期和 SHA256，按已核验的产品页面参数与接口结构解析本地原响应。解析器保留原日期和重复公告，份额适用性及完整覆盖交给后续公告正文核验。

开发模型加载复用 joblib、受控内容地址读取和研究案例核验；新增入口先对照 Ledger 登记、模型哈希、环境及最新案例，再加载同一字节并核对管线结构。账本和模型目录由本地调用方控制，加载结果保持开发阶段。

博时公告发现复用标准库 JSON、URL 和日期解析；新增薄适配核对已保存响应及调用方声明的请求参数，保留公告顺序与重复。原有公告表解析器面向其他来源，博时接口按页面级发现处理，覆盖状态保持未知。

开发模型登记复用现有 joblib 序列化、候选拟合与 Ledger 追加；新增编排在文件发布前重验案例、方法和环境，并把内容哈希与训练清单登记到受控账本。未登记文件保留为孤儿；该登记供后续独立评价使用。

模型产物继续使用项目现有 joblib 格式；字节层复用标准库 SHA256、文件系统原子链接和 fsync 提供内容寻址保存。原有模型保存入口缺少不可覆盖的内容地址及独立登记，因此补充字节存储；可信账本登记与加载认证由后续编排提供。

候选拟合复用当前研究及案例冻结核验、暂定选择器和 sklearn 拟合入口；新增编排在锁外训练前后比较同一组来源、方法与案例，变化时丢弃模型。模型仅保存在内存，未来发布与评价继续使用独立记录。

开发候选的内存重拟合直接复用现有数值逻辑回归和字符 TF-IDF 管线，输入由交易案例时间切分模块重建；新增适配仅固定训练截止、特征与案例清单。当前清单供开发研究使用，未来推理和产物发布另行认证。

暂定候选选择复用交易案例归档和 `prepare_trade_learning` 重建时间切分，使用已有逐例预测和日期等权 Brier 指标；新增薄核验层重算训练折频率基线并对照当前账本版本。此阶段只返回开发计划，后续未来日期验证和策略推广分别留证。

可信交易案例的离线研究入口复用现有案例归档、时间切分和 sklearn 候选评价器，并通过 Ledger 追加保存输入清单与评价尝试。原入口缺少可恢复的案例顺序、写回前重验和命令行交接，因此增加这些编排；拟合继续使用现成模型，账户通过只读 SQLite 连接访问。

华安公告目录发现复用 BeautifulSoup、标准库 URL 解析和 SHA256。现有 `nav_audit.parse_event_page` 绑定天天基金表格，因此新增只解析已保存华安目录的薄适配；保留原始顺序和重复项，并将覆盖状态、获取时间认证状态分别标为未知。Terra 的单页实测记录位于 `data/research/huaan-directory-discovery-20261117/`；该页面的可见链接不能证明整个目录的覆盖范围。

来源表示只读审计复用 `prepare_web_capture` 重建已登记页面调用的结果和序号映射，再将工具声明与 `Evidence.provenance` 对照。旧记录缺原串、引用搜索调用或需要人工边界解释时保留不可核验；重复URL按结果序号识别。入口只输出诊断，不改变登记契约或历史账本。真实隔离账本检查中，一个账本无证据，另一账本五条证据引用搜索调用，均报告不可核验；两账本文件哈希前后一致，记录见 `data/research/summary-trace-audit-20261116/real-validation/`。

证据概览增加来源表示计数，直接复用已有 `Evidence.provenance.source_representation` 与 pandas 分组。`sentiment-report` 原有覆盖汇总自动继承同一统计，逐例来源字段保持原样；未声明的记录单列，重复不合并。独立合成账本复核了基础及离散度两种快照的报告和CLI只读行为。

网页摘录到证据的交接复用 `prepare_web_capture`、`extract_web_excerpt`、`SearchRunInput` 和 `EvidenceInput`：新增只读草稿入口核对已登记页面调用的完整内容，保留页面来源序号到结果序号的映射，输出原摘录区间和哈希。原账本 `evidence` 入口负责最终登记；来源声明的重写摘要及原URL由可选 provenance 字段持久化。没有新增搜索、解析或存储框架。[操作说明](usage.md#检查网页工具返回的来源边界)

Terra／medium用11月4日已保存的页面封装及其已登记调用验证草稿，原摘录、来源映射及哈希一致，正式账本JSONL前后哈希一致。该次CLI输出为有效JSON且stderr为空；shell后续赋值使用了只读变量 `status`，故确切退出码未被保存。命令、输出和哈希保存在 `data/research/source-handoff-review-20261116/validation/`。158项相关离线测试通过，另有独立合成CLI核验。

历史概率的交易研究复用 `LiveSession._orders` 的阈值、等额预算和未决订单规则，以及 `PaperStore.advance/report` 的成交、费用、确认、可赎回与到账逻辑。新增 `paper_replay` 只检查共同日期面板、逐日暴露净值并提供显式档案时钟；新研究运行器沿用原文件锁、硬时限、独占结果及失败保存。既有概率保持原值，源码与来源通过运行冻结绑定；外层执行记录补充加载阶段的错误留存。[使用说明](usage.md#回放已保存概率的模拟交易)

有界舆情候选原先只在自然语言方法中写明调整幅度，通用预测及账户入口仅校验其通用字段。本次增加可选 `ContextAdjustment` 与 `ContextPolicy`，复用Pydantic、现有方法内容哈希、基线预测、账本追加和订单入口；共享纯函数在登记前及应用前核验同一策略。命名候选的新交接须带机器策略，其他候选保留通用入口。新增逻辑只负责基线引用、声明步长与截断结果的一致性，具体语义继续由Codex判断。[使用说明](usage.md#前向预测与模拟账户)

五篇近期正文的特征交接直接复用 `Ledger.add_search_run/add_evidence/add_method/add_annotation/build_sentiment/sentiment_report`、Pydantic、既有HTML及网页摘录入口。新增[研究协议](../config/current-evidence-snapshot.toml)固定来源、分值、实际登记时间与三基金快照；三路准备共用单个研究账本写入者。源码与依赖沿用现有实现，逐句语境保存在 `contexts`，未知态度通过原有部分标注规则保留。[实际结果](research.md#近期正文进入三基金研究快照)

近期跨平台返回混合了 `reddit`、`youtube`、`academia` 方括号来源头，原检查器因无法识别这些边界而拒绝整串。此次只扩展 `web_response` 既有引用类型清单，草稿转换、分页、结果审计和原串哈希继续共用原入口。291项相关离线测试及独立复核通过；Terra对原医疗与黄金失败封装分别恢复21和34个来源，原失败及恢复记录分别保留。新增依赖数为0，实际来源类型与正文覆盖见[近期采集结果](research.md#近期参数采集与混合来源标记修复)。

合同生效公告的网页工具返回使用 `L55@P0-1` 跨页标记，原摘录器仅支持单页。此次扩展既有 `web_capture.extract_web_excerpt` 的编号正则和页顺序检查，将跨页行的范围保存为半开 `page_interval`，单页继续使用原 `page_index`。来源检查器同步识别跨页正文，保护标题边界；草稿、原串哈希、分页和摘录继续共用原入口。新增依赖数为0，原PDF文本与视觉核验分别留证。[字段说明](usage.md)

当前三基金的历史频率对照直接复用 `frequency.predict_frequency`：在每个基准日截取已有净值，分别调用合并队列与单基金入口，并核对四次计算的训练日期完全相同。原每日研究绑定四基金2017—2023年案例，新增[研究适配器](../autoresearch/classic-261028-2237/run_current_frequency_research.py)只补当前队列的协议、档案时间假设、共同评价案例及冻结交接。pandas、原 `experiment._metrics` 和 `comparison.compare_result` 承担计算与评分，既有 `run_attitude_research.main` 承担独占结果、锁和计算时限。正式频率推理代码保持原样，新增依赖数为0。

完整旧预测的固定偏移诊断沿用已有研究运行器、`json_checked_evaluator`、`experiment._metrics` 与 `comparison.compare_result`。NumPy负责±0.1及边界截断，补充适配只交接固定来源、原列和实际概率变化的Brier恒等式。日期检查复用 `feedback._day`，解析后核对训练截止、基准日和目标日关系。原准备封装及日期反例另存，修订封装与冻结记录位于 `data/research/fixed-probability-shift/date-validated/`；范围见[固定偏移协议](../config/fixed-probability-shift.toml)。

累计案例已有四条买卖自述和一条观点方向。原 `action-case-review` 接口限制为动作，本次沿用其哈希请求、原分数核验、日期等权和逐日移除逻辑，扩展观点上下文并复用 `sentiment.AnnotationInput`。新增 `by_signal_kind` 按各组实际日期重算评分，连续方向与中性沿用观点运行器的概率公式。原单例、动作汇总与方法标识继续保留，完整五案例选择固定在[协议](../config/mixed-signal-review.toml)中。

个人经历检索遇到行首栏目引用和PDF带页号行。来源检查复用原标签与边界规则，新增调用者显式的 `body_text_citation_offsets` 及解释记录；缺省路径继续报歧义。自动判栏目方案在独立合成审阅中暴露误吞来源风险，最终入口要求保存人工解释。PDF摘录扩展原编号正则与行序校验，输出零基页号对应的行区间；原内容、哈希和页码直接交接，版面文章顺序另由视觉材料核实。原失败与初次执行记录各自留存，详见[来源解释](usage.md#检查网页工具返回的来源边界)。

五月小批次的一份HTML原文返回包含汉字、CPI/AI、小数和百分数混合的行内引用标签。此次扩展原 `inline_text_citations` 的字符集与长度上限，继续使用既有来源边界、字符偏移和哈希检查；草稿转换、分页及摘录直接复用同一结果。163项相关合成测试通过，Terra用原失败封装重新解析，三页拼回完整原串，四个引用标签保留原区间。完整HTML与原失败记录各自保留，详见[引用标签说明](usage.md#检查网页工具返回的来源边界)。

`action-case-review` 将旧三例临时回顾脚本改为显式案例清单。Pydantic负责请求结构，原 `experiment._metrics` 负责目标日等权评分，`probability_contrast` 比较输出，NumPy执行恒定步长截断。新增范围是文件哈希交接、逐例原分数核对和逐目标日移除；输入保留原冻结与执行修订的独立审阅说明。原计算入口及原研究记录继续保留，详见[累计回顾](usage.md#累计回顾动作案例)。

媒体补读返回了 `【turn数字view数字】` 页面引用头，原 `web_response` 仅识别特殊字符引用。此次在同一正则中增加已观察格式，并用捕获组取得完整引用标记结束位置。原标题、URL、来源分隔、字符偏移和哈希检查继续复用，`prepare_web_capture`、分页与摘录入口直接继承支持。153项相关离线测试及两份真实返回的无损重解析通过，详见[边界检查](usage.md#检查网页工具返回的来源边界)。

网页检查器补充实际观察到的两行空搜索提示，沿用原结果审计、哈希和草稿转换，不写另一套空结果解析器。只增加完整字符串格式识别与搜索参数约束；调用者仍声明状态，未知返回继续报错，零来源不转换成情绪为零。

`sentiment-report` 只补固定快照到原标注、理由与证据的交接。现有 `sentiment_snapshot` 核对CSV，Pydantic及已有身份索引核对引用，`summarize_evidence_coverage` 统计材料类型、账号声明与日期缺失；不另写统计器、语义分类器或聚合方法。报告沿用快照选中的旧版本，不调用当前 `build_snapshot`，因此可审阅旧方法产生的材料而不改写特征。见[舆情特征说明](usage.md#从证据生成舆情特征)。

缺少绝对日期的网页语义案例不能进入原时间切分入口。`market_risk_cases` 只补明确无时间验证的案例Schema、集合检查和结果身份；从 `expression` 提取原拟合评分循环为 `_fit_and_score`，两种入口共用原 sklearn 候选及失败处理，没有另写训练器。旧入口仍先检查日期，新入口保留 `None` 并明确 `temporal_validation=false`。同步测试验证同文概率一致、审阅标签不参与训练、未知行重叠拒绝及原日期约束未放宽。[使用范围](usage.md#检查已审阅的风险表达案例)

跨来源训练资料对照直接复用 `run_market_risk_transfer` 的多批次训练参数及原分类器。追加42条旧标注只投影训练入口所需的字段，合并两批评价资料只重编显式样本序号；原ID、日期、正文和标签不改，原来源清单保留。两个新协议分别固定93条与135条训练条件，使用同一16条评价资料，不新增模型工厂、训练循环或评分器。[结果](research.md#补入第二社区的小样本未减少风险漏检)

风险语义的类别权重对照复用 sklearn `LogisticRegression(class_weight="balanced")` 和既有字符TF-IDF管道。现有风险入口只能运行固定三候选，不能在同一来源上并列记录原逻辑回归与加权逻辑回归；因此只增加显式 `weight_comparison` 选项、共享候选工厂别名与逐候选权重记录，训练、切分和评分仍调用原函数。默认候选不变，没有自写权重优化或阈值搜索。[实际对照](research.md#类别权重未解决新小样本的漏检)。

当前跨平台8条原文的语义检查直接调用既有 `run_market_risk_transfer.main(data_dir, protocol_path=...)`，复用93条旧训练样本、固定三候选、Pydantic切分检查、sklearn评分及独占运行器。只新增本轮来源／标签清单和协议；没有新增训练器、阈值搜索或新模型API。[结果与使用决定](research.md#当前跨平台小样本的风险表达检查)。

跨平台逐帖来源通过现有Pydantic模型的可选 `EvidenceProvenance` 保存。原账本只有正文、URL和时间等通用字段，作者、源帖子ID、引用及日期原文只能留在旁路清单；新增类型补齐这一缺口，CLI和追加账本沿用现有序列化，无需新数据库或采集框架。已验证旧39条记录兼容，并为同一批8条材料追加带来源字段的表示；这不是新增8个独立声音。

跨平台小批次采集继续使用当前Codex的搜索／打开工具及已有 `Ledger.add_search_run`，保存原始工具文本、可见结果顺序与失败。首轮无需新增采集框架或依赖。后续若需要评论或字幕，先核验现成客户端的对应纯数据调用路径；网页元数据读取成功不表示评论能力已接入。[首轮结果](research.md#转向跨平台小批次采集)

话题试采已复用 `discussion_html.extract_jisilu_page` 解析两份当前HTML，并通过 `Ledger.add_evidence` 保存少量逐帖材料。bilibili图文可由现有网页工具直接读取，不需要视频转写或新SDK；V2EX可见回复也沿用同一证据账本。[实际取得的材料](research.md#按话题取得跨平台原话)。另核验 [Nemo2011/bilibili-api](https://github.com/Nemo2011/bilibili-api/tree/3798d3b3bd3c3a93678d5a0367637a19262303ef)：当前仓库已归档，主线仅有停维护README，未安装或执行，不把旧项目名称当作现成可用接口。

当前V2EX页面的逐帖交接新增 `extract_v2ex_page`，继续复用 BeautifulSoup、`extract_html_evidence` 和同模块的唯一元素检查。原V2EX档案入口读取嵌套JSON，集思录入口绑定另一套DOM结构，均不能直接分开当前V2EX HTML中的主帖和回复；新增部分只处理这些边界、作者位置和时间原文，没有重写HTML解析、网络采集或训练框架。已对两份真实页面的30个帖子节点核验，并用合成测试覆盖跨帖时间混用、引用中的伪元数据、重复和缺失；附言保留为未解析，不声称完整支持所有页面结构。

2026-11-02：投资表达试标注直接复用 `attitude.build_candidate` 的既定 sklearn Pipeline。原评价器固定使用看涨/看跌/中性标签，无法代表材料用途，因此 `expression.py` 仅补新的类别、日期边界、未确定覆盖和逐类评分。JSON 数组读取使用已有 Pydantic `TypeAdapter`；运行锁、独占结果、时限与失败保存仍调用 `run_attitude_research.main`。没有新增训练器、依赖或模型服务。[使用入口](usage.md#研究暂定投资表达类别)

类别平衡比较继续使用原 Pipeline 的 `set_params(classifier__class_weight="balanced")`，由 sklearn 按训练类别频数加权；报告权重复用 `compute_class_weight`。适配只新增显式选项、结果中的训练权重和独立变更协议核验，不复制样本、不自写重采样或加权优化。

新增标注集合仍调用相同 `run_expression_research.main`；只把来源目录与协议路径改为可显式传入。采样、原文、标注与日期身份继续受原哈希校验约束，评分复用同一函数，不为扩大数据集另写训练或评估流程。

训练拟合诊断使用 sklearn `TimeSeriesSplit`、`cross_validate(return_train_score=True, return_estimator=True)` 和 `make_scorer`。`expression_diagnostics.py` 只将固定日期折映射到确定标签行、保存训练/验证概率并标明重代入分数；估计器仍由 `attitude.build_candidate` 创建。运行包装继续复用原文件锁、时限和失败保存，不新增训练框架。

单字特征对照仅调用原 Pipeline 的 `set_params(text__ngram_range=(1, 4))`，保留原2–4字范围，不新增分词、特征学习或分类算法。该固定比较未通过关键类别判据。下一候选已检查本地 sklearn 1.9.1 的 `ComplementNB` 构造及 Pipeline 替换兼容性，无需新依赖。现已通过原 Pipeline 的 `set_params(classifier=ComplementNB(...))` 完成固定训练时间折对照，仅新增候选选择，不复制算法或训练循环。[官方说明](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.ComplementNB.html)将其作为适合不平衡数据的文本分类方法；这只支持进行对照试验，不能证明本项目会改善。[算法说明](https://scikit-learn.org/stable/modules/naive_bayes.html#complement-naive-bayes)

固定ComplementNB的后续日期评价仍使用 `expression.evaluate_expression_split`，仅增加显式候选选项和词表记录。其构造移至 `attitude.build_candidate`，时间折诊断与后续评价共用一个实现；默认候选保持不变。独立变更协议继续复用现有来源哈希和加载器，不复制训练、概率或评分代码。

2026-11-01 新增：人工态度标签的分类复用 sklearn `TfidfVectorizer`、`LogisticRegression`、`DummyClassifier`、`StratifiedGroupKFold` 和 `cross_val_predict`。现有基金实验接口要求净值日期和二元收益目标，不能拿来评估没有日期的三类人工文本标签；`attitude.py` 只补标签语义、原行引用、重复分组和结果交接。训练和交叉验证均由包完成，未使用预训练语言模型或 LLM API。[交叉验证接口](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html)

官方固定测试另用同一 sklearn Pipeline 的 `fit/predict_proba`，因为 `cross_val_predict` 不能表达发布者已有的训练/测试文件划分。新增适配只检查原文件、跨集合重叠、固定参数与测试结果交接；锁、时限、独占写入及失败保存复用原分类运行器。词表和 IDF 只在训练文件学习，遵循 sklearn 的[数据泄漏说明](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)，不增加训练框架或依赖。

核验日期：2026-10-29。

当前以 Codex 会话作为研究与推理宿主，用项目 Skills 组织能力，用数据脚本和本地非 LLM 模型完成计算。广域搜索、提出假设、解释结果和修改方法由 Codex 完成。当前不启动 DSH，不通过 SDK、HTTP、CLI 或第三方框架调用额外 LLM。

先复用已有宿主和数据模块，再补基金预测所需的接口。基金代码、信息截止时间和预测时间后续配置；重复舆情保留，去重不作为采集或预测的前置步骤。

| 能力 | 选择与复用范围 | 本项目的适配 | 许可与核验状态 |
|---|---|---|---|
| Agent 宿主、广域搜索、文件和程序操作 | 直接使用当前 Codex 会话及其可用工具；研究方法写成项目 Skills | 约定输入、输出和运行记录；不另写 Agent 主循环或模型 Provider | 使用当前环境；工具可用性以每次会话为准 |
| 基金与市场数据 | 复用 [AKShare](https://github.com/akfamily/akshare)；[fund-rotation-analyst](https://github.com/thincat75/fund-rotation-analyst) 的取数入口本身调用该包 | `market.py` 只选择单位净值接口并规范代码、日期、来源和本次获取时间；不自写 HTTP/JS 解析 | MIT；安装 1.20.2，离线测试及一次真实取数通过 |
| 历史持仓与披露关联 | AKShare 的 `fund_portfolio_hold_em`、`fund_announcement_report_em`；原报告表格用 pdfplumber | 固定范围研究探针保存原响应与包表；`exposure.py` 用 Pydantic/pandas 按截止时间选择整份已给定快照 | 已完成一基金一年的取数及单份原报告核对；不把查询成功视为历史时点可用 |
| 净值事件审计 | requests、BeautifulSoup、pandas.read_html/merge；直接读取 AKShare 同源事件页 | 明确分红基数、折算比例、空表语义和日期关联，不自动调整净值 | 不调用 AKShare 的事件选项，避免其隐藏的最新 NAV 下载；保留 HTTP/字节来源及坏响应 |
| 已知事件的价格特征处理 | pandas 窗口日期关联、现有 sklearn SimpleImputer 与 LogisticRegression | 仅补基金公告的日期和可用时间规则，原样本固定后增加四列遮罩特征 | 入口 `event_mask`；不重写指标、填补器、训练器或评分器，只用于档案开发研究 |
| 类型、CLI 与记录 | Pydantic、Typer、jsonlines、filelock | 仅补基金预测字段、时间约束、方法快照与追加结算规则 | 已接入；第三方版本固定在 `uv.lock` |
| 检索执行与证据关联 | 现有 Codex 搜索工具、Pydantic/账本组件及标准库 hashlib | 保存查询、原始工具文本、可见结果顺序和部分失败；证据显式引用某次结果 | 入口 `search-run`；不重写搜索器，不把调用者记录当作全网覆盖证明 |
| 训练、切分、指标和模型文件 | pandas、scikit-learn Pipeline/TimeSeriesSplit/metrics、threadpoolctl、joblib | 基金日期分组、跨界标签清除、候选选择与结果交接 | 已接入；合成数据训练/推理验证，不主张真实预测收益 |
| 技术指标与非线性候选 | [ta](https://technical-analysis-library-in-python.readthedocs.io/en/latest/ta.html) 的 RSI/PPO/Bollinger；[sklearn HGB](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) | 将单位净值作为 close 序列；固定候选参数并共享原有日期切分，不自行实现指标或树训练 | ta 为 MIT；候选入口 `extended`，效果单独记录 |
| 时间相关的不确定性 | [arch StationaryBootstrap](https://bashtage.github.io/arch/bootstrap/timeseries-bootstraps.html) | 每日先汇总基金配对差异，再交给包计算区间；不自己写采样器 | arch 为 NCSA；入口 `compare`，只描述已有结果 |
| 开发逐例反馈与概率诊断 | 已有 sklearn 验证概率、评分函数、pandas 分组/固定分箱、numpy.average；现有日期与概率校验 | 保留每折训练边界与特征；检查概率分布、恒定概率参照和日期权重；显式概率列对照用numpy比较共同值与缺失范围 | 入口 `case-report`、`probability-report`；小批记录用`--compare-column`，不伪造OOF折，不增加训练器、校准器或额外模型 |
| 历史新闻归档结构审计 | [DuckDB CSV rejects](https://duckdb.org/docs/2.0/data/csv/reading_faulty_csv_files)、标准库 zipfile | 固定 GKG 27 列契约，完整保存坏行及定位；不写 CSV 修复器或额外下载器 | DuckDB 2.0.0，MIT；来源与实测限制见[历史舆情资料](historical-sentiment.md) |
| 历史报纸不确定性因子 | [作者公开 EPU 指数](https://economicpolicyuncertaintyinchina.weebly.com/index.html)、pandas/openpyxl、numpy.log1p | 校验下载文件和页脚，按显式滞后精确匹配基金日期；复用已有 sklearn 实验入口 | 包版本锁定；指数未提供逐日历史版本，仅进入档案开发模式 |
| 历史股票新闻标题 | [CMIN 作者档案](https://github.com/BigRoddy/CMIN-Dataset/tree/3f571a53b81d8f3ea7b3afb9877bdbdbeae54c97)、pandas/openpyxl 的表格读取和字符串聚合 | 校验原文件、保留重复，计算固定字面词频并声明日期假设 | 不启动原项目神经网络；标题来源与限制见[历史资料](historical-sentiment.md) |
| 基金与标题子集关联 | 既有持仓快照选择、标题档案校验、Pydantic 与 pandas 成员筛选 | `title_links.py` 只补快照到明确文件子集的关系及独立时间检查；保留原行引用 | 不增加实体识别、别名库、训练器或自动权重；调用者须说明部分覆盖和档案假设 |
| 日频原文与价格联合建模 | sklearn [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)、[ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html) 及现有价格 Pipeline | 每训练折单独学习字符词表和 IDF，复用原价格预处理、逻辑回归与评分 | 独立研究脚本及合成测试；不引入中文分词、embedding 或外部模型服务，真实效果另行记录 |
| 基金模拟账户与收益看板 | 已评估 [WealthAgent](https://github.com/hkwuks/WealthAgent)，当前采用已有 Ledger/AKShare 加 SQLite、exchange_calendars 与 Streamlit | 新增未来未知净值成交、确认/到账、幂等状态薄适配；不调用 LLM | WealthAgent GPL-3.0 未集成；模拟规则仍有明确假设 |
| Prompt 与 Skill 的候选优化 | 参考 [GEPA](https://github.com/gepa-ai/gepa) 的“候选—评分—反馈”接口；候选内容当前由 Codex 修改 | 评分函数输出数值和失败案例；项目保存候选内容、父版本与评估结果 | MIT；当前禁用其优化运行入口 |
| 指标与小模型研究 | 参考 [RD-Agent](https://github.com/microsoft/RD-Agent) 的因子、模型、实验与反馈分工 | Codex 编写或修改候选；本地非 LLM 程序训练、预测和评分 | MIT；当前不启动 `fin_factor`、`fin_model` 或 `fin_quant` |

`fund-rotation-analyst` 已提供 `collect_fund_data.py`、分析和报告脚本，其数据入口调用 `akshare.fund_open_fund_info_em(symbol=..., indicator="单位净值走势")`。完整采集器还包含持仓、板块、排名和累计净值 fallback。本项目直接调用同一个底层包，避免携带无关流程，也不把累计净值替换成单位净值。[核验版本](https://github.com/thincat75/fund-rotation-analyst/tree/ae560876ffce4db926b508a3fe5330b1a3531929)

日期适配复用现有`experiment._date_column`及pandas，不另写解析器。原取数适配和账本直接使用`.dt.date`，会丢弃输入的日内时间或时区，账本还可能放过字符串`NaT`。现在先执行与实验相同的非空、无时区、午夜校验，再转换日期；`market.py`仅在规范非空净值表时按需导入该函数，事件页下载不因此加载实验模块。该复用不触发训练或网络调用。

AKShare 源码核验版本为 `68f2977203a07d5b3e82d747904f2afb0dc525fc`，实际安装版为 1.20.2；源码和已安装接口的取数路径均已检查。接口提供净值所属日，未提供历史首次公布时间。一次示例 `000001` 取数返回 6032 条记录，末尾净值日期 2026-10-28，获取时刻 2026-10-28T14:11:52Z。该结果验证数据接口可达，不代表历史数据在各个预测截止时已可见。[AKShare 核验版本](https://github.com/akfamily/akshare/tree/68f2977203a07d5b3e82d747904f2afb0dc525fc)

已评估 WealthAgent [`FundPaperEngine`](https://github.com/hkwuks/WealthAgent/blob/05c87a061aae606f82d2b2e29fcae5c433b01a7d/backend/fund_quant/paper/paper_engine.py)（源码 commit `05c87a061aae606f82d2b2e29fcae5c433b01a7d`）：GPL-3.0，JSON 状态覆盖及坏状态静默返回 None，缺少所需的确认、到账和幂等事务契约，因此未直接集成或复制代码。现有 AKShare、Ledger、sklearn、频率基线和 FileLock 继续复用；新增 exchange_calendars、Streamlit 与标准库 SQLite，以薄适配补齐交易时间和账户状态契约。

现金分红继续复用 `PaperStore` 的 SQLite 事务、历史订单与 Decimal，以及 Pydantic 输入校验；现有事件解析器仅提供来源表，不处理权益和资金。新增 `register_cash_dividend` 只补显式核验事件的登记、应收与到账状态，不重写公告采集器或自动改变现有账户政策。范围和限制见[事件处理设计](paper-events.md)。

GEPA 的优化 Skill 明确包含 LLM proposer 和 Claude 子进程入口；RD-Agent 的金融工作流包含自主提案与实现。当前只借鉴接口和实验组织方式，不把它们描述成已有“无需模型 API”模式。只有单独核验过调用链、确认不触发任何 LLM 的纯计算组件，才可进入后续复用清单；本次尚未选定此类组件。[GEPA Skill](https://github.com/gepa-ai/gepa/blob/main/.claude/skills/gepa-optimize-anything/SKILL.md)、[RD-Agent 工作流](https://github.com/microsoft/RD-Agent#-run-the-application)

现有能力对应的具体模块：

1. `models.py` 使用 Pydantic 定义记录和配置；`cli.py` 使用 Typer 暴露工具，原有 Codex Skill 调用这些入口。
2. `market.py` 使用 AKShare 取数，pandas 做列映射和验证。项目没有复制上游源码；使用包管理器安装依赖并保留其分发许可。
3. Codex 原生搜索发现舆情，`ledger.py` 使用 jsonlines/filelock 保存原始证据与方法。重复内容不删除；基金日期、截止时间、重复请求和更正语义是项目新增的领域逻辑。
4. `experiment.py` 使用 sklearn 训练/验证/评分、joblib 保存模型；项目只补基金样本日期关系、候选选择和研究记录。GEPA/RD-Agent 的额外模型入口继续关闭。
5. 新增技术指标和区间估计直接复用 `ta` 与 `arch`。本项目新增的是净值列映射、日期等权配对与结果字段；数据包不提供本项目的基金目标、留出规则或证据账本，因此只在这些领域边界增加适配。
6. `sentiment.py` 复用 Pydantic 定义标注，pandas 计算比例和均值，已有 jsonlines/filelock 账本保存修订及 CSV/清单。当前包不掌握 Codex 实际何时理解材料、采用哪个标注方法，所以本项目补这部分时间和版本约束；没有添加情绪模型、embedding 或第二套检索框架。
7. `gdelt.py` 使用 DuckDB 解析归档并输出拒绝表。pandas 的 Python `on_bad_lines` 回调不会拦截缺列短行，现成 GDELT 下载器也没有本项目所需的大小限制和完整坏行留证；因此仅补本地 ZIP 边界、GKG schema 和审计清单。未复制上游下载器，也未调用第三方摘要或情绪推理服务。
8. `epu.py` 复用现成 Excel 读取、数值变换和精确日期关联，只补源文件契约、非数据行审计及时间假设。`experiment.py` 增加可用时间的明确语义，继续使用原候选、训练器、切分和指标，不为档案研究再建一套实验框架。CLI 消费端按同一批原始字节检查准备阶段的净值/因子哈希。
9. `titles.py` 复用 pandas/openpyxl、既有来源哈希和基金日期键校验，只补 CMIN 三列标题契约、字面包含比例与无记录日语义。`prepare-titles` 与 `prepare-epu` 共用净值裁剪、导出及消费端检查；无需另写训练器、分词器或情绪模型。
10. 检索账本补充可选 `raw_response`，因为结构化结果无法保留手工转录遗漏的工具文本。复用 Pydantic 校验和标准库哈希，不新增解析器；原文、字节数和指纹共同保存，但不据此认证搜索覆盖率或结果清单完整性。
11. 来源日期与内容发生冲突时，仅有哈希和格式校验不足以决定能否继续研究。复用 Pydantic 定义显式 `temporal_integrity` 状态，在现有准备、导出和实验入口检查嵌套来源；质疑或拒绝状态阻止训练。它只执行已记录的判断，不增加时间真实性模型或另建审核系统。
12. 现有 `experiment` 外部特征入口只接受数值，无法把原始文本交给每折内部的词表学习。因此 `text_baseline.py` 用现成 ColumnTransformer 增加文本支路，保留原数值支路、分类器和日期切分语义；没有自行编写 TF-IDF、中文分词或优化器。`run_text_baseline_research.py` 只补固定来源、日期与运行冻结交接，不扩大生产候选集合。验证文本只调用 `transform`，符合 sklearn 的[防止数据泄漏约定](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)。
13. Zenodo 固定记录的来源驱动复用 requests、标准 CSV 和 hashlib。新增部分是固定 44 文件、发布者校验值、字节与时间预算及失败记录；它不发现网站、不修复内容、不生成模型特征。下载与离线审计分开，结构完成仍保持时间未验证。
14. CMIN 原标题的接入只补来源交接：复用 `titles.read_cmin_titles` 及其行审计，用 pandas 按日保序拼接，再调用已有文本研究脚本的价格样本校验、档案连接和评估函数。数值词频入口不能把标题原文交给训练折内的 TF-IDF，所以另存薄适配脚本；没有复制训练、切分或评分实现，也没有因 Zenodo 来源失败而放宽其旧协议。
15. GKG 的单段诊断使用 pandas C 引擎的单字符记录终止符和标准 `csv` 读写。现有整表审计按物理行报告错误，不能解释字段内部的换行；新增纯函数只验证调用者已明确边界的 27 字段记录，保留内部 LF 并要求逆变换字节相同。不增加边界发现、通用修复或自动合并逻辑，也不改变原审计的 `partial` 判断。
16. AKShare 持仓接口已有网页解析，但没有原响应留存、总时间预算和披露版本绑定。研究探针在隔离 Python 进程中局部替换包的请求对象，复用原解析函数；只补固定两请求、原字节保存和失败交接，不复制 HTML/JS 解析器。原报告核对使用现有文档工具中的 pdfplumber，未增加项目运行依赖。持仓快照选择则复用 pandas 的连接、筛选、排序与分组；报告期优先和未知状态是本项目新增的业务规则。
词典特征的后续评估沿用 `text_baseline` 的逐折训练与评分，只增加显式数值列参数。现有生产实验入口会重新划分留出区间，不能直接保持已固定的 708 个开发样本，所以没有强行套用该入口。四个词典特征使用 numpy/pandas 变换，训练仍由 sklearn Pipeline 完成；不复制另一套验证循环。
固定非线性对照继续使用这个入口，显式选择 `experiment._pipeline("hist_gradient_boosting")` 与原 `TREE_PARAMETERS`。文本路径只允许逻辑回归，避免将稀疏 TF-IDF 隐式转为稠密矩阵。`run_lexicon_research.main(data_dir=...)` 接受新的冻结目录和已有特征路径，并核对估计器与参数声明，不新建树训练或评分代码。
17. 中文情绪词频复用 [cnsenti 0.0.7](https://pypi.org/project/cnsenti/0.0.7/) 与 [jieba 0.42.1](https://pypi.org/project/jieba/0.42.1/)，均为 MIT；只调用 `Sentiment.sentiment_count`。`lexicon.py` 补显式词典冲突规则、原输入哈希和进程隔离，因为上游加载自定义词典会修改 jieba 全局状态。它不重写分词或计数，也不调用副词/否定打分接口。完整 `cntext` 包会引入 OpenAI、Ollama 等依赖，其 NumPy 约束也与当前项目冲突，未安装。已核验 PyPI wheel；`cnsenti 0.0.4` 的负词典分支误加载正词典，故不采用该旧版。`0.0.7` 的计数源码与所查仓库版本只有空行差异；发布文件哈希由 `uv.lock` 固定。[仓库源码](https://github.com/hiDaDeng/cnsenti/blob/87a0009862d3c3b175fcde6d88717c42f62f0a93/cnsenti/sentiment.py)

另外核验了两个新闻采集候选。CNEquity 的新闻目录明确将 `news_headlines` 标为 `snapshot_only`；`flash_news_wire` 是同一来源的视图。按日期查股票新闻仍从最新页面向前翻，最多 100 页，不能保证十年历史。它保留原响应及 UTC 获取时间的契约可参考，但规范化入口硬编码去重，不能直接代替本项目保留重复的输入。仓库为 Apache-2.0；当前未安装。[目录](https://github.com/rootSunc/CNEquity/blob/main/docs/zh/datasets/catalog.md)、[采集入口](https://github.com/rootSunc/CNEquity/blob/main/src/cnequity/adapters/eastmoney/news_feed.py)

realtime-news-etl 的 `news-cn` 使用 GDELT 事件 export，默认国家为 SA；地理筛选不等于中文筛选。历史日期用于选归档文件，正文仍在运行时重新抓取，不能恢复历史网页版本。部分路径强制去重，daily 模式还排除 `AvgTone` 在 −10 至 10 之外的记录，因此不适合直接研究原始重复和极端语气。README 声称 MIT，但核验时未见 LICENSE 正文或包许可声明；不引入该框架。[配置](https://github.com/tabaqatdev/realtime-news-etl/blob/main/src/news_cn/config.py)、[流程](https://github.com/tabaqatdev/realtime-news-etl/blob/main/src/news_cn/pipeline_cli.py)

第三方包 API 依据：[Pydantic](https://docs.pydantic.dev/latest/concepts/models/)、[Typer](https://typer.tiangolo.com/)、[jsonlines](https://jsonlines.readthedocs.io/en/latest/)、[filelock](https://py-filelock.readthedocs.io/en/latest/)、[sklearn Brier 指标](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)。依赖完整解析由 `uv.lock` 保存；没有将现成模型、通用文件解析或 Agent 框架重写进项目。WealthAgent、GEPA 和 RD-Agent 尚未安装或集成；若后续整合 WealthAgent 源码，需按实际用法处理 GPL-3.0 要求。

### 雪球原始数据客户端的复用核验

检查并在隔离研究环境安装 [CNQQC/xueqiu-mcp](https://github.com/CNQQC/xueqiu-mcp/tree/9a605a26608ad3dca3571bb98dfd983fd30e3de0) 固定提交，许可为 MIT。实际只调用 `XueqiuClient.get`，复用上游 HTTPX 客户端、匿名令牌获取和有限重试；未启动 MCP 服务、浏览器或登录流程。已读该调用路径的 `__init__/client/auth/cache` 源码并核对安装字节，没有额外模型调用；这不等于审核了整包所有工具。研究环境位于 `cache/xueqiu-probe-env`，项目依赖和 Codex MCP 配置未改。

构造函数传空 Cookie 仍会查环境和保存的凭证，因此探针独立进程清空 `XUEQIU_COOKIE`，将 `XUEQIU_COOKIE_FILE` 指向研究目录中不存在的文件，并断言没有用户 Cookie。调用关闭缓存、并发为1，总预算90秒、每请求15秒。HTTPX [事件 hooks](https://www.python-httpx.org/advanced/event-hooks/)保存每个实际请求与响应正文，不保存凭证头；正文是 HTTPX 解压后的字节。一个逻辑搜索实际有匿名初始化、重定向和数据请求，共3次HTTP请求，上游统计计为2次。初始化、重试与重定向不能混称为帖子查询次数。

原始客户端比上游可读文本输出更适合证据交接：列表格式化会截短正文，评论失败可能被省略，`get_post` 默认可触发浏览器补全文。上游 `strip_html` 还会把含 `alt/title` 的表情图片统一转成“图片”。项目新增 `evidence_text.extract_html_evidence`，仅用已有 BeautifulSoup 保留这些文字、原HTML、图片属性与链接；不重写采集器或推断图片情绪。真实调用、版本、失败和原文见本地 `data/research/xueqiu-reuse-audit/`，不把本次当前帖子探针称为历史语料或全网覆盖。

对已成功读取正文的2019年帖子 `130094113` 另试匿名评论入口，要求第一页5条。`/statuses/comments.json` 的两次上游请求均返回HTTP 400、错误码 `10022`（用户未登录）；含初始化重定向共4次HTTP请求，上游计数为3。调用方没有再试，也未启动登录或浏览器。正文可读不等于评论可读，此结果不能记为0条评论。[实际响应与判断](../data/research/xueqiu-historical-comments/assessment.json)

继续复用同一原始客户端的用户时间线入口，取得5条记录，其中3条 `text` 为空、`description` 非空，但 `truncated=false`。因此增加 `extract_post_evidence` 薄适配，复用 Pydantic 严格字段校验与已有 HTML 解析；只补材料层级交接，不重写 HTTP、采集或语义模型。源端标志保持原样，正文完整性始终待核验。[实际案例](historical-sentiment.md#从作者时间线定位历史原帖)

2026-11-02再次复用已保存的有界探针与安装字节核验，未新增采集实现。一次“基金”搜索请求5条并指定 `sort=time`，实际返回10条旧新混排记录；不能把该响应当作最新列表。另一现成热门入口返回5条当天摘要，前三条经原详情入口取得正文。共5次逻辑调用、15次实际HTTP请求，上游统计为10次；均保留实际字节和时间，没有登录或浏览器回退。[本轮来源与材料范围](research.md#复用雪球客户端取得当天小批次)。

2026-11-13复用同一客户端的证券讨论请求，参数 `symbol=F003096,count=3,page=1,source=user,sort=time` 实际返回三条倒序材料，其中两条来自近四日。原记录中的“中欧医疗健康”均指跨境医疗产业母基金，逐字段与正文检查的003096直接引用数为0。代码形状校验和服务端查询参数只能确认请求内容；材料归属继续依据原文、证券链接及产品文件判断。上游将裸六位代码按股票规则归一化，F前缀在此次调用中作为显式发现线索保留。原始客户端、HTTP hooks及正文提取直接复用，新增依赖数为0；[实际记录](research.md#可读个人表达的三路试采)。

还读取了 MIT 许可的 [Analysis-of-Guba](https://github.com/yujiaheng0506/Analysis-of-Guba/tree/fef32a249a70683f7182a840a3525d280e06515a) 固定版本的解析器、爬虫和许可证，核对三个 Git blob，未安装或执行。列表日期通过初始文章年份及月份顺序推算，部分不支持的链接回退到当前年；清理日期文字会丢失“修改”标记。所查循环还依赖浏览器、MongoDB 及刷新重试，未提供本项目所需的逐帖日期核对与有界原响应交接，因此不直接采用。[源码检查记录](../data/research/original-discussion-discovery/crawler-assessment.json)


### 研究队列价格上下文

`cohort_context.py` 复用已有收益计算和 pandas `merge_asof(direction="backward")` 关联日历快照，再用现成均值、比例和标准差计算四个数值特征。现有入口缺少“同一固定队列、相同最新来源日期、最大日龄”的交接约束，因此只新增该适配及来源审计；训练、时间折、缺失填补与评分仍调用 `experiment.run_experiment`，没有新建训练框架。这是价格对照能力，不是舆情模型。[接口](usage.md#构造研究队列的滞后价格上下文)；[pandas时间关联文档](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html)。

### 原始论坛归档的复用

V2EX归档取得复用已有 `huggingface_hub 1.15.0` 的 `hf_hub_download` 和 `hf_xet 1.5.0`，显式指定数据集类型、固定commit和 `token=False`，关闭隐式凭证；没有加载模型或执行远程数据集脚本。标准HTTP失败后才另存方案启用SDK的Xet传输，保留旧失败；SDK内部请求数未逐个审计，不把一次文件下载写成一次HTTP请求。[官方单文件下载接口](https://huggingface.co/docs/huggingface_hub/en/guides/download)

离线扫描复用标准 `gzip/json/hashlib`，候选计数复核使用pandas。现有CSV档案入口不能表示主题正文、嵌套补充和各自时间，因此新增 `forum_archive`，用Pydantic校验这些字段，再用pandas聚合，不重写下载器或JSON解析器。`run_forum_text_research.py` 只补固定来源和共同日期交接，实际训练、时间折、TF-IDF及评分调用原有 `run_text_baseline_research.evaluate`。[来源范围与局限](historical-sentiment.md#v2ex-原始主题归档)和[调用边界](usage.md#研究原始论坛归档)分别记录，原始文件保持在忽略目录。

标题范围研究继续使用该适配器，只增加显式字段、节点及标准库 `re` 标题筛选。不同候选范围通过协议路径交给同一入口；分折参数传入原有 sklearn `TimeSeriesSplit` 封装，不复制训练循环或新增分折实现。规则变化和分折变化分别留存协议，默认行为保持原配置。

### 投资表达概率的日频接入

`expression_features` 直接调用共享 ComplementNB、`predict_proba`、原论坛日频聚合与 pandas均值，不重写分类或数量统计。新增约束是分类训练截止、同样的文本前缀、主帖范围与逐条来源概率交接；它不补全网情绪或删除低分材料。收益评估仍调用 `text_baseline.evaluate_development`，只增加显式 `expression_` 数值列和 sklearn原生 `test_size` 参数传递。旧词典运行器硬编码708个样本和特定词典列，无法接收本轮新日期，因此新增来源/冻结薄适配；文件锁、1200秒时限和独占结果保存复用 `run_attitude_research.main`。三组价格模型及评分均为已有实现。

词频命中追踪复用同一隔离子进程中的 `jieba.lcut` 与 `cnsenti.Sentiment` 已加载的词表，仅附逐词归属并核对上游计数。原 `sentiment_count` 不返回具体命中，因此补可选 `include_matches`，默认入口保持原行为；未重写分词器或情绪算法，也未对失败案例修改词表。

当前亏损焦虑的首批源文本标注仅使用现有Pydantic校验、标准库哈希/计数及sklearn `TimeSeriesSplit` 做数量预检；没有新增训练器。旧分类标签不能表达当前亏损情绪和退出时态，因此另存字段及协议。预检发现正例不足后未调用现有拟合入口。

补样后新增 `loss_distress` 二分类薄适配。Pydantic子类复用原ID/日期/文本验证，共享诊断引擎接收显式类别和评分器，继续调用同一 `attitude.build_candidate` 与sklearn `cross_validate`；没有另写训练循环或分折算法。原三分类公开入口及三个配置的合成输出保持一致。新驱动只补标签—原文—日期折的冻结核对，文件锁、硬时限和结果独占写入仍用原研究运行器。首次诊断未识别任何验证正例，未导出或采用模型。

广义风险表达试标注仍只用Pydantic、哈希和计数，没有新建分类器。扩展来源继续使用Codex搜索、已有 `search-run` 及已核验的雪球原始客户端；原帖详情探针直接复用旧入口，仅另设协议和独占输出目录。HTML正文交接调用现有 `extract_post_evidence`，未重写采集、重试、解析或模型框架。取得正文不代表通过历史日期核验，当前原帖因后续编辑时间而暂不进入训练。

集思录讨论页的薄适配 `discussion_html.extract_jisilu_page` 继续使用已安装的BeautifulSoup与 `extract_html_evidence`。原入口无法区分整页中的主帖、回复、点赞者与各自日期，因此只补页面结构选择和身份交接；没有新建爬虫、时间推断器或情绪模型。真实页面通过curl有界读取，lxml独立核对回复ID、顺序、作者及日期原文。来源URL仍由广域搜索发现，这一适配不限制研究只使用该论坛。

42条跨社区标注的选择复用标准库SHA256和日期解析，字段约束用Pydantic，另用pandas复核排序与候选日期；没有新增标注平台或训练器。迁移诊断现已由 `market_risk` 复用 `expression` 的共享固定切分检查和评分引擎，独立声明二分类标签及任务名；训练频率、逻辑回归、ComplementNB仍是同一组现成候选。旧三分类三种配置的合成输出完全一致。新驱动只补两种原标签Schema的投影和冻结核对，继续使用既有锁、时限及结果保存。首次实验未通过继续条件，没有导出模型。

训练期63条补充标注继续复用已有本地原文、Pydantic和pandas，不重新采集、另建标注系统或训练器。只新增独立协议与判断记录，保留原标签及日期边界；原始材料与标注仍在忽略目录。原迁移驱动只接收单批训练来源，因此扩充仅补显式多批投影与哈希核对，训练和评分继续复用 `market_risk.evaluate_transfer`。

扩充交接现已在同一驱动中实现：`protocol_path` 选择独立冻结协议，`_training_frame` 复用原 `_frame` 核验各批，pandas按声明顺序拼接。只增加批次计数、主题交叉和日期边界检查；模型、评分、文件锁、硬时限及失败保存全部沿用现有入口。默认单批投影经合成测试核对不变。真实扩充实验仍未通过继续条件，不能把接口完成当作预测能力改善。

### 论文原始股吧工作簿的复用

[EMM原始数据](https://github.com/irfanICMLL/EMM-for-stock-prediction/tree/5a7a5e6b327a2374e5902bed0b0c65aa519ac297/sentiment_analysis/data/POSTS)的取得与核验复用GitHub连接器、requests流式下载、hashlib和pandas，未复制上游Python 2或MATLAB训练流程。现有xlrd在600605文件上失败后，采用[pandas官方支持的calamine引擎](https://pandas.pydata.org/docs/reference/api/pandas.read_excel.html)读取；其余9份与xlrd逐单元格一致。

首次来源审计通过uv临时环境使用 `python-calamine==0.9.0`；日频接入后已将此版本加入项目依赖与锁文件。读取参数为 `engine="calamine", dtype=object, keep_default_na=False`，避免把原文中的NA等字面文本自动变成缺失。原始表和原失败均保留，不自行编写Excel解析器。[来源范围与局限](research.md#新原文来源10只股票的139677条历史讨论记录)。

新增 `emm_archive` 只补多工作簿身份、结构与日频交接。原有 `forum_archive` 读取嵌套JSON主题，不能直接读取这些Excel文件；原有论坛运行器的来源核验也绑定V2EX。新的 `run_emm_text_research` 提供独立来源核验，并注入已有论坛运行器，继续使用同一锁、预算、失败留存、价格特征、TF-IDF、逻辑回归和评分模块。共享评价器仅新增 `validation_dates` 参数传递，缺省切分保持原行为；没有另建训练器，也没有使用上游情绪分数。

正则化研究同样使用现有sklearn `LogisticRegression.C`，只新增显式参数传递与结果记录。原入口将C固定为1，无法表达新假设；不为此复制训练循环或手写概率校准。对照C和文本模型C分别记录，旧协议缺少新字段时保持原设置。

直接语义标注使用当前Codex判断，标准库哈希固定抽样、Pydantic校验标签和引文，pandas独立重选核验。完整日期覆盖复用试标注的 `Review`，只用本地薄适配将索引绑定到新清单并拒绝重复保存；旧100条判断原样导入。没有重建标注平台、分类器或LLM调用链。未标注记录保持缺失，金融比较继续留给已有评估入口及后续独立协议。


### 跨平台材料的对象关联

本轮16条语境复核复用现有证据ID、文件哈希和 `Ledger.add_method` 快照。现有 `AnnotationInput.rationale` 已能表达关联依据，因此不另建实体解析器或基金打分框架；当前缺口是来源依据。持仓选择器不会认证给定快照的新鲜程度，舆情聚合也不会按 `relevance` 自动加权。[来源检查与调用边界](source-context.md)。


### bilibili评论客户端的发布包核验

先前GitHub当前树只剩README，但 [PyPI 17.4.2发布包](https://pypi.org/project/bilibili-api-python/17.4.2/)仍包含源码。本轮取得wheel，SHA256为 `91e002b2e0bcd3eb50239e35ceb849133b574f407a92a06636e1de1031b6d09d`，与PyPI元数据一致；GPL-3.0许可证随包保存。在 `cache/bilibili-probe-env` 安装后，158个包文件与wheel逐字节一致；没有加入项目运行依赖。

评论取得复用 `comment.get_comments`、`bvid2aid` 与HTTPX。薄探针只补空凭证、请求边界、原响应留存和关闭处理：关闭自动buvid、ticket与环境代理，每个所选视频只读第一页，重试次数设为上游含首次调用的1。HTTPX事件钩子拒绝其他端点、写请求、翻页、重复请求和非空凭证；每请求15秒，总预算45秒。没有复制签名算法或另写评论采集框架。

两个视频均返回HTTP200/APIcode0，但响应字节完全相同，`replies=null`，页码、页大小和数量全为0。另用requests按包内公开视频元信息入口核对ID与评论数，两次均HTTP412；未重试。因此只确认包调用及关闭完成，无法认证有效空页，更不能填入零情绪。本轮共4次数据HTTP请求，未取得评论；包下载和依赖安装另计。原76条证据保持不变，四份数据响应已登记为未确认或失败的检索记录。

源码、依赖清单与安装核验在本地 [bilibili-release-audit](../data/research/bilibili-release-audit/download.json)，单次探针、冻结协议及结果在 [bilibili-comment-probe](../data/research/bilibili-comment-probe/verification.json)。探针没有接入正式采集；本批停止尝试这些端点，继续其他可读来源。


### 采集材料概览

现有舆情聚合面向已标注基金快照，不能直接显示未标注材料的来源层级和账号缺失。`coverage.py` 复用原 `Evidence`/Pydantic校验、Ledger只读入口及pandas分组计数，仅新增截止选择与统计字段。声明键的唯一数量只是诊断，全部重复证据仍保留；没有另写采集器、身份匹配或去重流水线。[命令与字段](usage.md#查看已采集材料的范围)。

`search-coverage`补充检索阶段的范围：原证据概览不包含尚未登记为证据的检索结果和失败调用，`records search_runs`则只输出完整记录。新入口在同一`coverage.py`中复用`SearchRun`校验、Ledger读取和pandas分组，补充完成时间／显式调用ID选择及跨调用域名计数。原查询参数原样展示，不另写平台识别、搜索或网页可读性判定，也不添加依赖。[用法与边界](usage.md#查看实际检索返回范围)。

用上一轮跨平台批次的6个调用ID验证：从249条账本输入中选出6条，保留62个URL条目、4次`completed`和2次`partial`。独立使用标准库`urllib.parse`和`Counter`核对逐次及汇总域名计数，查询、参数、错误说明均与原记录相同，账本字节未变。这里包含带URL的错误页，62不是可读正文数。新增9项同步离线测试，本地全套1,480项通过；实际交接保存在`data/research/search-coverage-tool/`。

小批材料审阅需要核对明确选中的证据，原时间和基金筛选不能表达任意批次。因此在同一请求与CLI中增加可选ID清单，复用全部原统计与时间检查；不存在或重复的ID报错，不静默缩短输入。没有新增分析器或修改舆情聚合、模型特征及旧实验结果。

用消费讨论批次的4个证据ID核验：289条输入中仅选中这4条，按来源域名分为集思录3条、新浪1条；原账本字节哈希未变。显示作者名和原始日期仍保存在原证据中，但未提供稳定账号ID或归一发布时间，概览如实报告这些缺失，不从名字或日期文字推断。核验输出保存在本地`data/research/batch-coverage-selection/`。


### 东方财富公开作者列表的协议复用

网页提取两个作者主页时只得到页脚，知乎作者页返回403。一次浏览器导航和两次同页状态读取超时，期间库存确认同一标签页存在；没有取得正文、没有重开导航，也未认证标签页已关闭。这是工具读取失败，不能解释成作者没有帖子。

转而检查 [RSSHub个人帖子路由](https://github.com/DIYgod/RSSHub/blob/d5e4fba8b2116e284d8a17c2e94faf15f7e74093/lib/routes/eastmoney/gerenzhongxin/guba.ts) 和 [eastmoney-monitor客户端](https://github.com/playWithMySelf/eastmoney-monitor/blob/3875b86687883f5e9e9daf05bb485614f23923ee/eastmoney-monitor/core/client.py)。源码均固定commit并核对Git blob；RSSHub的MIT许可正文已保存。另一个仓库README声明MIT，但所查树未见独立许可证；未安装或执行该项目。其请求失败与源结果缺失均返回空列表，也不适合直接当作有效零条记录。

本批只复用两个项目已写明的公开请求协议，运输与解析使用项目已有requests、JSON和BeautifulSoup入口，未移植RSSHub服务器或另写客户端。需要保留原始字段及失败，故没有直接使用RSS转换后的时间和描述。两个作者ID均来自上轮文章的实际作者链接；每个参数版本各请求一次第一页10条，超时15秒、无重试或重定向，没有登录和额外模型调用。源码读取与4次数据HTTP请求分别计数。

`filterType=2` 与 `filterType=0` 的本批结果差异明显，后者给出了10月30日和11月2日更新；不能推断参数的完整官方语义或未来可用性。`post_content` 中的203字符截断仍是摘录。RSSHub的股吧文章URL规则在4个选帖上未能通过网页工具读取；改由源记录中一致的 `post_source_id/ArtCode` 构造财富号候选地址，4次只成功1次，并核对了标题、作者及开头。失败和原摘要分别留存。

协议、源码和40条原始返回在本地 [current-author-entry](../data/research/current-author-entry/verification.json)；本轮未增加项目依赖，也未启用轮询。

列表离线交接现由 `eastmoney_evidence.extract_eastmoney_author_list` 提供。原帖子入口只认识 `text/description`，不认识此接口的响应状态、`post_content`、独立问答和转述字段，因此新增字段适配；验证继续用Pydantic，HTML解析继续用 `extract_html_evidence`。没有新建网络客户端、时间解析器或情绪模型。完整原响应和重复行保留，坏行导致本次交接失败，不沿用客户端“失败返回空数组”的行为。[字段说明](usage.md#整理社区-html-证据)。

### 短窗口舆情方向演练

[短窗口研究入口](../autoresearch/classic-261028-2237/run_small_window_sentiment.py)复用 `experiment.build_features/_pipeline/_metrics`、pandas按日期聚合及numpy概率裁剪，不另写特征算法、优化器或评分器。原交叉验证入口面向长序列候选训练，不能直接表达“固定价格模型＋预先指定方向修正”的五日演练，因此只增加冻结资料与共同日期交接。运行锁、独占结果和失败留存继续使用 `run_attitude_research.main`；新增可选 `max_seconds`，默认1200秒保持不变，本批指定120秒。实际HTTP和网页原响应已留存，编码失败后的原始字节读取复用requests，正文提取复用BeautifulSoup及 `extract_html_evidence`。入口需要本地原资料和冻结文件；该批已完成，再次执行会拒绝重跑，不能修改旧冻结来冒充新实验。

## 新浪评论的协议复用与离线交接

先查现有客户端，再测试页面声明。核验了 [NCspider 的新浪入口](https://github.com/build2last/NCspider/blob/fd0067fa1199effa78aa3379b1ebddb8f55ae73c/news/spiders/sina.py)（MIT、Python 2/Scrapy）及 [News-Collector 的评论函数](https://github.com/mazicwong/News-Collector/blob/30915477fd46030fdea10fabcae401fedf021789/website/getcomments.py)。两者均使用 `comment5.news.sina.com.cn/page/info` 与 `channel/newsid`；前者解析失败后静默跳过，后者只取热评并重新格式化字段，GitHub许可证入口未识别其许可证。没有安装、执行或复制源码，只复用已核验的请求协议。RSSHub一次代码搜索未命中该端点，不据此断言没有其他路由。

一篇已保存的新浪移动文章还声明了 `cmnt.sina.cn/aj/v2/list`。单次请求得到HTTP 200，但API返回“非法请求”，随即停止该入口；它不是成功的空评论。两个基金相关文章通过旧协议返回成功、新闻ID匹配、列表为空。再从财经专题实际链接选择一篇收盘报道，仅查第一页，得到4条普通列表评论和1条重复热评。源 `total=33/show=4`、嵌套回复与本次读取范围分别保留，不按总数补齐样本。

项目已有 requests、标准 JSON、Pydantic 与 BeautifulSoup，无需引入另一套爬虫框架。新增 `sina_evidence.extract_sina_comments` 只补离线契约：核对页面绑定、拒绝失败或坏行、保留两个列表和原始字段，正文继续复用 `extract_html_evidence`。网络请求、发现来源、语义判断和账本仍走已有入口；不解析其他嵌套回复，不自动产生情绪标签。真实响应逐项核验与合成测试分别留证，原始账号及响应仅存本地忽略目录。[本批核验](../data/research/sina-comment-probe/verification.json)。

## 网页工具返回的只读来源检查

上轮临时脚本把正文长横线误作分隔符，修正后又漏出3条多行标题。既有 `SearchRun` 只核对原文哈希和大小，不解析供应工具的文本结构；HTML解析器也不适用于这类工具包装文本。因此补 `web_response.inspect_web_response` 和一个Typer入口，复用标准正则、SHA256、现有Pydantic URL／结果契约与1 MiB上限，不新增依赖或搜索器。

对上轮4份完整原响应，得到20、16、4、1个来源块；前两份旧清单只有18、15条，检查报告不匹配。4块的读取响应包含1个无URL错误头，单列保留，不能冒充已读原帖。原文区间与独立关联清单一致，旧检索和证据账本哈希不变；未新增网络、净值或训练调用。[本批核验](../data/research/web-response-inspection/verification.json)。该模块只处理已观察到的工具文本格式，多个可能分界或未知格式直接拒绝，不能用于认证全网完整性或自动回写历史记录。

三月短窗口直接复用 `run_small_window_sentiment.load_samples/evaluate`，仅由本地冻结启动文件指定新的资料目录；旧研究源码、模型、评分器、运行锁和120秒预算不变。来源交接使用新 `inspect_web_response`，8份真实工具返回全部核对标题／URL清单。没有为新窗口复制训练实现或改写十月冻结；[本批原始资料与计算核验](../data/research/march-small-window/evaluation-verification.json)记录非盲和覆盖偏差，结果只入开发实验账本。

持有理由小批次中的真实搜索返回还包含3个正文数字引用，原检查器因其并非来源头而拒绝整串。现在沿用同一正则、字符区间和哈希入口，仅识别正文内已观察到的数字标记并单列；没有新建解析框架、删除标记或放行未知格式。对原响应得到19个来源和3个正文引用，关联清单另存，原 `partial` 检索及空结构化清单保持不变。[实际返回核验](../data/research/body-citation-inspection/verification.json)。

六月短窗口继续用同一 `run_small_window_sentiment` 模块，由本地启动文件切换输入目录，未新增训练器、特征或评分实现。9份网页工具返回通过现有来源检查；失败HTTP另存原始字节与错误，不能套用网页工具格式认证。现有账本追加检索、证据、方法和开发实验，旧三月、十月输入冻结保持原样。[本批核验](../data/research/june-small-window/evaluation-verification.json)。

## 复用检索草稿转换

近期各批 `register.py` 重复执行来源清单投影、错误块与结果序号映射及 `SearchRunInput` 构造。既有 CLI 只能检查原串或登记已整理 JSON，缺少中间转换。因此新增 `web_capture.prepare_web_capture` 与 `prepare-web-capture` 命令，组合已有 `inspect_web_response`、Pydantic 和标准 JSON，不新建解析器、抓取器或登记机制，不增加依赖。转换保持只读；明确声明的状态、原返回及重复来源进入草稿，再交给原 `search-run`。未知格式和混合操作仍拒绝，材料语境由 Codex 阅读判断。

用六月、操作理由和退出表达三批的18份实际保存返回核验，生成请求的全部字段与旧记录一致，包含混合成功／错误块和全部失败的点击。未重复登记检索或改变任何账本、旧金融输入冻结；证据仍为180条。[实际交接核验](../data/research/web-capture-preparation/verification.json)。另有22项新增离线测试验证重复、索引、时间、状态及CLI交接；本地全套1,385项通过。此结果证明转换保持既有记录内容，不认证来源观点或预测能力。

后续跨平台退出小批次已用同一入口处理3份新返回，原来源头数量分别为19、3、1。调用者声明部分读取范围，转换模块保留标题头及重复URL，再由现有账本登记11份选定摘录；未复制来源投影或修改解析器。[来源与交接核验](../data/research/overseas-exit-batch/independent-verification.json)。

基金关联单例演练直接复用 `run_small_window_sentiment.load_samples/evaluate`：其日期列表也能接收单个日期，无需新写训练或评分逻辑。中文日期用pandas显式格式转换，原始字符串与归一值同时保留，追加证据只选择一次。首次清单路径校验失败后，仅修正输入路径交接，原冻结及失败记录保留，未修改共享研究源码。[输入与结果核验](../data/research/fund-linked-single-case/evaluation/evaluation-verification.json)。

消费基金动作案例需要解除旧加载器固定161725的限制，并把动作与情绪口径分开。新增 `run_action_case_research` 只组合已有Pydantic证据契约、哈希读取和 `experiment.build_features`，再调用原 `run_small_window_sentiment.evaluate`；没有新模型、评分器或运行循环。旧窗口源码保持不变。人工判断决定动作及基金关联，代码只检查已封存的引用、时间和下一条净值，不认证交易或理解文本。[动作入口说明](usage.md#研究单条买卖动作)。

行业股票动作需要保留实际交易对象和基金代理依据，显示时间材料还需要独立的档案时间假设。`ActionCase` 用同一Pydantic契约补充这些字段，加载器核对协议选择，报告传递完整口径。价格特征、模型、评分和120秒运行器继续复用原入口。默认口径为基金产品及首发时间，新档案口径由案例与协议共同显式选择。

动作案例的周末观察复用标准库日期比较与原净值相邻记录校验。新增 `cutoff_date` 区分净值基准日和信息观察日，`tracked_index_proxy` 复用已有对象及依据字段描述共同指数关系。模型、训练边界和评分器沿用原实现。

## 登记预测的逐例反馈

现有 `case-report` 要求实验开发折元数据，不能接收日常预测和延迟结算；`score` 只有聚合指标。新增 `Ledger.forecast_report` 和 `forecast-report` CLI 只补两类记录的只读关联与逐例字段。沿用原 `Forecast/Outcome` 契约、FileLock、最新结算选择、`Ledger.score` 和 sklearn 指标，不把正式预测包装成实验折、不另建评分器或训练流程。汇总与案例在同一锁内读取，原始依据和引用完整保留。[用法](usage.md#结果与研究反馈)。

两个方法的原始 `score` 可能覆盖不同日期和基金。`forecast_comparison.compare_forecast_cases` 只补报告中的方法选择、共同案例关联和不匹配原因，继续使用 `Forecast/Outcome`、`comparison._paired_frame/_daily_differences/_mean_differences`；后者沿用 sklearn 的日期等权分数差。适配内部字段不赋予正式预测“实验测试集”身份，不另写指标、Bootstrap 或模型选择器，也不为小样本输出点估计强制补足长序列。CLI 只读取已保存报告并附哈希，没有新依赖、网络或账本写入。

## 近期价格窗口研究

现有实验入口固定使用扩展训练折，旧近期先验入口只拟合常数频率。`run_recent_price_research` 仅补固定252目标日的训练子集与三候选交接：先调用既有开发投影和 `reconstruct_folds` 复原原价格案例，再使用 `experiment._pipeline/_metrics`、sklearn DummyClassifier及原独占运行器。原方法代码和分折不改，不新增优化器、数据源或生产候选。结果及拒绝采用的判断见[研究记录](research.md#缩短价格模型训练窗口本轮未改善预测)。

按日更新另用 `run_daily_price_research`：原入口每折只拟合一次，不能表示先产生预测、再让更早结果进入后续训练。新适配只新增按已有评价基础日选择 `target_nav_date < base_nav_date` 的训练子集，再调用相同252日选择器、Pipeline、DummyClassifier和评分函数。冻结加载和运行锁／硬时限继续复用原研究脚本。完整完成的日期用已有jsonlines独占追加到进度文件，失败保留、不恢复重跑；没有另建在线学习框架或调度器。该研究仍为历史顺序演练，不能把已见开发标签的逐日可用假设称为真实前向成绩。


基金身份与投资范围核对复用requests取原文件、Poppler提取和渲染、现有Ledger登记来源；新增内容仅为[研究参照清单](../config/research-fund-identities.json)和材料关联审阅。`exposure.HoldingsSnapshot`需要实际持仓与可用时间，本轮产品概要不能满足这个契约，因此没有将投资目标伪装成持仓，也没有重写快照选择器或新增产品爬虫。清单由当前Codex按需查阅，不是自动运行配置。

两份2025年一季报的[持仓清单](../config/research-holdings-2025q1.json)继续复用缓存PDF、requests、Poppler与同一选择器。现有入口不提取PDF表格，因此本轮只对三个已视觉核对的表格作有限行适配，没有新增通用PDF框架。原始行和分组保留；来源哈希、四舍五入权重及截止边界单独核验，没有更换模型、聚合器或预测流程。

编号网页摘录复用 `prepare_web_capture`、既有来源边界检查器及Pydantic契约。旧入口能生成来源清单，但不能按行截取，研究脚本曾各自重写切分。新增 `extract_web_excerpt` 只补显式行区间、缺失／歧义检查和哈希交接；标准库处理项目已观察的工具格式，不解析网站HTML，不新增爬虫、SDK或LLM。它已用于本轮雪球原帖／回复与B站元数据，详情见[使用说明](usage.md#从实际工具返回准备检索草稿)。

固定概率混合研究直接读取已冻结的日更预测，用 `numpy.average` 计算事先指定的两个0.5权重，复用 `experiment._metrics`、`comparison.compare_result` 和原独占运行器。它不需要新的训练器、集成学习框架或优化器，也未增加生产入口；协议见[price-prior-blend.toml](../config/price-prior-blend.toml)。本地一次性脚本与执行源码哈希随研究冻结保存，原模型不重新拟合，失败候选保留结果并拒绝采用。

## 公开播客页的评论读取

本批小宇宙原页的HTML同时提供JSON-LD节目元数据和`__NEXT_DATA__.props.pageProps`，后者含节目与20条主评论及部分回复。现有网页摘录入口只能处理显示文字，不能取得隐藏在公开HTML内的评论ID和创建字段，因此用已有requests下载一次、BeautifulSoup定位JSON脚本、标准库json解码，再将选定评论原`text`交给`EvidenceInput`。节目HTML说明复用`extract_html_evidence`。没有执行网页脚本、另建爬虫、调用私有接口或转录服务。

这是对已观察页面的有限字段适配，不声称所有节目页结构相同或已实现持续抓取。评论`createdAt`按来源创建字段保留；节目`pubDate`单独保存，昵称差异也不覆盖旧返回。原始HTML、结构化投影、编号摘录与核验保存在`data/research/podcast-listener-views/`；[研究记录](research.md#从公开播客页取得少量听众观点)说明选样与人群边界。

## 近期频率的指数权重

原日更入口采用等权频率，没有历史衰减选项。本次有限适配复用`daily-fund-prior/run.py:load`及`run_daily_price_research.training_for_day`，只把按日平均的训练标签交给pandas `Series.ewm(halflife=63, adjust=True, min_periods=252, ignore_na=False)`。每个预测日仍使用同一个252日窗口，评分和日期块比较调用原入口；独占运行及失败保留也不另写。没有新增估计器、优化器、依赖或生产候选。[结果](research.md#近期涨跌指数加权未通过继续条件)与冻结位于`data/research/decayed-daily-prior/`，独立核验用numpy显式几何权重点积，不重跑原价格模型。

## 部分情绪标注的逐特征聚合

原`AnnotationInput`要求态度与恐慌同时为数值，无法单独保存一个已明确的维度。本次复用Pydantic可空字段及模型校验，允许两者分别显式为null、至少一项已知；相关性仍必填。聚合继续使用pandas的count、dropna和mean，按列报告有效／缺失条数，整列未知输出空CSV单元格。没有新增标注框架、填补器或模型服务。账本修订、方法全文绑定、截止校验与实验训练Pipeline沿用原入口；原快照不重算，正式模型推理所需特征完整性检查仍生效。

## 最近单日状态的条件频率

现有频率入口不区分输入状态，本次用已有scikit-learn的`DecisionTreeClassifier(max_depth=1, random_state=0)`，只输入`return_1 > 0`。叶节点上涨比例由库计算，单类别概率交接复用`prior.up_probability`；[官方接口说明](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)给出树深限制及叶内类别频率定义。冻结加载、252日训练选择、评分、日期块比较和独占运行均沿用已有研究入口，没有新增估计器、优化器或依赖。输出中的叶节点数显式转为Python整数以供标准库JSON保存；独立核验才使用手工状态计数，不作为另一个训练器。该候选未改善基线，未增加生产入口，见[研究结果](research.md#按最近单日涨跌分组未改善频率基线)。

## 评价结果写入前检查

历史研究运行器会先合并评价结果再保存JSON，因而不可序列化字段可能同时破坏成功和失败输出。`research_output.json_checked_evaluator`只补合并前的标准库JSON和UTF-8检查，复用现有运行器的锁、计算时限、独占写入和失败记录；没有新增执行框架或依赖。历史运行器已被多项研究按字节冻结，因此以显式评价器适配供新脚本使用，旧源码与历史冻结不改。验证实际调用同一个运行器，并检查失败文件、防重复计算、合法部分结果与计时器清理，使用方式见[使用说明](usage.md#研究脚本的结果可保存性检查)。

## 稀疏风险信号的固定窗口比较

`risk_replay.evaluate_risk_window` 补充已审阅日信号与历史净值的交接，复用 `frequency.predict_frequency` 的252日完整共同窗口、`experiment.build_features/_metrics` 的标签和日期等权评分，以及 `probability_contrast` 的输出比较。原入口没有共同信号日期、缺失日期和恒定移位的联合报告，因此只新增这一层组合，没有另写训练器或引入依赖。

正反向修正固定为频率加减 `0.1 × risk_share`，另列不读取文本的加减0.1对照。pandas保留缺失与已知零的区别，NumPy完成概率裁剪。函数不取数、不写账本；调用者冻结原文、日期、标签和输入，再由实际运行子会话执行。见[使用说明](usage.md#比较稀疏风险信号)与[本轮结果](research.md#先筛日期后取得一条可用原文)。

## 分红生命周期的发现

旧事件页入口只按除息/折算日筛选，不足以发现查询窗口内登记或待发放的分红。新增 `lifecycle_overlap` 模式继续使用原 `nav_audit.parse_event_page`、BeautifulSoup和pandas，只补日期顺序及闭区间重叠判断。`inspect-event-lifecycles` 与旧 `audit-nav` 共用来源目录、路径边界和哈希读取，不另写下载器、表格解析器或账户模块，也不新增依赖。默认模式保持原协议；新输出与旧净值审计分开，待管理人公告核验后才可能用于账务。见[接口说明](usage.md#检查分红登记至发放区间)。

## 前向现金分红的显式接入

原 `PaperStore` 已能重建登记日份额和结算分红，但只接受创建时设定现金方式的账户，且登记事务一次只处理一个账户。新 `CashDistributionElection` 复用Pydantic保存一次性选择与生效日期，原policy保持不变；政策指纹使用标准JSON和hashlib。批量登记抽出同一内部核心，复用SQLite事务、Decimal、原历史份额和advance，覆盖全组三账户而不循环提交单账户事务。没有新账户框架、迁移库、会计引擎或依赖。

LiveSession复用既有配置、运行锁和原刷新；Typer只增加状态、选择、公告登记及两种schema交接。SQLite只读连接在构造会话前检查已有数据库和账户，避免误路径创建空库。公告核验仍由Codex完成，不把第三方事件表自动转为账户事件。52项相关合成测试与Terra独立交接验证通过，证据见[分红说明](paper-events.md#前向接入验证)。

## 逐消息的基金风险范围

`risk_replay` 只接收每天一个市场风险比例；原 `sentiment` 有态度、恐慌和相关度，但它们不是广义风险标签，不能直接复用作同一分子。`title_links` 又绑定CMIN标题文件与披露子集，不适合直接连接原生帖子。因此新增 `fund_risk` 仅补逐消息基金关系矩阵与对象范围的标签汇总，继续使用 `ReviewedCase`、`AnnotationContext`、Pydantic和pandas；哈希与CLI仍用现有标准库和Typer。没有重写采集、训练、实体识别或持仓选择框架，也没有新增依赖。

本入口显示人工声明及语义覆盖，不读取关系引用，不承担历史可用性认证。完整矩阵防止漏写关系，逐字引文检查防止串帖；一般市场关系与基金专属风险分开，未知不填零。[使用说明](usage.md#检查消息与基金的关系)列出字段及输出边界。

后续增加 `sector_scope`，仍沿用同一Pydantic关系结构和统计函数，只区分证券行业范围与披露持仓。原三批输入没有该类别，旧输出保持一致；新批次在检索前冻结该类别及使用范围，不回写旧标签。它不新增自动行业识别、组合权重或行情模型。

## 看板预测评分

原看板只展示收益和预测明细，无法直接区分同日案例数与验证日期数。`LiveSession.write_report` 直接保存现有 `Ledger.score` 的日期等权结果与方法名称，看板仅用已有Streamlit表格显示分组、日期数、待结算数和分数；不另写评分、排名或回测逻辑。报告更新时间提示使用标准库带时区时间差，不引入调度器，也不从网页刷新触发取数。见[使用说明](usage.md#在看板查看预测验证)。

## 已保存来源的分段阅读

既有 `inspect_web_response` 已能识别来源边界，但整批输出的正文可能超过显示容量，编号摘录也不适用于无行号搜索片段。新增 `web_capture.read_web_source` 复用原四字段Pydantic契约、同一来源区间和SHA256，用标准字符串切片提供有界分页、下一偏移及精确原字符；不新增网站解析器、抓取器或存储格式。CLI只读交接，人工判断和旧失败记录仍保留。141项相关离线测试及80来源、101页的缓存拼接核验通过，见[使用说明](usage.md#检查网页工具返回的来源边界)。

三批风险窗口的[累计回顾](research.md#三批风险信号的累计回顾)只需组合已有结果，因此用pandas拼接已保存行，调用原 `experiment._metrics` 和 `probability_contrast.summarize_probability_contrasts`。没有新增生产入口、评分实现、训练器或依赖。先核对逐批指标，再分别报告共同四候选与后两批六候选；旧概率、缺失和输入哈希均保留。新的逐查询采集继续复用原来源检查与摘录入口，预算由研究协议指定，没有另建检索框架。

## 频率基线的只读推理

日更研究已有252日合并频率，但运行时只有需要训练产物的`model-predict`。新增`frequency-predict`只补这一交接：净值与获取时间检查复用`ledger.validate_history`，下一条净值标签和预热复用`experiment.build_features`，按日期等权统计调用pandas的groupby/mean。共同基金窗口检查避免输入缺失悄悄改变参照；没有新增训练器、依赖或自动采用流程。旧冻结研究脚本不改写，说明见[近期上涨频率](usage.md#直接计算近期上涨频率)。

来源正文的尾部横线与工具分隔符连成更长横线时，原检查器会拒绝整批返回。修复仍复用`web_response`的标准正则、来源头校验和原串哈希，仅在没有独立边界时补唯一相连候选及显式解释；`prepare_web_capture`直接继承结果，搜索片段保留正文横线。未新增网站解析器或依赖。离线测试保留普通长横线、多候选拒绝、重复与CRLF；旧真实原串的重解析另外保存，旧账本不回写。


## 所选态度的可选离散度

原聚合只提供均值及负面比例，无法区分均值和符号比例相同、态度强度不同的分布。`SnapshotInput.feature_set="dispersion"` 只增加可选列及计算参数清单，离散度直接复用 pandas [`Series.std(ddof=0)`](https://pandas.pydata.org/docs/reference/api/pandas.Series.std.html)。已知态度少于两条时显式留空；保留重复、时间检查、标注修订、方法源码绑定和原训练加载器。默认 basic 仍是原四列，旧清单使用输入模型默认值读取，不改写历史。没有新增统计框架、依赖、填补器或自动采用流程；CLI 拒绝混合不同特征集，避免 concat 静默补列。


网页工具把正文文档编号包装成行内引用时，原检查器只支持正文数字引用，会拒绝整串。此次继续复用`web_response`的标准正则、来源边界、URL校验及原串哈希，只补字母数字短横线编号的完整格式和位置诊断；`prepare_web_capture`与`extract_web_excerpt`直接继承结果，不新增拆分器或依赖。未知标记继续拒绝，旧失败原串的重解析另存，不回写原检索记录。

## 根据已结束预测修正概率

已有价格训练入口使用行情特征，缺少对已保存概率及随后结果的滚动后处理。新增[研究适配器](../autoresearch/classic-261028-2237/run_rolling_probability_research.py)只补训练窗口和结果交接：`scipy.special.logit`变换概率，`sklearn.linear_model.LogisticRegression`拟合固定正则的映射，`DummyClassifier`给出同窗口频率和单类别回退。评分、日期块比较、独占运行及JSON检查均复用项目入口，没有新估计器、优化器或依赖。

这不是对冻结价格模型调用`CalibratedClassifierCV`：输入是逐日重新训练的模型留下的概率，当前实验只学习其共同映射。[sklearn官方说明](https://scikit-learn.org/stable/modules/calibration.html)要求注意校准数据与基础训练数据的关系，并指出Brier同时反映校准与区分能力。本实验严格使用较早结束的标签，但全部案例已被开发使用，结果不能声称独立校准有效；见[实验结果](research.md#根据已结束预测滚动修正概率)。

## 逐段语境的可选保存

已有 `AnnotationInput.rationale` 保存整体理由，但没有逐段原句及其对象、期限和条件的结构字段。本次直接复用Pydantic嵌套模型及[默认字段机制](https://docs.pydantic.dev/latest/concepts/fields/)，在同一标注中增加可选 `contexts`，沿用原账本追加、修订、CLI Schema和只读报告。只补原句与证据的逐字包含检查；不增加解析器、分类器、依赖或LLM调用。原数值聚合仍明确选取三个分数字段，语境不作为额外样本或隐式特征。

## 动作研究的共享预检与直接运行

原动作加载器在解析净值后校验证据，每次执行还需单独编写运行脚本。现在将原校验提取为 `validate_case_evidence` 和 `load_inputs`，供 `preflight` 与 `load_samples` 共用；Pydantic、原文件哈希读取器及日期规则继续负责输入检查。标准库 argparse 提供直接命令，`run` 向已有 `run_attitude_research.main` 交接原加载器和评价器，复用独占记录、计算预算与失败保存。预检报告列明元数据检查结果和后续净值检查项，详见[动作案例入口](usage.md#研究单条买卖动作)。

B站观点案例原先通过临时脚本接入较早的短窗口加载器。现在 `OutlookCase` 直接复用 `AnnotationInput` 及其原句检查，继承共同证据和日期字段，共用动作入口的冻结读取、时间核验、价格模型与运行器。协议的 `signal_kind` 选择语义结构，结果保存完整观点语境及实际使用的 `polarity`。完整中文日期通过标准库 `datetime.strptime` 解析，原文保持原样。用法见[观点方向入口](usage.md#研究单条观点方向)。

## 已登记实验的只读索引

原`records experiments`展开完整逐例数据，`case-report`只处理单次结果，缺少跨实验恢复入口。`experiment-report`在原Ledger锁内读取实验和方法，复用Pydantic校验及标准JSON指纹，只提取已有字段并列出未展开字段。没有引入实验平台、数据库、训练器或采用策略；原实验和外部决定文件不改写，也不把不同任务的分数拼成排名。

## 基准日星期的价格对照

原价格入口只接收四个数值特征，缺少类别日期特征的组合。[研究适配器](../autoresearch/classic-261028-2237/run_weekday_price_research.py)用已有 sklearn [ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html) 组合原数值预处理与 [OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)，分类器仍取自原 `_pipeline`，不新增依赖或估计器。训练窗口、评分、日期块比较和独占运行也复用已有入口。

只新增旧案例与当前特征的对齐检查，以及每日价格/频率参照的重算核验；不执行绑定旧源码的历史加载器。星期来自已知基准日，不根据未来目标日期生成；新代码与来源另行冻结。该候选未优于频率基线，未加入正式推理入口，见[结果](research.md#加入基准日星期未改善概率评分)。


## 多会话搜索工具的同一交接入口

当前人工智能主题子会话的工具使用 `system2_search_query` 参数，并返回 `【turn数字search数字】`、`【turn数字news数字】` 来源头。原入口支持另一种搜索参数和 `view` 来源头。本次扩展既有 `web_capture` 参数分派和 `web_response` 正则，继续共用标题、URL、来源区间及哈希检查。`prepare-web-capture --provider` 保存调用者填写的实际工具身份；四字段捕获格式和原参数保留。此次修改沿用现有解析器、Pydantic 和 Typer，新增依赖数为0。

搜索、分页、摘录和CLI的230项离线测试通过，覆盖两种参数、三种来源头、重复内容、CRLF、错误格式及提供方校验。真实旧失败返回另存重解析与提供方修订记录。补充HTTP读取直接复用 requests 和 `extract_html_evidence`，各次调用单独保存响应状态与原字节，页面语义继续由采集子会话审阅。


## 前向周期冻结与状态投影

原周期交接在频率预测和订单之后保存，同日重跑可能重新取数并替换交接快照；舆情应用另有持久化记录，交接中的创建时状态持续保留。此次沿用 FileLock、`atomic_json`、既有Ledger预测身份及PaperStore订单幂等键，在首轮检查后冻结周期，再按明确阶段恢复。报告直接从对应应用记录及绑定预测派生当前状态，基准日、目标日、截止与快照哈希共同校验。

过期的准备中周期采用标准库独占文件写入保存原字节；后续周期记录归档引用。预测登记的可选截止拒绝复用Ledger持锁追加入口，逐笔订单沿用现有提交入口。新增代码负责这些基金周期契约，调度、数据库事务、净值解析与数值计算继续使用原模块，新增依赖数为0。


## 同一提交截止的前向比较

已有 `compare-forecasts` 要求相同信息截止，当前基线与舆情的实际登记流程会产生不同的信息时点。新增显式 `same_deadline` 对齐模式，沿用原Forecast／Outcome校验、共同案例关联、排除原因及日期等权评分，只增加共同声明行情快照约束和双方时点字段。默认strict保留原配对条件；CLI沿用原输入哈希与只读输出。此次复用原数值函数和Typer，新增依赖数为0。

## 来源引用行摘要中的数字标记

当前黄金搜索返回把法规文号年份2002包装成数字引用，并放在来源引用同一行的摘要中。已有 `web_response` 只在后续正文接受数字引用，导致整个已保存返回解析失败。此次复用同一正则、来源边界、字符区间及哈希检查，扩展数字标记位置并为同一行增加 `placement`。原正文输出字段保持兼容，`prepare_web_capture` 直接继承结果。新增依赖数为0，原返回与失败记录保留，复解析结果另存。

## 工具重写摘要的来源身份

跟进原列表链接时，网页工具将重写说明放在来源头URL括号内。原 `HttpUrl` 校验会将空格编码后接受整个字符串，导致清单URL包含说明文字。此次在既有 `web_response` 增加明确格式拆分，继续由Pydantic验证两个URL，原始头部区间及哈希保持完整。分页和摘录沿用 `web_capture`，增加表示类型的传递。工具链接跟进直接使用已有 `click`，原站补读复用requests与HTML提取入口，新增依赖数为0。

## 按声明面板检查方法比较的覆盖

原 `compare_forecast_cases` 遍历两方法已出现基金日期的并集，双方都缺失的位置缺少入口表达。新增可选 `expected_panel`，使用原Record／Pydantic约束基金日期与共同截止，既有逐例比较继续处理结算和对齐。全部配对与完整日期子集共用原sklearn日期等权评分；CLI沿用Typer和SHA256保存两个输入的字节指纹。新增逻辑承担明确面板的覆盖分母与范围记录，新增依赖数为0。

## 事前计划登记与规则评审

声明面板只给出比较范围，原入口缺少计划登记时刻和本地依赖一致性检查。新增 `evaluation_plan`复用Pydantic Record、已有面板契约、Ledger的FileLock与jsonlines追加、方法内容身份、净值与舆情快照校验，以及 `forecast_report`／`compare_forecast_cases`。新增逻辑固定未来范围、依赖版本和数值规则，并检查实际记录的时序与修订链。登记和评审使用同一账本锁，CLI沿用Typer，日期等权评分继续使用原sklearn入口，新增依赖数为0。

## 频率预测的来源绑定与部分恢复

原频率入口保存四份源码和协议，追加预测时仅核对协议。开发修改后，直接调用或部分批次恢复可能继续使用旧方法身份。登记与追加现共用 `_method_definition`；方法内容哈希集中到 `models.method_content_id`，供 Ledger、事前计划和频率入口复用，保持原 JSON 编码。恢复批次通过原 Forecast 字段核对行情哈希、信息截止和提交截止，使用既有 FileLock 串行化批次。完整批次沿用原预测。实现使用现有模型、锁和 hashlib，校验范围为登记文本与当前磁盘文件。

## V2EX回复头部布局兼容

已保存真实HTML显示，新回复头部将作者和时间移入双层 `flex-one-row`。原适配器只读取正文同级字段，导致19条回复留下结构错误。`discussion_html` 继续复用 BeautifulSoup CSS选择器，补充这一已核验位置，并要求同一回复内唯一元数据容器。旧布局、引用隔离、歧义诊断、原片段与重复保留方式继续支持；已有页面可以直接重新解析。

## 当前开发期的黄金动作案例

原单例动作入口只接受2026年前日期，范围字段覆盖基金、行业股票和共同指数。新增黄金ETF自述只有资产类别关联，且发表于2026年7月。`ArchiveCaseWindow` 复用Pydantic固定案例日期与排他上限，运行和累计回顾共用同一模型；缺省沿用2026年前，显式上限最多2026-10-01。`gold_asset_proxy` 保留原对象及关联依据。净值先按字符串读取并裁至目标，再复用原特征、LogisticRegression、固定±0.1对照、日期等权评分和120秒独占运行器。采用新协议及本地方法冻结，已有案例原样保留。

前向采集覆盖记录复用评价计划、方法、检索、证据与标注账本：新增薄层 `collection_review` 固定查询槽位并核对人工审阅位置、时间和观点关系。它分别记录观点存在与范围完整，保留重复结果；预测比较只核对记录字段与证据身份，不调用模型或取数。[输入与边界](usage.md#记录前向采集覆盖)

真实采集交接中，覆盖审阅沿用 `prepare_web_capture` 的单查询参数和原串清单检查；独立页面摘录复用 `prepare_web_evidence_draft` 的调用、来源映射和编号摘录核验。搜索与页面各保留真实调用身份；相同 URL 的不同结果位置继续分开。评价开始时间及采集方法在登记审阅时核对。[操作范围](usage.md#记录前向采集覆盖)

逐建议处理复用 PaperStore 的账户 SQLite 事务、订单请求键和已有前向阈值；新增意图与处理结果保存在对应账户状态中，本地恢复只核对既有订单或标记过期。成交、份额、净值和费用继续由原模拟器推进。[进度与边界](advice-feedback.md)

## 较大任务实例：Harness 只读基金查询

2026-11-27 在确定 #12 方案前检索 DeepSeek Harness、MCP 官方 SDK 及相关论文，并取得固定提交的配置、stdio 传输和工具注册实现。[完整来源、许可、源码 SHA256 与需求对应关系](issue-10-reuse.md)保存本次核验。

Harness 固定为 [`4b399c39a6d1479cd84ca591b4d7c88e24d38a96`](https://github.com/deepseek-ai/deepseek-harness/tree/4b399c39a6d1479cd84ca591b4d7c88e24d38a96)，其 MCP 客户端包版本为 `0.2.3-alpha.2`，许可为 MIT；直接复用该包的 `cwd/command/args/env` stdio 配置。Python SDK 调研读取 MIT 许可的 `v2.3.0` 固定源码，本轮运行依赖固定为实际安装验证的 `mcp==2.2.0`，由 `uv.lock` 保留发行包身份。

项目已有保存报告、预测案例和模拟账本审计；缺少按基金查询的 MCP 接线、分页及时间交接。因此 `readonly_mcp.py` 通过官方 `MCPServer` 注册只读工具，复用既有审计计算，补充固定路径读取、有界结果和错误状态。官方 SDK 提供协议与传输，Harness 提供宿主桥接。验证使用真实 stdio 协议客户端和离线账本；Harness 宿主查询按实际环境另留证据。[实现及运行配置](issue-12-harness.md)

历史走势复用 `nav_snapshot_csv` 的规范解析、SHA256 和版本信息；逐日检视复用 `Ledger.forecast_report`、`advice_daily_view` 和既有模拟批次审计。新增三个 dashboard 投影模块负责基金日期筛选、缺失日展开、身份关联及页面渲染。生产报告对舆情账户使用 `audit_proven_workflow` 核验真实周期及申请原件，频率账户沿用原批次审计并保留关联待核验状态。[数据契约及验证](issue-7-8-dashboard.md)

反馈闭环组合 Ledger 的历史反馈、方法内容身份和 `evaluation_plan`／`forecast_comparison`；暂定交易与到账影子研究继续原入口。新增薄层固定已阅读反馈哈希、改动依据、父方法、声明预算与研究产物指纹，双侧指标按共同目标日期等权，未来决定沿用原事前 Brier 规则。[具体复用版本、预算及运行交接](issue-9-feedback.md)

## Dot 部署后的只读源码核验（#14）

签发端沿用 Git 2.48.1 的 `git archive`（GPL-2.0），它将提交号写入 tar 的全局 PAX 头。[固定版本实现](https://github.com/git/git/blob/v2.48.1/archive-tar.c) · [许可](https://github.com/git/git/blob/v2.48.1/COPYING)

归档认证、路径许可及逐文件读取沿用本私库 `2770df2` 的更新器，在原脚本内增加 `verify`。归档提供目标字节和受管路径，原有 `check` 在部署前遇到首处基线差异时停止。跨启动调查需要在同一次只读检查中记录所有差异，包括旧版应移除的文件。新入口将每个路径的读取状态和 SHA256 写至标准输出。离线用两份固定归档检验安装、回滚、缺失、内容不同和读取错误。云端用不同启动的原路径、项目外标记与原账本完成验收。[原更新器](https://github.com/AndrewLuan/fund-sentiment-agent/blob/2770df227260950863dbccd5b69db2655fbb0d34/tools/dot_source_update.py) · [云端命令](issue-14-dot-source-update.md#在原云端启动中只读复核)
