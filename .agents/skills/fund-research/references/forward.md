# 实际前向运行与模拟账户

以下操作由实际运行子会话执行，使用 Codex 原生 `gpt-6.1-terra`、推理强度 `medium`。开发主对话只派发有明确范围的任务并审查返回结果，不直接执行下述真实取数、预测和模拟交易命令。运行后返回实际时间、使用的提交、记录路径、状态变化和异常；已有预测及订单身份须保留。

用户已选择 FD003096、FD022653、FD023520；六位代码及产品身份见 `config/forward.json`。当前方案为三个独立模拟账户各 100,000 元，北京时间开放日 20:30 开始预测、20:45 截止；08:30 和 22:30 更新净值及结算。原生自动化状态以 Codex 应用中的实际任务为准，配置字段不启动任务。当前会话负责判断，不调用其他 LLM 或嵌套 Agent CLI。

所有当前资料、预测、模拟订单写入 `data/forward`。原 `data/research` 历史研究不变，更不能将本次取得的 2026 年净值回填到旧研究。

## 日常进度与中断恢复

进度库保存阶段声明和原始引用。每次运行使用稳定的 `slot`，例如 `2026-11-19-2030` 或 `2026-11-19-2230`；重复调用使用同一 `slot`。预测运行先完成下方第 3 步，从 `cycle-latest.json` 的 `registry.cycle_id` 取得已登记周期 ID，再调用 `forward-workflow-start forecast SLOT --cycle-id CYCLE_ID --live-config config/forward.json`。刷新运行在取数前调用 `forward-workflow-start refresh SLOT --live-config config/forward.json`。保存返回的 `run_id`。周期初始化中断时先核查周期清单、账本和账户中的已有记录，依据实际状态处理。

阶段开始前调用 `forward-workflow-stage-start RUN_ID STAGE ATTEMPT_KEY --live-config config/forward.json`，并保存 `ATTEMPT_KEY`。预测运行使用全局 `collection`、逐基金 `prediction` 和 `application`；后两者加 `--fund-code 六位基金代码`。刷新运行使用 `refresh`、`shadow`、`research` 和 `alert`；需要分开记录影子或研究项目时可加 `--fund-code` 和 `--subject`。按下方具体步骤执行现有业务入口，逐项读取输出与相关账本、订单或报告。完成后调用 `forward-workflow-stage-finish RUN_ID STAGE ATTEMPT_KEY OUTCOME --live-config config/forward.json`，基金及 subject 参数与开始时一致。`OUTCOME` 使用 `success`、`missing`、`failed` 或 `unknown`；可用 `--refs-file 文件` 交接 JSON 对象，记录实际取得的 dispatch、预测、订单、批次、研究运行或提醒事件 ID，`--detail` 记录简短原因。进度记录采用本地实际时间，逾期结果保留实际状态。

调用 `forward-workflow-status RUN_ID --live-config config/forward.json` 检查阶段、`next_steps` 和 `unfinished`。`caller_declared` 表示运行子会话登记的声明；周期、采集、预测、订单、影子和提醒的具体状态仍以对应业务入口及证据为准。采集摘要的周期绑定保持 `unknown` 时，单独核对交接计划及周期身份。本地时钟和最后提交的独立时间认证保持未知。

## 采集缺证回退

在预测窗口开始前执行 `forward-missing-prepare --live-config config/forward.json`。默认参数来自 `config/sentiment-missing-defaults.json`：使用 `baseline`，窗口为 30 个自然日，至少提前 10 分钟准备；`hold` 固定持有。入口按配置的基金开放日和真实时钟准备未来窗口，已有政策按原身份复用；配置变化对未来新政策生效。窗口末尾可预先准备后继政策，`active_policy_id` 标识当前仍有效的原政策，`policy_id` 标识后继政策；按当日实际生效范围选择并执行 `forward-missing-policy-read 政策ID`。保存政策 ID 和最终观察，实际最终观察须早于当日配置的预测开始时间。首次准备较晚时，入口按未来开放日登记并保留当日缺失状态。`waiting` 和证明失效保留原因。政策准备由实际运行子会话显式调用，任务启停以 Codex 应用状态为准。

需要明确指定窗口时，也可准备 JSON 政策，例如 `{"start_at":"2026-11-23T20:00:00+08:00","end_at":"2026-12-01T00:00:00+08:00","action":"baseline"}`，用 `forward-missing-policy-register 政策.json --live-config config/forward.json` 登记并保存 `event.record_id`。日期按实际未来窗口设置；基线使用同周期上涨频率及冻结阈值。政策及账户依赖变化后按当前业务结果处理。

本轮采集汇合后，逐基金检查已记录的派发结果和直接材料。对于截止前未取得可用材料的基金，准备请求 JSON，填写 `policy_id`、`cycle_id`、`fund_code`、`dispatch_id`；有直接材料时在 `direct_evidence_ids` 中列出 ID，并在 `rejected_evidence` 中逐 ID 填写 `{"reason":"outside_horizon","detail":"实际审阅理由"}` 等真实审阅结果。对于已核查的原始 capture，在 `capture_reviews` 中按实际 `search_run_id` 填写 `{"status":"reviewed","detail":"实际审阅说明"}`；无法解析的原件使用 `status="unreadable"` 并说明原因。声明绑定保存的原件哈希，未声明的原件保持 `unknown`；审阅状态为 `caller_declared`。`material_review.capture_review` 保留原件阶段状态，最终声明见 `capture_declarations`。调用 `forward-missing-decision 请求.json`，随后使用返回的 `event.record_id` 调用 `forward-missing-decision-read` 和 `forward-missing-apply`。申请以实际截止时间和共享账户状态为准；逾期保留原状态。正常舆情决策与缺证决策共用同基金、目标日互斥身份。`evidence_status=missing_for_current_round` 的范围是本轮已记录派发和声明的直接材料；语义审阅为 `caller_declared`。缺证结果保留基线回退身份，账户已到账净收益可进入模拟胜率，缺证案例不作为舆情训练成功样本。

中断后先执行 `forward-missing-list` 查找已登记政策及决策，再用各自的 `read` 命令复验证明和模拟订单。发现记录仅提供当前状态及原身份，实际订单状态以业务入口为准；未知、缺失或逾期状态保留原因及真实时间。

中断后先用状态入口定位原 `ATTEMPT_KEY`，通过对应业务入口核查已有预测、申请、订单、采集、研究归档或提醒事件。原尝试仍未结束时，用同一 key 登记核查后的实际结果；副作用无法判定时记录 `unknown` 并保留原因。需要新尝试时，先保存恢复依据 JSON，例如 `{"assessment":"same_idempotent_request","reference":"已核查的原请求或事件身份"}`，然后对新 key 的 stage-start 传入 `--recovery-file 文件`；确认副作用未发生时可使用 `side_effect_absent`。恢复依据由调用方声明，须结合对应业务入口核验。截止后保留未完成及迟到记录，订单按已有申请和账本状态处理。

## 20:30 预测

每日 08:30 刷新后、预测窗口开始前执行 `forward-shadow-horizon-prepare --live-config config/forward.json`，为已配置基金固定逐建议影子监督协议，并记录 `effective_start_at` 与 `next_forecast_at`。默认持有 10 个基金开放日，退出申请截止北京时间 23:30；窗口、持有期限及截止可在命令参数中调整。首次在 20:30 执行准备时，按返回的未来预测日生效；已登记窗口沿用原规则，配置或证明不完整时保留返回原因。

1. 读取 `config/forward.json`、本文件和 `config/forward-sentiment-method.md`。检查基金管理人公告中的暂停申赎、费用变更、分红或拆分。无法确认的规则继续标为模拟假设；发现与已冻结规则实质冲突时暂停新指令并报告，不静默重置账户。现金分红须先有显式方式选择及已核验事件登记，见下节；再投资和拆分仍未支持，不能宣称已处理未知事件后的总回报。
2. 用配置中的 `exchange_calendars` 日历检查今天是否为所有基金开放日。非开放日执行 `forward-refresh`，并按下方“净值更新与复盘”推进已有账户和场景；本轮只获取一次净值批次。日历超出范围或各基金日历不一致时报告错误，不猜测工作日。
3. 在项目目录执行 `.venv/bin/fund-research forward-cycle`。它实际取得净值、保存快照、确认旧订单、结算旧预测、登记上涨频率基线，并按固定规则产生基线及买入持有模拟申请。缺失当天净值或超过截止时停止新预测；不回填、伪造观察时间或循环重试。`--bootstrap` 只用于已经完成的首次启动，以后不使用。
   周期生成后在实际截止前执行 `forward-shadow-horizon-step --live-config config/forward.json`，发现已登记的基线买卖建议并固定其期限绑定；卖出建议同时准备假设持有对照。读取每项返回的状态，保留未提交、缺配置和未知原因。
4. 读取 `data/forward/cycle-latest.json`，固定其中的 base/target/deadline/snapshot。按[广域采集派发与汇合](../../../../docs/usage.md#广域采集派发与汇合)冻结 handoff 与多个开放范围的采集任务，留出逐基金冻结预测和模拟申请的时间。使用 Codex 原生 `gpt-6.1-terra`、`medium` 子会话并行收集；每个子会话在独立目录保存原件、调用参数及实际起止时间，协调子会话收到结果后立即串行登记 SearchRun、原件和任务结果。汇合时结合 `prediction_input_status`、汇合完成时间和逐条截止状态判断材料，保留失败、失联和迟到状态。新浪财经、知乎、bilibili 是起点，子会话依据发现扩展其他可读入口。保留重复、反对意见和旧日期；搜索摘要与可读正文分开，不将少数文章当作人群比例。
5. 把实际工具返回及时存入 `data/forward/research/日期/`。每次调用保存 `started_at`、`completed_at`、`parameters` 和 `result`，协调者用 `prepare-web-capture --request-only` 生成 SearchRun 请求，通过 `--data-dir data/forward/ledger search-run` 登记，再用 `forward-handoff-capture` 关联与 `raw_response` 完全一致的 UTF-8 原文；任务结果的 `capture_ids` 引用这些 SearchRun ID。正文用 `--data-dir data/forward/ledger prepare-web-evidence` 生成草稿，再用 `evidence` 登记实际证据并取得逐基金引用的 evidence ID。所有通用账本命令显式加 `--data-dir data/forward/ledger`。SearchRun 写入后若返回丢失，按原始时间、参数和原文查询已有记录，歧义时报告；每次 SearchRun 生成新 ID。先用 `--help` 核对具体参数；未知发布时间留空。
6. 依据已冻结的舆情方法逐基金判断。当前 `codex_context_bounded_adjustment` 方法同时登记 `config/forward-sentiment-method.md`、`config/context-adjustment-policy.json` 和 `src/fund_research/context_adjustment.py` 全文；旧方法记录继续留存，新预测引用这次完整登记的身份。每条填写 `context_adjustment.baseline_prediction_id/delta/support`，基线 ID 取第 4 步周期的同基金频率预测。方向支持不足时填 `support="insufficient"`、`delta=0`；最终概率复用 `adjusted_probability` 的策略截断，理由说明原文与调整依据。登记方法及证据后，准备输入请求，先执行 `.venv/bin/fund-research forward-collection-preflight DISPATCH_ID input.json --live-config config/forward.json`，检查逐条来源与截止；直接资料显式声明。再按[逐基金登记说明](../../../../docs/usage.md#逐基金登记舆情预测)依次执行 `forward-sentiment-input`、`forward-sentiment-intent` 和 `forward-sentiment-predict`。先选定带时区的信息截止时间，留足完成输入与意图冻结的时间；实际时钟到达该时间后登记预测，并留足申请时间。请求引用本轮周期 ID、行情快照 SHA256、目标及基础日期、deadline 和实际证据，mode=forward。材料或时间不足时记录缺失；已登记预测及同轮成功部分保留。
   对已完成的输入包执行 `.venv/bin/fund-research forward-collection-input-audit DISPATCH_ID BUNDLE_ID --live-config config/forward.json`，记录逐条证据与采集的关联；直接资料使用显式 `--direct-evidence`。如果已有暂定模型，运行 `.venv/bin/fund-research forward-provisional-models --live-config config/forward.json`，选取在本轮信息截止前已登记且状态为 `available` 的最新模型；用本基金的模型 ID、意图 ID 和预测 ID 调用 `.venv/bin/fund-research forward-provisional-profit-signal` 保存独立收益信号。信号不改变当轮净值涨跌预测；模型缺失、时序不符或时间不足时记录状态并继续处理已完成的其他基金。
   使用 `forward-counterfactual-list` 发现处于窗口内且该基金允许创建的共同影子计划；对符合其冻结 NAV 买入阈值的准时预测，截止前执行 `forward-counterfactual-create PLAN_ID --intent-id INTENT_ID --prediction-id PREDICTION_ID`。无模型计划保持无信号身份；绑定模型的计划仅在对应信号可用时传入 `--signal-id`。保留创建失败、缺证据或迟到原因，不补造场景。
   使用 `forward-counterfactual-evaluation-list` 查找已登记、活动且对应该影子计划和目标日的未来评价；截止前对符合其入选条件的预测执行 `forward-counterfactual-evaluation-signal EVALUATION_PLAN_ID --intent-id INTENT_ID --prediction-id PREDICTION_ID`。模型由事前评价协议固定，缺模型、逾期和失败状态按实际返回保留；不要对同一预测另造旧版信号。
7. 每只基金的舆情预测登记完成后，在截止前执行 `.venv/bin/fund-research forward-apply METHOD_ID --fund-code 003096`，基金代码按实际预测替换。单基金申请固定预测、概率、动作及账户门限；其他基金可在同一方法下分别申请。也可在三只预测齐备后沿用不带 `--fund-code` 的全量入口；同一目标日采用一种申请方式和一个方法。重复执行复用已核验的建议与订单；截止后只恢复既有申请的结果。账户在无交易信号时持有现金或原持仓，这是正常决策。核对 `applications/目标日.json`、`report.json` 和订单状态后才报告成功。
   `forward-apply` 逐基金报告 `routing` 与选择原因；当前 V3 互斥条件尚未就绪时沿用舆情分支。启用 V3 后只选择事前登记、处于活动窗口且预测方法契约一致的已资格策略，资格不可用时继续舆情分支。已冻结的新策略动作若尚未完成，保存状态并按原身份恢复。
   V3 账户已有买卖回执时，申请入口同时尝试建立逐建议影子场景，`shadow_supervision` 返回提交、等待、过期或未知状态；独立 V3 apply 入口采用同一处理。中断恢复时执行 `forward-shadow-v3-recover --live-config config/forward.json`，逐项核对已有建议和回执。实际截止前可恢复场景申请；截止后保留已有场景或记录实际过期观察。每次申请后在实际截止前执行 `forward-shadow-horizon-step`，为新登记的舆情、V3 或缺证回退买卖建议建立对应绑定及所需持有对照。
8. 用 `forward-paired-list` 查找账户绑定有效且窗口为 `active` 的协议，确认当轮目标净值日不晚于协议 `end_date`，并核对协议绑定的 NAV 方法和模型；当模型可用且有时间时，为该模型生成对应收益信号。按协议冻结的基金代码顺序执行 `forward-paired-action PROTOCOL_ID --intent-id INTENT_ID --prediction-id PREDICTION_ID`，取得决策 ID 后执行 `forward-paired-apply PROTOCOL_ID DECISION_ID`。有该协议绑定模型的可用收益信号时传入 `--signal-id`；缺失信号时比较臂沿用净值预测动作。采集汇合后资料缺失的基金按顺序使用 `forward-paired-skip PROTOCOL_ID FUND_CODE TARGET_DATE REASON` 固定原因，再执行其决策；截止后保留已有结果和缺失记录。比较账户的交易与主账户分别保存。
   已冻结动作因依赖失效或过期而无法申请时，执行 `forward-paired-abandon PROTOCOL_ID DECISION_ID` 固定终态，再处理顺序中的下一只基金。已执行动作继续按原结果恢复，错误和未完成状态均保留。

## 固定期限配对运行接口

固定期限配对执行器目前保持关闭；以下步骤供完成代码审查、联合验证和启用后的运行子会话使用。启用前，`forward-fixed-paired-prepare` 返回 `waiting` 及实际原因，记录该状态。模型来自已事前登记的固定期限未来评价；新通用载体独立保存两臂模拟账户及逐批清算条款，基金、预算、NAV 方法和窗口沿用冻结配置。已有计划按原身份恢复。

1. 在窗口开始前执行 `forward-fixed-paired-prepare --live-config config/forward.json`。保存 `plan_id`、`protocol_id`、`policy_id`、清算条款及实际返回状态。状态为 `waiting` 时记录原因，在以后的实际运行中按原计划恢复。
   准备未来晋升研究时，在窗口开始前执行 `forward-fixed-promotion-v2-prepare PROTOCOL_ID POLICY_ID`，从 `config/fixed-horizon-promotion-defaults.json` 冻结覆盖、单笔风险和最小提前量，并沿用载体的收益和回撤门槛。保存返回的计划、政策及评价器绑定 ID，记录实际状态。已有计划按原阈值和评价器身份恢复；配置变化作用于未来新计划。评价器尚未就绪、临近截止或证明缺失时保留等待或未知状态。需要自定义政策时，使用[固定期限双臂研究接口](../../../../docs/usage.md#固定期限双臂研究接口)中的显式登记命令。
2. 每轮预测完成后执行 `forward-fixed-paired-list --live-config config/forward.json`。逐项核对 `registry_status`、`forward_enabled`、`state`、`window_status`、`binding_status`、`executor_identity_status`、基金和冻结 NAV 方法。选择 `state=active`、`window_status=active`、绑定与执行器身份均有效且目标净值日在策略窗口内的账户。未知、损坏或逾期状态记录原因并停止该账户的新申请。
3. 按账户冻结的 `funds` 顺序处理每只基金。已有当轮准时预测时，使用步骤 6 中该基金的 `INTENT_ID` 和 `PREDICTION_ID` 执行 `forward-fixed-paired-action PROTOCOL_ID POLICY_ID --intent-id INTENT_ID --prediction-id PREDICTION_ID`；将返回事件的 `record_id` 作为 `ACTION_ID`，再执行 `forward-fixed-paired-apply PROTOCOL_ID POLICY_ID ACTION_ID`。缺少预测时执行 `forward-fixed-paired-skip PROTOCOL_ID POLICY_ID FUND_CODE TARGET_DATE REASON`，记录返回的 skip 观察及实际原因，再继续下一只基金。已冻结的回退规则决定缺信号时的动作。
4. 每次刷新后重新调用 `forward-fixed-paired-list`，检查 `settlement_status`、各臂订单及 `activity`。对已有账户执行 `forward-paired-refresh PROTOCOL_ID`，使用同一轮已保存净值批次推进订单；再执行 `forward-paired-cases PROTOCOL_ID`。到期账户按实际赎回公告制作状态文件，执行 `forward-paired-lot-terms PROTOCOL_ID` 核验条款，再以 `forward-paired-liquidate-lots PROTOCOL_ID --redemption-status-file 状态文件` 推进逐批清算；后续刷新继续确认和到账。使用 `forward-paired-terminal PROTOCOL_ID` 查看两臂本金、费用、到账净收益和差额。保留 unknown、pending 及各项认证状态。
5. 中断后先从 `activity.actions`、`activity.skips` 和两臂订单查找原身份。对 `pending` 动作以相同 `ACTION_ID` 重试 apply；执行结果为 `unknown` 时保留已记录订单及原因，核查原始证明后再决定恢复方式。截止后保留未完成及迟到状态。
6. 完整窗口结束且绑定与到账证明可用时，执行 `forward-fixed-promotion-v2-evaluate PROTOCOL_ID PROMOTION_ID BINDING_ID`。检查每个基金和目标日的机会、共同净值覆盖、完成批次、费用、风险门槛及两臂净收益。等待、阈值不满足和未知状态各按返回原因保留；研究结果与主账户胜率、策略切换分别记录。

## 净值更新与复盘

08:30 / 22:30 执行 `.venv/bin/fund-research forward-refresh`。它只取得真实数据并推进已存在的订单、结算和报告，不产生新订单。逐基金核对本轮采集状态、净值日期、版本交接和错误：成功基金可继续结算，失败基金保持未知，受影响持仓不计算总权益，本批暂停权益曲线。全部取数失败时，已有成交的确认、到账及已登记分红仍按模拟规则推进，命令保留错误。原完整行情快照继续留存；已保存批次及其观察时间可供审阅，账户推进中断后的新一轮刷新重新采集。刷新不代表所有订单已成交。

每次刷新后执行 `forward-shadow-horizon-step --live-config config/forward.json`。该步骤复用报告中的同一净值批次，读取逐建议日度观察，在冻结开放日与实际截止内为已登记买入场景或卖出持有对照提交模拟退出；后续刷新按实际净值、确认和到账规则推进。当天官方净值缺失时记录原因并等待；错过原窗口后按实际下一个可交易日期申请，保存延迟与本次观察原因。两臂到账后分别归档扣费净利和卖出相对持有对照差额。影子案例与主账户胜率分开；外部来源、独立时钟、公司行为覆盖和跨进程最终持久认证按返回状态披露。

每次刷新后立即用 `forward-paired-list` 查找已建立的协议，对活动窗口及仍有待处理订单、持仓或分红的到期协议执行 `forward-paired-refresh PROTOCOL_ID`，复用本轮 `report.json` 保存的相同净值批次，再运行 `forward-paired-evaluation PROTOCOL_ID` 和 `forward-paired-cases PROTOCOL_ID` 并保存输出。逐基金净值未发布时对应观察保持待定；协议到期后的已有订单继续结算，评价窗口按冻结协议固定。配置停用时仍可推进已有配对订单。配对比较收益与主账户胜率分别统计。

对到期且仍有持仓的协议，分别用 `forward-paired-liquidation-terms PROTOCOL_ID` 和 `forward-paired-lot-terms PROTOCOL_ID` 核对已冻结条款，并依据实际取得的基金公告逐基金准备赎回状态 JSON：可核验开放记为 `open`，暂停记为 `closed`，尚无法核验记为 `unknown`。全仓条款为 `ready` 时执行 `forward-paired-liquidate PROTOCOL_ID --redemption-status-file 状态文件`；逐批条款为 `ready` 时执行 `forward-paired-liquidate-lots PROTOCOL_ID --redemption-status-file 状态文件`。保留实际调用时刻、公告来源和输出。成交、确认及到账由后续净值刷新推进；逐批清算按各批实际成交日分别计算净值和费用。基金状态未知、可用份额不足或精度不支持时保持待处理；历史 `legacy` 协议保留原有持仓及订单记录。

对到期协议执行 `forward-paired-terminal PROTOCOL_ID` 并保存结果；只有两臂持仓清零、订单和已登记分红到账且资金与费用核对通过时，结果才提供清算净收益和差额。待处理与未知状态继续按原原因跟进。

净值刷新后立即用 `forward-counterfactual-list` 查找需要推进的共同影子场景。入场未完成且 `recovery_status=eligible_for_retry` 时，使用发现结果的原计划、意图、预测和可选信号身份重试 `forward-counterfactual-create`；逾期、停用或证据未知时保留原因。核验各基金赎回公告后，对已有买单的场景执行 `forward-counterfactual-refresh SCENARIO_KEY --redemption-status 状态`，以 `open`、`closed` 或 `unknown` 明确本基金状态，并使用本轮已保存批次推进买入及冻结期限退出；再执行 `forward-counterfactual-audit SCENARIO_KEY` 和 `forward-counterfactual-archive SCENARIO_KEY`。将结果、公告来源及实际时间保存；账户、公告或来源未知时保留原因。审计事件和回执已写但确认中断时，重新审计并以 `--fresh-review` 保存实际新确认时间。归档正负案例与主账户胜率分别统计。

刷新后由一个运行子会话执行 `.venv/bin/fund-research forward-provisional-alert-refresh --live-config config/forward.json` 并读取 `pending_events`。该入口同时发现已保存的基金公司公告，返回本次逐笔复核覆盖和未知原因；暂定提醒事件保留其生成时的覆盖状态。首次达到至少 20 笔已完成买卖且到账、扣模拟费用后盈利笔数超过一半时，运行子会话向开发协调者返回暂定胜率及样本数；历史交易结果修订时关联原事件返回更正。协调者向用户输出结果，并说明模拟账本口径及返回的来源、公司行为等未核验状态。协调者输出后，由运行子会话执行 `.venv/bin/fund-research forward-provisional-alert-ack EVENT_ID --live-config config/forward.json`，记录调用方已处理；用户实际送达状态以投递渠道回执为准。没有待处理事件且 `inspection_error` 为空时保持安静。`inspection_error` 非空时报告本次复核错误，并继续交接 `pending_events` 中已持久化的事件；outbox 读取失败直接报告错误。

官方日频净值更新后，分别看次日方向与 Brier 分数、相同日期的候选/频率对照、扣模拟费用后的账户收益。晚间申请使用未来开放日未知净值成交，买入之前的那一段涨跌不能算收益。少量正负案例只提出改进假设；新提示词/特征/非 LLM 模型另存方法，不能回写历史或直接宣称有效。只用已结算且早于当前预测的资料研究改进。

每天完成净值刷新后运行 `.venv/bin/fund-research forward-shadow-daily-cases --live-config config/forward.json`，归档影子买卖的日度价格观察。再运行 `.venv/bin/fund-research forward-provisional-trade-research --live-config config/forward.json`，归档当前暂定交易案例并评价现有非 LLM 候选。影子观察和主账户已结清交易分别统计；`insufficient_data` 表示继续积累样本，其他失败或过期状态保留原因。研究状态为 `completed` 时，取返回的 `run_id` 执行 `.venv/bin/fund-research forward-provisional-select --run-id RUN_ID --live-config config/forward.json`，按冻结策略重算候选，并将输出和实际调用时间保存至 `data/forward/research/日期/`。研究结果和分折只用于开发评价，未来窗口比较和策略切换按独立记录执行。

逐建议期限场景到账后，确定晚于实际执行和预计训练完成时间的带时区截止，分别执行 `forward-shadow-paid-research --action buy --training-cutoff 截止时间` 和 `--action sell` 并保存完整结果与实际执行时间。命令自动发现已绑定案例，分别评价买入扣费净利和卖出相对持有对照；零收益、未到账和未知案例保留各自状态。默认要求可核验来源 URL；需要探索缺 URL 的材料时显式使用 `--source-overlap-policy exploratory_unknown`，结果标记来源重叠未知。开发折使用本机历史记录并保留独立时间与跨进程完成认证状态；新模型推广须另经未来窗口验证。

需要冻结到账研究时，在研究开始前准备计划 JSON：`action` 为 `buy` 或 `sell`，`training_cutoff` 为未来带时区时间，`source_overlap_policy` 为 `require_verified` 或 `exploratory_unknown`，`n_splits` 和 `min_train_samples` 均为至少 2 的整数。`selection_policy` 包含正整数 `min_cases`、`min_dates`、`min_per_class`，非负 `min_brier_improvement`，候选顺序 `candidate_order`（支持 `numeric_logistic`、`char_tfidf_logistic`），以及 `evaluation_mode="development_only"`、`status="provisional"`。买入和卖出分别登记计划。依次运行 `forward-shadow-paid-plan-register 请求.json`、`forward-shadow-paid-plan PLAN_ID`、`forward-shadow-paid-freeze PLAN_ID`，保存返回的计划、评价 ID 和实际调用时间；使用 `forward-shadow-paid-evaluation EVALUATION_ID` 在截止后只读复核。计划和评价需在各自截止前完成登记，`locally_recorded` 表示本机记录与写后回执可读，`waiting` 和 `unknown` 保留原因并继续跟进；独立时钟、跨进程完成和最终持久性按返回状态披露。冻结结果包含完整案例投影、分折和候选开发评价；候选选择、最终拟合与未来对照另行执行。

日常运行可执行 `forward-shadow-paid-plan-prepare`，读取 `config/paid-shadow-plan-defaults.json` 的北京时间截止、提前量和分折设置，并沿用 `config/trade-candidate-development-policy.json` 的开发候选门槛，分别事前登记买入和卖出计划。相同方向和截止重复运行时复用原计划；新配置与原计划不同会返回 `configuration_changed`，新配置用于未来新计划。两个方向分别记录 ID 和状态，随后在实际截止前调用冻结入口。开发候选的案例数门槛与主账户胜率提醒分别统计。

运行 `forward-shadow-paid-research-advance` 可发现已有计划：截止前尝试冻结评价，截止后对已冻结评价执行候选选择，并登记选中的非基线模型。已错过截止的计划保留过期状态；单个计划失败时继续处理其他计划。模型仅供后续未来对照，主账户胜率仍独立统计。

完成净值刷新后，也可运行 `forward-shadow-paid-research-cycle`。它优先处理已有绑定的紧急信号，按截止时间发现和恢复期限绑定及卖出持有对照，再登记新绑定的信号、推进独立配对账户与影子日度监督，并使用最近已验证净值批次结算；`workflow_alert` 阶段返回主账户待交接提醒，按上方提醒交接规则处理。随后准备研究窗口与采用政策，推进研究并复核未来评分，为符合条件的未来载体准备独立账户，并在周期末尾重审方法变化前已确认的历史影子案例。重审版本使用实际确认时间作为新的标签可用时间。采用政策默认值来自 `config/paid-shadow-adoption-defaults.json`，原政策固定后不随配置变化；冲突和已错过登记的窗口按返回状态保留。新建议应在真实截止前推进，逐阶段检查返回状态及各项等待、异常；紧急排序降低排队风险，实际登记以完成时间为准。该入口使用已有本机研究材料，研究订单写入独立模拟账户。

频率基线和隔离折完整时，冻结结果保留每个候选的实际状态；部分候选失败时，评价保持 `partial` 并保存失败原因。后续选择须逐候选核对全部共同验证案例和冻结门槛。频率基线、输入或分折无法核验时，冻结入口返回 `unknown`。

训练截止之后，运行 `forward-shadow-paid-select PLAN_ID EVALUATION_ID`，再用 `forward-shadow-paid-selection SELECTION_ID` 核对冻结的选择。选择为候选且状态可核验时，用 `forward-shadow-paid-model-publish SELECTION_ID CANDIDATE TARGET` 拟合并登记模型；买入 `TARGET` 为 `paid_buy_net_profit`，卖出 `TARGET` 为 `paid_sell_minus_holding_control_net_profit`。`forward-shadow-paid-model MODEL_ID` 只读核对登记和模型字节哈希。选择为 `baseline` 时继续使用基线；候选登记结果用于后续影子预测与未来对照，主账户策略按独立验证结果决定。

未来对照在开始前准备独立 JSON：填写已登记 `model_id`、`horizon_protocol_id`、`action` 与对应 `target`、排序后的 `fund_codes`、北京时间 `forecast_start_time`、`forecast_window_minutes`，以及带时区的未来 `start_at`、`end_at`。模型和期限协议须在计划登记前完成；期限协议固定每只基金的费用、金额和持有规则。运行 `forward-shadow-paid-future-register 请求.json` 并用 `forward-shadow-paid-future-plan PLAN_ID` 核对。每条实际建议完成期限绑定后，在该建议真实截止前运行 `forward-shadow-paid-future-signal PLAN_ID BINDING_ID`，以 `forward-shadow-paid-future-signal-read SIGNAL_ID` 核对；模型与频率基线使用同一预测材料。首次使用模型时按冻结样本重新拟合并核对模型字节，后续同进程复核依赖并加载新实例；耗时跨过截止时保留过期状态。使用 `forward-shadow-paid-future-coverage PLAN_ID` 查看冻结窗口内的本机建议覆盖，使用 `forward-shadow-paid-future-score PLAN_ID` 复核到账案例并输出同例分数。未发现的建议、其他动作、受阻、逾期、待退出、待到账及来源未知分别保存；评分、模型和主账户胜率分别统计。

每次完成期限绑定后，也可执行 `forward-shadow-paid-future-advance`，自动发现已登记计划并为等待信号的实际建议逐条调用现有登记入口。读取各计划的覆盖及信号结果；未知、过期和等待绑定保留为部分完成，后续运行按实际时间重试。

净值刷新与影子场景推进后，运行 `forward-shadow-paid-future-score-all` 逐计划复核到账案例，保存输出和实际调用时间。未到账或没有非零配对案例的计划保持等待；单个计划核验失败时继续报告其他计划。

已有模型后可运行 `forward-shadow-paid-future-prepare`，按当前基金名单、下次预测时间及已登记期限协议准备未来窗口。已有窗口继续沿用原计划；预测时间或期限协议变化时返回 `configuration_changed`，模型或窗口身份无法核验时保留未知状态。

影子案例分别运行 `.venv/bin/fund-research forward-shadow-research --action buy --horizon 1 --live-config config/forward.json` 和对应 `--action sell`，按下一个基金开放日分别评价；输出及调用时间保存至当日研究目录。样本不足时继续积累，候选结果用于未来验证。

运行 `.venv/bin/fund-research forward-provisional-future-evaluation --live-config config/forward.json`，将已结清模拟交易上的未来收益信号与冻结频率基线按相同案例比较，并保存输出。持有、待到账和未知案例继续保留，评价结果与主账户 20 笔提醒分别统计。

选择结果为非基线候选时，运行 `.venv/bin/fund-research forward-provisional-publish --run-id RUN_ID --live-config config/forward.json` 登记暂定模型，并保存返回的模型身份。使用 `.venv/bin/fund-research forward-provisional-model-status MODEL_ID --live-config config/forward.json` 检查训练案例和模型状态。模型预测目标是模拟买入最终净盈利，未来观察和买卖规则分别评估。

随后运行 `forward-paired-prepare --live-config config/forward.json`：它按当前工程配置、可用模型和已登记的唯一方法准备未来配对协议，并为新协议事前固定清算计划和条款；默认逐批清算。返回 `waiting` 时记录原因并在后续刷新后重试；已创建的窗口沿用原模型。读取 `liquidation` 状态：历史 `legacy` 协议按原记录维护，自动清算使用具有事前回执的条款。比较准备初始化独立模拟账户，逐日动作从协议窗口开始后执行。

运行 `forward-counterfactual-prepare --live-config config/forward.json`，按 `config/shadow-counterfactual-defaults.json` 固定未来无模型共同影子计划。默认持有 10 个基金开放日；金额和规则取当前基金配置。没有已登记的唯一 NAV 方法时记录 `waiting` 并在后续刷新后重试。场景固定期限标签按独立目标归档，不能当作主账户最终净盈利模型的已验证成绩。

对已有归档案例的共同影子计划，记录带时区的当前实际时间，运行 `forward-counterfactual-research PLAN_ID --training-cutoff 时间`，按既定开发筛选策略执行本地非 LLM 候选评价并保存完整输出。样本或类别不足时继续积累；完成且选中非基线候选时，以相同计划和截止时间执行 `forward-counterfactual-publish 评价文件 --plan-id PLAN_ID --training-cutoff 时间`，并用 `forward-counterfactual-model-status MODEL_ID` 核查登记结果。开发折结果、独立未来验证与主账户胜率分别记录；策略推广须等待独立未来验证。

运行 `forward-counterfactual-evaluation-prepare --live-config config/forward.json`，按配置为已有可用固定期限模型准备未来评价窗口；缺模型、计划或时间时记录 waiting。通过 `forward-counterfactual-evaluation-list` 发现既有窗口，对每个已登记窗口执行 `forward-counterfactual-coverage ID` 和 `forward-counterfactual-score ID` 并保存结果。读取事前评价绑定通道 `signal_versions.v2`；顶层兼容指标属于旧版信号。来源无共同规范化 URL 只描述 URL 关系，主账户 20 笔胜率提醒仍单独统计。

配置中的申购/赎回费和确认/到账周期是有来源与假设的模拟口径；非销售渠道回执。初始本金、名单和交易规则随账户初始化冻结，已有账户改变这些设置会报错。变更需要有记录的迁移或新账户实验，不能删除数据库以隐藏旧收益。已选择并登记的现金分红由刷新推进；再投资、份额拆分及渠道舍入仍未处理，收益始终标为暂定。

## 未来主策略接口

V3 计划和资格使用事前登记的配对比较及严格门槛。运行 `forward-main-strategy-v3-register REQUEST.json` 登记计划，使用 `forward-main-strategy-v3-plan PLAN_ID` 核验；计划开始前运行 `forward-main-strategy-v3-qualify PLAN_ID BINDING_ID PAIRED_PATH` 并保存资格 ID，使用 `forward-main-strategy-v3-qualification ELIGIBILITY_ID PAIRED_PATH` 复核。`PAIRED_PATH` 可以使用相对项目根目录的路径。

配对资格通过后，对已登记的逐基金预测运行 `forward-main-strategy-v3-freeze PLAN_ID INTENT_ID PREDICTION_ID` 固定动作。自定义配对库路径使用 `--paired-path PAIRED_PATH`。随后以 `forward-main-strategy-v3-apply ACTION_ID ELIGIBILITY_ID PAIRED_PATH` 提交模拟建议，再用 `forward-main-strategy-v3-execution ACTION_ID` 核验建议及订单。`forward-apply` 在同一周期锁下按基金选择合格计划或既有舆情策略。已冻结动作使用原计划和原预测恢复，已提交订单由 `forward-refresh` 结算。

## 显式现金分红

用 `.venv/bin/fund-research forward-distribution-status` 检查三个已有账户的原政策指纹和选择。状态不是启用指令；不要因已提供接口就自动猜测分红方式、改配置或回填生效日期。需要执行选择时，依据明确方案准备 `schema cash-election` 对应JSON，以 `forward-elect-cash PATH` 原子写入三个账户；生效日15:00前才可新设，原政策保持不变。

实际取得并核验管理人公告后，按 `schema cash-dividend` 准备精确金额和完整日期，执行 `forward-register-dividend PATH`。公告登记日必须落在所选现金方式生效范围内，且历史确认份额已经可确定。三账户全部成功才提交，重复运行复用相同记录；不能用新ID绕过同一公告冲突。刷新仍仅推进已有事件，不自动取公告或登记分红。协议、更正限制和命令见[分红处理说明](../../../../docs/paper-events.md#旧账户选择与前向登记)。

2026-11-07首次只读核验时，三个前向账户均未选择现金分红。同日01:31，Terra／medium按[已审阅方案](../../../../docs/forward-distribution-rules.md)登记现金选择，生效日为11月9日；原政策、资金、订单及历史曲线不变，幂等重试通过。该操作没有登记公告或刷新报告，后续运行先查实际状态，不另造选择ID。完整执行证据在 `data/forward/validations/cash-election-20261107/execution/`。

## 看板和运行故障

启动只读页面：`.venv/bin/python -m streamlit run src/fund_research/dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true -- --report data/forward/report.json`。

页面地址 `http://127.0.0.1:8501`，每 30 秒重读报告；网页刷新不取行情或下单。它显示最新已取得的日频净值，不提供盘中实时报价。端口已在服务时不重复启动。主机休眠或 Codex 不可运行会影响计划任务；错过 20:45 只记录缺失并更新已有账户，不补造准时预测。

订单、账本和报告在本地持久化，代码及配置在 GitHub 私有仓库；运行数据未上传。出现数据库损坏、规则冲突、事件未处理或数据异常，保留原始文件，报告明确阻塞原因。不得通过删除记录、放宽时间检查或固定假净值消除错误。
