# #9：历史反馈驱动的候选交接

本实现为父任务 [#3](https://github.com/AndrewLuan/fund-sentiment-agent/issues/3) 和 [#9](https://github.com/AndrewLuan/fund-sentiment-agent/issues/9) 提供反馈冻结、父子方法登记、共同日期评价及未来规则决定交接。实际采集、训练运行、预测、模拟交易与运行证据由 Dot 云端执行。当前开发工作基于 `cf0d70423c94eae2b9d7a7268dda8308e87349da`。

## 调研与复用

| 能力 | 固定来源 | 适配范围 |
| --- | --- | --- |
| 暂定模拟交易案例与数值候选 | 本仓库上述提交的 `provisional_trade_research.py`、`trade_training.py` | 沿用案例版本、标签可用时间、持仓/共享来源隔离、开发折与逐例输出 |
| 到账影子研究与未来采用 | 同提交的 `paid_shadow_research_workflow.py` 及 `paid_shadow_*` 模块 | 沿用已登记研究计划、模型、未来窗口、采用政策和独立模拟账户入口 |
| 方法版本与未来比较 | 同提交的 `models.method_content_id`、`Ledger.add_method`、`evaluation_plan.py`、`forecast_comparison.py` | 反馈候选登记到原方法账本；未来计划和逐例比较调用原实现 |
| 数值学习组件 | 本地安装及 `uv.lock` 中的 scikit-learn 1.9.1，BSD-3-Clause | 现有 sklearn 管线和时间切分继续负责拟合；新模块负责交接。参见[固定版本官方文档](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)与[许可](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/COPYING) |

新增薄层为 `src/fund_research/feedback_cycle.py`，入口为 `python -m fund_research.feedback_cycle`。它直接调用原 `Ledger.forecast_research_feedback`、方法登记和事前评价计划。宿主原生推理负责具体 Prompt、Skill、流程或因子内容；现有数值入口负责拟合。预算字段约束调用者声明的本轮用量，实际运行次数须与命令回执核对。

## Dot 的触发、预算和产物

运行位置为当前 Dot 云端持久化项目 `/workspace/shared/fund-sentiment-agent/project`，账本入口为其中 `data/forward/ledger`。Dot 应先核对自己的实际路径、当前提交、`config/forward.json` 和现有日程。基金采用配置中的 `003096`、`022653`、`023520`。

触发条件为出现新的已结算预测、结算更正、到账研究反馈，或距上次复盘满七天。每轮先固定 `as_of`，读取成功、失败、待结算和未知案例。本轮默认触发门槛为至少四个已结算父方法案例（inspect 和 register 省略门槛时均取 4）；日期数随报告返回。Dot 应同时查看实际日期覆盖，再确定候选及新验证窗口。样本未达到门槛时保存 `waiting`、`additional_settled_cases_required` 和下次继续条件。

每轮预算建议为一个候选、一次数值研究入口调用、最多四次原生检索、最多八次原文补读。`numeric_runs` 统计顶层数值入口调用，候选内部折数和模型数量由原入口协议记录。先选 `forward-provisional-trade-research` 或既有到账影子研究流程之一；后续追加研究另存预算决定。所有实际命令、开始/结束 UTC、退出码、完整输出和文件 SHA256 随本轮目录保存。

每轮目录采用 `data/forward/research/feedback/<真实时间>-<随机标识>/`。文件包括 `inspect-request.json`、`feedback.json`、宿主改写后的 `candidate.md` 或因子源码、`candidate-request.json`、原数值入口的 `research.json`、`candidate.json`、`plan-request.json`、`plan.json`、各次 `review-request.json` 和独立 `review-<时间>.json`。命令的 `--output` 使用独占创建；已有回执保持原样。空回执表示执行中断，检查原账本后选择新的回执名继续。

## 可执行交接

下列命令由 Dot 在已核对的云端项目根执行。`--ledger-root` 指向原账本；模块采用现有虚拟环境。每条命令同时保留实际终端回执。目录创建示例：

```bash
export FEEDBACK_RUN_DIR="$(.venv/bin/python - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
path = Path('data/forward/research/feedback') / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8])
path.mkdir(parents=True)
print(path)
PY
)"
.venv/bin/fund-research status
.venv/bin/fund-research --data-dir data/forward/ledger records methods
```

Dot 从真实方法列表选择本轮父方法，将其 ID 写入下方环境变量，并生成请求：

```bash
export FEEDBACK_PARENT_METHOD_ID='<实际父方法ID>'
.venv/bin/python - <<'PY'
import json, os
from datetime import datetime, timezone
from pathlib import Path
request = dict(parent_method_id=os.environ['FEEDBACK_PARENT_METHOD_ID'], as_of=datetime.now(timezone.utc).isoformat(), group='forward_on_time', minimum_settled_cases=4)
with (Path(os.environ['FEEDBACK_RUN_DIR']) / 'inspect-request.json').open('x') as f:
    json.dump(request, f, ensure_ascii=False, indent=2)
PY
.venv/bin/python -m fund_research.feedback_cycle inspect --ledger-root data/forward/ledger --request "$FEEDBACK_RUN_DIR/inspect-request.json" --output "$FEEDBACK_RUN_DIR/feedback.json"
```

宿主读取完整 `feedback.json`，逐条核对 `eligible_prediction_ids` 对应的原预测理由、证据与最新结算。`scores.win_rate` 为预测方向胜率，`brier_score` 为概率误差，均按目标日期等权；模拟交易净盈利胜率采用原 workflow 报告的独立口径。

`status=ready` 后，宿主形成一个可检验的具体改动。例如：原正文获取失败导致三基金舆情修正均为零，可提出“对打开失败采用第二个公开入口，并保存发布者、对象和期限”的流程候选。预算内实际取得的原文与失败分别保存，再固定改写后的 `candidate.md`。改变候选类型时将 `kind` 设为 `prompt`、`skill`、`workflow` 或 `factor`。

若本轮选择暂定交易研究，执行既有入口：

```bash
.venv/bin/fund-research forward-provisional-trade-research --live-config config/forward.json --n-splits 2 --min-train-samples 4 > "$FEEDBACK_RUN_DIR/research.json"
```

原命令返回 `insufficient_data` 时，保留其中的准备情况和继续条件。到账影子研究采用既有 `forward-shadow-paid-research-cycle`，它会按现有协议推进已登记计划、模型、未来信号与评审；逐阶段结果保存到本轮目录。训练候选选取和模型身份使用原流程输出。

宿主按 `CandidateInput` 结构准备 `candidate-request.json`：

```json
{
  "parent_method_id": "实际父方法ID",
  "name": "原文获取失败的第二入口流程",
  "hypothesis": "第二公开入口可增加截止前可判断的逐基金观点案例；效果在新的共同日期窗口评价",
  "kind": "workflow",
  "change_reason": "填写真实失败案例ID、原文获取情况以及具体改动依据",
  "files": {"candidate.md": "填写宿主实际修订后的完整内容"},
  "feedback_as_of": "从inspect-request.json复制原值",
  "feedback_sha256": "从feedback.json复制原值",
  "basis_prediction_ids": ["feedback.json中的真实已结算案例ID"],
  "group": "forward_on_time",
  "minimum_settled_cases": 4,
  "budget": {"candidates": 1, "numeric_runs": 1, "search_calls": 4, "open_calls": 8},
  "declared_usage": {"candidates": 1, "numeric_runs": 1, "search_calls": 0, "open_calls": 0},
  "research_artifacts": {"research.json": {"填写实际数值命令的完整JSON结果": "含命令、开始结束时间与退出码的运行回执一并留存"}}
}
```

实际生成 JSON 时将 `files` 和 `research_artifacts` 的值从已保存原件读入，填入真实用量。代码会检查反馈哈希、已结算依据、具体内容变化和声明预算，再将父版本、完整反馈、研究产物及其哈希纳入原方法指纹。父方法其他源文件随候选继承。

```bash
.venv/bin/python -m fund_research.feedback_cycle register --ledger-root data/forward/ledger --request "$FEEDBACK_RUN_DIR/candidate-request.json" --output "$FEEDBACK_RUN_DIR/candidate.json"
.venv/bin/fund-research schema evaluation-plan
```

按已有 `EvaluationPlanInput` 准备 `plan-request.json`。`candidate_method_id` 取 `candidate.json`，`reference_method_id` 取其父方法；固定未来 `starts_at`、`expected_panel` 和 `minimum_brier_improvement`。两臂使用同一基金日期面板和截止规则。所有日期依据 Dot 实际可执行时间及配置日历填写，方法与依赖先于计划登记。随后执行：

```bash
.venv/bin/python -m fund_research.feedback_cycle bind --ledger-root data/forward/ledger --request "$FEEDBACK_RUN_DIR/plan-request.json" --output "$FEEDBACK_RUN_DIR/plan.json"
```

Dot 在原日常预测入口形成候选与参照的真实前向预测，使用其各自方法 ID，并保留行情、检索、证据、时间和原始预测。数值模型推理继续使用既有模型入口；到账影子模型则继续其已登记的未来计划与采用政策。原 `forecast` 只保存宿主实际生成的预测；登记候选本身提供的是研究身份。

将 `plan.json` 的 `plan_id` 写成 `review-request.json`，格式为 `{"plan_id":"真实计划ID"}`。每次评审另取新的输出文件：

```bash
.venv/bin/python -m fund_research.feedback_cycle review --ledger-root data/forward/ledger --request "$FEEDBACK_RUN_DIR/review-request.json" --output "$FEEDBACK_RUN_DIR/review-<真实时间>.json"
```

`continue_observing` 对应尚未开始或覆盖待完整的原计划；回执保留逐例配对、缺失原因及覆盖。完整面板达到事前 Brier 门槛时返回 `adopt_candidate`，完整面板低于门槛时返回 `retain_existing_strategy`。双侧胜率、Brier、共同案例数、共同日期数和原计划评审均保留。决定范围为声明规则的研究建议，`automatic_strategy_change=false`；实际采用通过 Dot 现有授权运行和原采用入口处理。结算更正生成新的当前评审，旧回执保持原样。

## 当前真实本地反馈检查

2026-11-27 10:53（上海时间）对本地 `data/forward/ledger` 做只读检查。两个父方法分别为 `4221fc74af1a1ba58929417eefc2cbae7ed9c81be306d411d07fb56689dfe969` 和 `cf4fe6f790bae4f8848e264d39e8ba5a18642ea1af8b7a186a4a4e7b1f7e4a62`。各有三个已结算且方向错误的案例，全部目标日为 2026-11-04；按目标日等权的方向胜率为 0，Brier 为 `0.28840877914951996`。两方法的三个概率均为 `0.4629629629629629`。舆情原理由记录了正文打开失败和零调整，这支持上文的来源获取流程假设。

以至少四个已结算案例触发时，两者均返回 `waiting`，`additional_settled_cases_required=1`。当前日期覆盖为一天，下一轮同时检查新日期及实际观点增量。该检查读取本地历史留存，Dot 当前云端账本、候选生成、运行和未来结果待其实际执行取证。

## 离线验证与验收状态

`tests/test_feedback_cycle.py` 的 13 项同步离线测试通过，覆盖真实 Ledger 合成案例的反馈哈希、预算、父子内容与继承、研究产物指纹、样本不足、未来计划、共同日期胜率/Brier、结算更正及独占回执。Ruff 检查通过，模块 `--help` 展示检查通过。

反馈、事前计划、暂定交易研究和到账影子工作流共五个文件的最终专项验证为 **89 项通过**。命令为 `.venv/bin/pytest -q tests/test_feedback_cycle.py tests/test_evaluation_plan.py tests/test_forecast_research_feedback.py tests/test_provisional_trade_research.py tests/test_paid_shadow_research_workflow.py`，耗时 9.15 秒；五条警告来自现有 exchange-calendars/NumPy 时间单位弃用提示。本轮按用户要求执行本地验证，本轮提交通过 `[skip ci]` 跳过 GitHub Actions。

| #9 验收项 | 本轮状态 |
| --- | --- |
| Dot 触发、案例、预算和产物路径 | 本文已明确 |
| 假设、改动依据、父版本与内容指纹 | 本地真实反馈提出来源获取假设；登记行为有离线测试，实际候选由 Dot 补齐 |
| 既有训练、共同日期胜率与概率评分 | 复用入口和结果交接已实现；数值训练继续原模块，真实运行回执待 Dot |
| 新前向窗口和采用/观察/保留决定 | 复用原事前计划与 Brier 规则，离线完整闭环通过 |
| 至少一次 Dot 真实反馈候选和验证交接 | 待验收；当前本地样本返回 waiting，云端实际访问及运行由主会话交接用户处理 |

## 主会话集成文字

供 `docs/usage.md` 添加入口说明：使用 `python -m fund_research.feedback_cycle inspect/register/bind/review` 读取历史反馈、固定宿主候选、绑定事前计划并保存规则决定。参数为 `--ledger-root`、`--request` 和独占 `--output`；完整预算、字段、Dot 命令与待验收条件见本文件。

供 `docs/reuse.md` 添加复用记录：反馈闭环组合 Ledger 的历史反馈、方法内容身份和 `evaluation_plan`/`forecast_comparison`；暂定交易与到账影子研究继续原入口。新增薄层固定已阅读反馈哈希、改动依据、父方法、声明预算与研究产物指纹，双侧指标按共同目标日期等权，未来决定沿用原事前 Brier 规则。
