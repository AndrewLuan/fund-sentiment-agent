# #16：全量离线回归在哪里停止，影响哪些工作

2026-11-27 完整 pytest 进程只执行了前缀，没有完成。此次取证保留了当时完整标准输出与错误输出，放在同目录的 `issue-16-evidence/`，可用 `gzip -dc 文件名.gz` 查看。所有时间为北京时间；复跑不触发 GitHub Actions，不调用金融接口，使用合成数据和 pytest 临时目录。

## 还原 11 月 27 日

从原命令记录核对，工作目录为本项目 checkout，使用本地 Python 3.13 环境：

```sh
.venv/bin/python -m pytest -q -x --tb=short > /tmp/fund-issues-final-pytest.log 2>&1
.venv/bin/python -m pytest --collect-only -q > /tmp/fund-issues-collected.txt
```

当时收集 5,832 项。执行 147.60 秒时，操作方于 11:02:09 给正在运行的 pytest 发送 Ctrl-C，退出码 2；948 项通过、0 项报告失败、0 项报告跳过、第 949 项被中断、剩余 4,883 项未开始。最后一个完成的用例是同模块的 `test_action_sync_change_between_capture_and_locked_check_is_rejected`。正在运行的是 `tests/test_fixed_horizon_paired_cases.py::test_real_v2_liquidation_and_terminal[legacy-carrier]`。

后续 `--full-trace` 取样也是主动中断（12.66 秒、退出码 2）；另一次 `-o faulthandler_timeout=15` 只是转储采样栈，随后进程收到 TERM，退出码 143。均未报告断言失败、死锁或 OOM。原日志没有 RSS 记录。采样在合成案例准备函数 `real_prepared_pair` 的研究模型训练；它构造四组、八个影子案例，反复校验每批 NAV 的来源与内容，并经 archive / audit / read_batch / validate_history 检查规范历史。深栈说明当时正在执行的阶段，并不能单凭一次采样证明永久卡住。

另一次看板、生产报告、MCP、反馈及直接依赖的 16 文件回归为 261 passed，83.17 秒，退出码 0。它和 948 项前缀有重叠，不将两者相加。

## 11 月 30 日复核

使用已有 checkout，基线为 1edad51a73671b4f069aa539da31ebe04fd128cf；其他 issue 同期修改工作区。macOS 15.7.3 arm64，Python 3.13.0，pytest 9.2.0，pandas 2.3.3，NumPy 2.5.4，scikit-learn 1.9.1。复核初始收集顺序仍为 5,832 项，第 949 项正是上述 legacy 参数。

```sh
.venv/bin/python -m pytest -q --durations=5 tests/test_dashboard*.py tests/test_live.py tests/test_live_registered_settlement.py tests/test_live_cycle_registration.py
```

该范围 129 passed、0 failed、0 skipped，37.27 秒，退出码 0。样本是本地看板、运行循环、冻结、恢复和结算的离线检查；不代表 Dot 云端已部署、准点运行或实际送达。

单独的 legacy 用例第一次复跑在 99.45 秒、退出码 1，freeze_action 中 `paired carrier and fixed policy differ`。当时共享工作区的 models.py 在用例执行中变化（23:07:46）；该文件参与研究协议的来源哈希。记录这次结果，但不把它归因于 11 月 27 日的中断，也不通过关闭身份校验来绕过。

保持相关源码稳定后再开四个独立 pytest 进程，复用当前 checkout，每项上限 450 秒；后面三项与第一项部分并行。运行形如（将 NODEID 替换为下表完整用例）：

```sh
.venv/bin/python -m pytest -q --showlocals --durations=2 "$NODEID"
```

| tests/test_fixed_horizon_paired_cases.py 中的节点 | 450 秒预算内的结果 |
|---|---|
| test_real_v2_liquidation_and_terminal[legacy-carrier] | 超时。已产生两份动作及最终观察，超过首轮异常位置。 |
| test_real_v2_liquidation_and_terminal[generic-carrier] | 超时。已产生两份动作及最终观察。 |
| test_complete_v2_window_evaluates_frozen_return_threshold[0-eligible] | 超时。已产生两份动作及最终观察。 |
| test_complete_v2_window_evaluates_frozen_return_threshold[0.9-threshold_unmet] | 超时。已产生两份动作及最终观察。 |

上限由 Python subprocess 驱动控制，不是 pytest 的失败断言；四个子进程均被超时终止，pytest 没有自行给出退出码。legacy 驱动因 TimeoutExpired 退出 1；另三项驱动捕获异常逐项记录后退出 0，不表示测试通过。四个安静模式 pytest 输出均为空；保留这些空日志及驱动结果。legacy 运行中抽样常驻 244,744,192 字节，临时案例目录约 3 MiB；这是瞬时值而非峰值，其他三项未单独量测内存。本轮未观察到 OOM。并发会影响耗时，450 秒只能说明本轮预算内没有结果。

**范围判断：** 慢路径在研究专用的成对组合、清算和晋升验收；未发现它阻塞日常功能专项。不能从通过的日常专项推断真实日程可用，也不能把中断前缀、专项或四个超时合并成完整套件通过。未改变研究逻辑、超时门槛或 CI 筛选。后续若需要确认全部研究断言，应在源码固定、无其他测试争用时为该模块安排独立长作业；原完整套件的后段仍待实跑。
