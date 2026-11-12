# 工具返回转存与故障恢复

本说明用于 Codex 工具编排环境把网页工具的实际返回交给本地 `web_capture`。它不增加搜索预算，也不认证网页内容。2026-11-05 的一次采集在搜索返回后调用 `btoa`，环境不存在该函数，导致返回未保存；该次调用只能记为转存失败，不能记成无搜索结果。

调用搜索前确认当前环境支持的存储能力。更换环境或保存方式时，用含中文、引号、换行的合成内容做一次写入和回读比较即可，不要用一次真实搜索测试编码。可用 `store/load` 时，收到工具结果先 `store` 原值，再序列化或写盘；这是当前工具会话的恢复手段，不代替磁盘归档。

在 `functions.exec` 中，`store/load` 是已提供的跨调用能力。每个采集子会话先保存合成写入回读成功的记录，随后才执行首个真实查询。取得真实返回后，第一步将完整封装放入本会话专用键，再调用下面的写盘代码：

```javascript
const payload = { started_at, completed_at, parameters, result };
store("assigned-worker/query-0", payload);
```

各键包含分工名与调用序号，保存失败后在后续调用用 `load` 取回同一个对象，继续本地归档。交接结果注明合成核验记录路径和实际使用的键。2026-11-13 医疗组首次查询在上述两步完成前执行，转存时再次遇到 `btoa` 缺失；该次查询的完整返回、来源数和精确时间保持缺失，后续查询使用已核验的传递方式。

通过 shell 将内容交给 Python 时，`JSON.stringify` 只是 JSON 序列化，不是 shell 引用。下面是已用合成内容核验的参数传递方式；`payload` 应从真实返回对象程序生成，`destination` 应是本次允许写入的绝对路径。不要手工重写结果，也不要把网页文本拼成代码。

```javascript
const quote = value => "'" + value.replace(/'/g, "'\\''") + "'";
const writer = "import sys,pathlib; p=pathlib.Path(sys.argv[1]); p.open('x',encoding='utf-8').write(sys.argv[2])";
await tools.exec_command({
  cmd: ".venv/bin/python -c " + quote(writer)
       + " " + quote(destination) + " " + quote(JSON.stringify(payload))
});
```

这只是小型返回的一个可用传递方式，不是新的采集器或通用文件工具。命令行长度或工具输出限制仍可能导致保存失败；保留原变量并选择当前环境已提供的可用文件入口，不能截断正文或重新查询替代原返回。随后使用现有 `prepare_web_capture` / `inspect_web_response` 核查来源边界。

失败后保留原错误、实际请求身份、已消耗预算以及哪些原值仍可恢复。返回仍在持久变量中时只重做本地保存；原值已经丢失时，另存缺失说明。继续剩余查询与重新执行失败查询是不同动作；不能悄悄增加预算、覆盖失败记录，或把部分采集称为完整样本。恢复后也不回填历史获取时间。
