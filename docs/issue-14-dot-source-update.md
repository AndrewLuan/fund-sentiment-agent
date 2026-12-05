# Dot 原地更新固定版本源码（#14）

Dot 原位置为 `/workspace/shared/fund-sentiment-agent/project`，是解包的源码目录，没有 .git。首次切换至 `1edad51a73671b4f069aa539da31ebe04fd128cf` 的记录在同级 `issue14-cutover-20261130.xbKD3g/`。以后使用 Git 自带的 `git archive` 只交付已提交源码；dist 中的 wheel/sdist 不包含完整运行配置与文档，首次迁移的项目/账本整包也不用于更新。此途径需要一台可核实私库 main 的签发端和既有私有交付渠道，不授予 Dot GitHub 凭据。

**签发端。** BASE 取自 Dot 原路径本次只读核验匹配的完整提交号，并与上一份验收回执对照。两次记录冲突时按下方跨启动流程取证，保持业务门禁，等待恢复决定。用已授权的私库凭据核实最新 main；如果访问不可用，可由已登录的 GitHub 仓库页面核实 main 的完整 SHA 并从本机已有 Git 对象签发。无法核实则记录阻塞，不把缓存的 origin/main 当成最新。以下 shell 块遇错即停，OUT 是仓库外新建私有交付目录的绝对路径（不要复用旧目录）：

```sh
set -eu
: "${BASE:?上次验收 SHA}" "${OUT:?新交付目录}"
git fetch origin main
TARGET=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor "$BASE" "$TARGET"
git diff --stat "$BASE" "$TARGET"
umask 077
mkdir "$OUT"
git archive --format=tar --output="$OUT/base.tar" "$BASE"
git archive --format=tar --output="$OUT/target.tar" "$TARGET"
git show "${TARGET}:tools/dot_source_update.py" > "$OUT/dot_source_update.py"
(cd "$OUT" && shasum -a 256 base.tar target.tar dot_source_update.py)
```

签发前审阅差异，特别是 config、uv.lock、.agents 以及数据格式的变动。通过私有渠道传三个文件，将两个完整提交号、三个 SHA256 及原始 main 核实时间另记于受信会话。签发端要求目标已包含下方辅助脚本；首轮交付可单独审阅该脚本并从仓库外传送固定哈希版本。签发包不含 data、缓存、.venv、环境变量或工作区未提交改动。

**云端预检和切换。** Kaguya 确认不在真实周期或送达中，取得无其他写入者的维护窗口；保留原位置、挂载、任务和账户身份。未能排除并发则延后。将交付件置于项目外的新私有证据目录，按受信会话核对三份 SHA256 后，才运行该目录内脚本。先核实剩余空间，按首次切换记录在一致状态下对现有 data（包含 SQLite 及 WAL）、运行配置和其他持久状态做可恢复备份，记录路径、校验值、三账户及原请求 ID；备份不放在项目或被备份目录内。在云端同一 Bash 会话中设置：

```bash
set -eu
PROJECT=/workspace/shared/fund-sentiment-agent/project
cd "$ISSUE14_DIR"  # 项目外私有交付/证据目录
: "${BASE:?完整旧 SHA}" "${TARGET:?完整新 SHA}" "${OLD_HASH:?base.tar SHA256}" "${NEW_HASH:?target.tar SHA256}"
old=(base.tar "$OLD_HASH" "$BASE")
new=(target.tar "$NEW_HASH" "$TARGET")
python3 dot_source_update.py check "$PROJECT" "${old[@]}" "${new[@]}"
python3 dot_source_update.py apply "$PROJECT" "${old[@]}" "${new[@]}"
```

脚本要求 Python 3.11+。先核对旧包全部文件及新增路径，遇本地源码修改、同名未托管文件、符号链接或新目录类型立即停；只改动新旧包中变化的普通文件。data、.venv 等不在许可根目录内，旧版中已删除的源码会移除。包如新增可执行文件或新的顶层目录，先人工审阅并更新规则。

**切换当次的核验。** 留存起止时间、命令、退出码、两个提交号，以及 Linux 启动标识 `cat /proc/sys/kernel/random/boot_id`。记录项目物理路径、挂载信息和目标归档中每个受管文件的 SHA256。在项目外的同一挂载保存本次唯一标记，把标记位置、内容摘要、源码清单及其摘要另存于既有私有交付渠道，供下一次启动对照。更新器在替换文件后同步受影响的目录。若同步失败，保留退出状态，在同一维护窗口内使用同一对归档、同一参数顺序执行 `recover`，重新同步并核对文件。

在原路径记录 `pwd -P`、`uv --version`、`.venv/bin/python -VV`、`uv pip check --python .venv/bin/python`、`uv.lock` 摘要及日程工作目录，验证 CLI、[#9 的只读反馈检查](issue-9-feedback.md)和 `forecast-report`。保存原账本路径、SHA256、账户和请求身份，以及报告的 SHA256。此阶段登记为“当前启动已验证，等待重启回读”。

**跨启动验收。** 在原 Dot 云端电脑的下一次启动中，业务写入前先读 `boot_id`。相同标识的独立任务仅补充当前启动的验证记录。取得不同标识后，对照私有渠道留存的基准，在原物理路径逐项核验目标源码、盘上清单、项目外标记和原账本。维护窗口内对照账本和报告哈希，有已登记的业务写入时按对应事务和原账户、请求身份核对差异。全部通过后登记新基线。启动时如读回旧版或发现账本来历待核实，保持门禁关闭，保存差异、挂载信息和命令回执，供调查及恢复使用。

**回滚。** 仍在无其他写入的窗口，若仅源码变化且尚无新业务写入，调用同一脚本，交换新旧包。完整安装后用 `apply`；中途被打断时仅对这一对已核验包使用 `recover`，它要求每个受管文件仍等于新或旧版本：

```bash
python3 dot_source_update.py recover "$PROJECT" "${new[@]}" "${old[@]}"
```

恢复依赖至原配置，再按旧版本重复 CLI 和账本身份核对。若已产生新账本记录、数据迁移或出现两版以外的源码，停止并保全现场，不自动覆盖数据或抹去新记录。回滚运行数据须另行核实并按授权操作。此流程可作为后续更新办法；不证明私库直连认证已恢复，下一次不同提交的真实交付应留一份独立验收记录。

## 在原云端启动中只读复核

12 月 1 日独立任务在切换时的同一启动内读回了 `a018c87` 的 942 个文件。12 月 3 日在另一启动中，相同路径的 920 个文件与 `1edad51` 全部匹配。12 月 5 日 20:30 的私有回执 `fund-14-20261205-2030-gate.zip` 中，`result.txt` 显示旧版 `live.py`、项目外标记与清单缺失、原账本和报告摘要匹配，业务启动前退出 42。该次 `check.sh` 在三项初筛均通过时仍以 43 停在只读阶段，恢复判断需要完整验收回执。平台工单所需证据是切换时的写回结果，以及后续启动实际绑定的后端卷与快照代次。[12 月 3 日 issue 回执](https://github.com/AndrewLuan/fund-sentiment-agent/issues/14#issuecomment-7364061895)

1. 当前调查使用原切换回执中的目标 `a018c87`、两份固定归档、原清单和标记摘要。可从受信交付渠道在运行目录外取得审阅过的新版核验脚本，核实其 SHA256 后独立运行。恢复方案获准后，再为实际切换的新提交重新记录基准。
2. 在实际切换时，把部署启动 ID、项目物理路径、挂载、脚本和归档摘要、账本及报告摘要和业务身份存至私有渠道。在原挂载生成唯一标记和盘上清单后，运行 Linux `sync -f "$ISSUE14_DIR"`（此处 `ISSUE14_DIR` 位于该挂载），记录退出码。私有渠道留存含**绝对路径**的 `sha256sum` 清单，至少覆盖项目外标记、盘上源码清单、原 SQLite 及报告，另记 SQLite 的 WAL、SHM、journal 存在状态及一致性备份。沿用历史部署的私有基准时按原回执还原这些比对条件。
3. 下一次启动在原云端电脑、业务写入前执行以下 Bash 片段。`old` 和 `new` 采用切换时的顺序和受信摘要。`ISSUE14_DIR` 是该次可读取的私有归档目录，`RECEIPTS` 是项目外已有的私有取证目录，`REFERENCE_SUMS` 指向私有渠道提供的原始摘要清单，`DEPLOY_BOOT_ID` 来自原切换回执。示例按无业务写入的维护窗口比对。发生过业务写入时，保存差异并逐笔核对原账户、请求、订单和预测身份。

```bash
set -eu
: "${ISSUE14_DIR:?}" "${RECEIPTS:?}" "${REFERENCE_SUMS:?}" "${DEPLOY_BOOT_ID:?}"
: "${BASE:?}" "${OLD_HASH:?}" "${TARGET:?}" "${NEW_HASH:?}" "${SCRIPT_HASH:?核验脚本的受信摘要}"
old=(base.tar "$OLD_HASH" "$BASE")
new=(target.tar "$NEW_HASH" "$TARGET")
cd "$ISSUE14_DIR"
umask 077
receipt=$(mktemp -d "$RECEIPTS/issue14-readback.XXXXXXXX")
PROJECT=/workspace/shared/fund-sentiment-agent/project
rc=0
(
  exec 2>&1
  PS4='+ $(date -Ins) '
  set -x
  trap 'rc=$?; date -Ins; echo "exit=$rc"' EXIT
  printf '%s  dot_source_update.py\n' "$SCRIPT_HASH" | sha256sum -c - || exit 41
  test "$(realpath -e "$PROJECT")" = "$PROJECT" || exit 41
  boot=$(cat /proc/sys/kernel/random/boot_id) || exit 41
  test -n "$boot" || exit 41
  echo "readback_boot=$boot deploy_boot=$DEPLOY_BOOT_ID"
  findmnt -T "$PROJECT" -no TARGET,SOURCE,FSTYPE,MAJ:MIN || exit 41
  source_rc=0
  hashes_rc=0
  python3 dot_source_update.py verify "$PROJECT" "${old[@]}" "${new[@]}" > "$receipt/source.json" || source_rc=$?
  sha256sum -c "$REFERENCE_SUMS" || hashes_rc=$?
  echo "source_rc=$source_rc hashes_rc=$hashes_rc"
  test "$source_rc" = 0 || exit "$source_rc"
  test "$hashes_rc" = 0 || exit 42
  test "$boot" != "$DEPLOY_BOOT_ID" || exit 43
) > "$receipt/commands.log" || rc=$?
(
  cd "$receipt"
  files=(commands.log)
  if [[ -f source.json ]]; then files+=(source.json); fi
  sha256sum "${files[@]}" > SHA256SUMS
)
exit "$rc"
```

`verify` 按两份归档的路径并集读取文件。JSON 为目标文件保存预期与实际 SHA256，为旧版已删除文件记录是否仍在，读取错误随对应路径保存。源码一致时退出 0，存在差异时退出 42，归档或参数错误时提前以非零退出。业务目录由原有账本验收覆盖。相同启动的回读记为当前启动记录。逐命令回执、实际退出码、证据目录及摘要通过私有渠道返回。

在原 SQLite 一致性备份上执行 `PRAGMA integrity_check` 和 `PRAGMA foreign_key_check`，对照原账户、请求、订单、预测身份及报告读取结果。上述证据与不同启动的源码、标记、清单及账本核验全部齐备后，登记部署验收。前向预测及结算按 [#6 的真实窗口](issue-6-11-cloud-acceptance.md) 验收。私库直连另行用 Dot 连接器核对原仓库和目标提交的可读性，或用获准终端身份执行 `git ls-remote`。如继续返回 404 或缺凭据，在 Dot 的 GitHub 连接入口核对对该私库的 Contents 只读授权，向用户报告具体缺项。
