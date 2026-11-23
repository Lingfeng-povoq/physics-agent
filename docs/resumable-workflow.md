# 已完成阶段的恢复与复用

从 `0.4.0.dev0` 开始，冻结的 W+jet benchmark 支持 `physics-agent resume`。
它读取指定运行目录，在**新目录**接续任务，核对后复用已完成阶段的证据。
研究者仍指定 benchmark；NNPDF / validphys 承担原有数值计算。

## 使用

在已安装科学环境的仓库中更新本包后运行：

```bash
python -m pip install -e . --no-deps
physics-agent resume "runs/之前的工作流目录" --repository-root . --offline
```

使用实际已有的目录替换示例。命令默认沿用该次尝试的资产目录，把新尝试放在同一个 `runs` 父目录；可以显式传入 `--assets-dir`、`--runs-dir`。已有缓存使用 `--offline`，每次重新核对文件，不下载或重新解压。需要下载缺失资产时省略 `--offline`，预算与 `benchmark` 相同。

命令返回新的 `workflow_directory`、报告位置和各阶段 `stage_execution`，例如：

```json
{
  "task": "executed",
  "environment": "executed",
  "assets": "executed",
  "calculation": "reused",
  "native": "executed",
  "acceptance": "executed",
  "report": "executed"
}
```

这表示前置核对重新执行，科学计算直接复用，原生 CLI、独立验收和报告重新执行。
报告同时说明各项复用或重算的原因。`status: completed` 与 `execution: reused` 分别表达阶段结果有效、证据来自之前的尝试。

需要主动重跑某一阶段及其后续阶段时：

```bash
physics-agent resume "runs/之前的工作流目录" \
  --repository-root . --offline --from-stage native
```

`--from-stage` 可选 `calculation`、`native`、`acceptance`、`report`。它只要求额外执行，不能强制使用已经失效的前序结果。报告总是重新生成；`--from-stage report` 仍会核对前序证据。

## 具体行为

| 上一次的情况 | 这次接续的行为 |
| --- | --- |
| 科学计算完成，原生 validphys 失败 | 核对并复用计算；重新执行原生 CLI、checker 和报告 |
| 验收已通过，报告失败 | 核对并复用计算、原生结果及通过的 grade；只重建报告，不启动这三个科学子进程 |
| 科学源码、Python 或依赖版本改变 | 使计算和依赖它的原生执行、验收失效并重算 |
| 科学计算产物缺失或内容改变 | 重算科学计算及后续阶段 |
| 原生产物缺失或内容改变 | 保留有效科学计算，重跑原生执行及后续阶段 |
| grade 缺失、内容改变或结构/身份不符 | 保留有效前序结果，重新运行 checker 和报告 |
| 新宿主会话继续 | 读取 `workflow.json`，调用 `resume`；完成状态、停止原因、证据和复用决策均来自文件 |

任务、环境、资产三个前置阶段每次重新检查。因此“只重建报告”是指没有重新做科学计算、原生执行或独立验收；仍核对其成立条件。
如果上游阶段重新执行，旧下游证据也不复用，避免将两个不同尝试的输入输出误配。

**更改冻结物理定义仍会被拒绝。** 例如修改 PDF 集、theory ID、cuts、协方差约定、参考值或 checker，不能通过 `resume` 变成同一 benchmark 的新结果。新的物理问题应有自己的任务和验收定义。

## 用什么判断可以复用

每个已完成的 `calculation`、`native`、`acceptance` 阶段都写入独立 checkpoint，并在工作流记录中保存 checkpoint 的 SHA256。checkpoint 含输入身份、证据目录、产物大小与 SHA256、必要的结果状态。

计算身份包括冻结 task / contract / input pins 哈希、实际资产目录及以下运行环境：

- Python 版本、平台及已安装 Python 包版本；包名规范化后比较。
- NNPDF / LHAPDF 版本；六个已登记的 validphys 源码文件。
- `tools/nnpdf.py`、`tools/assets.py`、`validation/contracts.py`、`workflows/reproduce.py`、`state/records.py` 的内容哈希。
- 当前 commondata 家族的 YAML 与 theory card，以及 LHAPDF 配置文件。

资产阶段还重新核验冻结的解压文件清单及每个文件。已完成计算的 manifest、内部检查和运行环境也必须与当前输入一致。

原生阶段的身份加入科学 checkpoint 的指纹、证据清单及原生执行方法的源码哈希。验收阶段再加入两个前序阶段的证据和冻结 checker 哈希。已有 grade 的复用仍检查 benchmark 身份、绑定的两个目录、完整数值、逐项通过状态和五项论文参考检查。

这是保守的复用策略：计算源文件只改注释也触发重算；环境中其他 Python 包版本变化也可能触发重算。本项目自身的发行版本号不进入数值身份，单纯更新调度或报告不会因为版本号递增而废弃结果。依赖的编译二进制目前按版本识别，未建立整个操作系统或所有动态库的逐字节快照。

## 文件与保留规则

| 文件或字段 | 作用 |
| --- | --- |
| `workflow.json`，schema version 2 | 本次状态、owner 身份、各阶段执行/复用状态与 checkpoint 哈希 |
| `resume.source_*`、`resume.decisions` | 原尝试路径/状态/失败原因/状态文件哈希，以及逐阶段决策 |
| `checkpoints/calculation.json` | 计算完成边界与完整科学产物清单 |
| `checkpoints/native.json` | 原生 CLI 完成边界及原生产物清单 |
| `checkpoints/acceptance.json` | 已通过验收的输入身份与 grade 证据 |
| `grade.json` | 本次执行的 grade，或通过校验后逐字节复制的旧 grade |
| `workflow.lock`、进程身份记录 | 防止对仍活动的本地尝试接续；区分 PID 被复用的情况 |

**复用的科学和原生目录保留在原来的位置，不复制大批证据，也不改写旧 manifest。** 新 checkpoint 记录实际来源；新报告链接到对应目录。复制的 grade 保留原 scientific/native 路径，不能把它解释为本次重新运行了 checker。

因此应保留当前尝试引用的旧目录。新目录单独移到另一台机器并不构成完整可恢复包；目前不提供运行目录搬迁、路径重写或自动删除旧运行的功能。资产目录改变也会保守地重新计算，以重新生成绑定实际路径的 profile。

## 进程中断与兼容范围

支持 Linux / WSL 的本地同步执行。新尝试使用文件锁，记录主进程和受管理子进程的 host、boot ID、PID 与启动时刻。仍运行的来源不能接续；管理进程被终止后若子进程仍活着，也不会启动第二份任务与它竞争。

checkpoint 在阶段成功后独立落盘。即使最后的顶层记录还写着 `running`，新进程也可以核验已经完成的 checkpoint；未完成阶段从头执行。不能恢复一个数值函数执行到一半的内存状态，也不是 n3fit 训练断点。

支持从已发布 `0.3.0.dev0`（`1cb70689cb70427e00754c8471a413ec7b33ba45`）的完整记录迁移：读取原 manifest、运行环境、全局产物索引和命令记录，在新目录形成 checkpoint。原生复用仅接受已登记的旧控制器实现；证据不足时重新执行相应阶段。没有可靠 owner 身份且仍标为 `running` 的旧版记录不自动接续，可用 `benchmark` 发起全新尝试。

这套机制不包含后台队列、自动修复环境、无限重试、分布式调度或完整训练。新 Python 进程的接续已经实测；新 LLM 会话的自主完成率仍须单独评测，`agent_autonomy_evaluation` 保持 `not_performed`。

## 技术来源与实测

NNPDF 的 [validphys 接口](https://docs.nnpdf.science/vp/index.html)与 [reportengine 设计](https://docs.nnpdf.science/vp/design.html)继续负责单次分析。这里增加的是跨尝试的证据核验与阶段接续，不修改上游数值算法或冻结物理验收器。

实现见 `src/physics_agent/workflows/benchmark.py`、`recovery.py` 和 CLI；测试见 `tests/test_resume.py`；实际运行和复用/重算结果见 [接续实测记录](resumable-workflow-validation.md)。
