# 完整 benchmark 工作流

当前入口适用于研究者已指定的 `nnpdf-wplus-jet-v1`。它从冻结任务执行到可审查结果；本包不包含 LLM 循环，不会自行选择另一篇论文或把任意自然语言问题自动转换成新分析。

## 运行

先按 [环境说明](environment.md) 安装科学环境和本项目。在仓库根目录执行：

```bash
physics-agent benchmark nnpdf-wplus-jet-v1 \
  --repository-root . \
  --assets-dir data \
  --runs-dir runs
```

`--repository-root` 指向含 `benchmarks/` 与 `configs/` 的完整 checkout；单独安装 Python 包不会带入这些仓库文件。从其他目录调用时显式提供它。原生 validphys 和 checker 都使用启动本命令的同一 Python 环境。

若已经执行过资产准备，添加 `--offline`：

```bash
physics-agent benchmark nnpdf-wplus-jet-v1 \
  --repository-root . --assets-dir data --runs-dir runs --offline
```

离线模式核对已解压输入、资产收据及冻结的文件清单，不下载、不重新解压，也不要求保留下载压缩包。默认模式复用或下载配置中列出的压缩包、核对归档 SHA256 并准备选定文件。现有缓存不通过校验时保留错误，不能静默替换成另一套输入。`prepare TASK --offline` 也可单独使用；其通用校验与 benchmark 额外的冻结清单核对分属不同层次。

命令返回 JSON 和退出码；从 JSON 的 `workflow_directory` 取得本次目录。读取：

```bash
physics-agent status runs/<实际返回的目录名>
```

`status` 识别完整工作流的 `workflow.json`，也兼容旧单项任务的 `manifest.json`。命令成功时可阅读目录内 `report.md`；失败时也会尽可能生成报告。报告阶段本身写入失败时，以 `workflow.json` 和错误状态为准。

已有运行可用 `physics-agent resume "runs/实际已有的目录" --repository-root . --offline` 接续。它在新目录核对并复用有效阶段，详见 [可恢复执行](resumable-workflow.md)。本页的 `benchmark` 命令仍从头执行全部阶段。

## 七个阶段及完成条件

| 阶段 | 输入与动作 | 完成证据 |
| --- | --- | --- |
| `task` | 核对注册的 benchmark、contract/checker 哈希、输入 pins、binning 和任务规范化哈希 | 任务快照、冻结定义快照、执行源码指纹 |
| `environment` | 执行 doctor，核对依赖就绪以及冻结的 NNPDF/LHAPDF 版本 | `environment_check.json` 与命令日志 |
| `assets` | 准备或核对指定资产；核对冻结的解压文件清单 | 资产收据、每个文件的哈希与目录结构 |
| `calculation` | 调用现有科学 worker，执行本地卷积、协方差 χ² 和内部检查 | 原有科学运行目录、manifest、数据表、数组、图、日志 |
| `native` | 在独立进程调用原生 validphys 入口，使用生成的 runcard、指定 cache 和 `--no-net` | 保存的 runcard、原生 χ² 表与 histogram；进程退出码为 0 |
| `acceptance` | 调用原封不动的冻结 `check.py`，绑定本次 scientific/native 两个目录 | `grade.json` 及逐项检查；所有必需检查与五项文献参考值通过 |
| `report` | 汇总科学问题、状态、数值、参考值、误差范围与证据位置 | `report.md` 写入完成 |

只有所有必需阶段都完成，整体才返回 `passed`。如果计算产生了可读结果但文献参考值不一致，仍继续原生执行和独立验收，保留不同层次的诊断。其他依赖阶段失败后，后续依赖步骤记为 `skipped`，随后尝试生成失败报告。

这层流程遵循 NNPDF 的技术接口：[validphys](https://docs.nnpdf.science/vp/index.html) 提供 YAML runcard 和 Python API；其 [设计文档](https://docs.nnpdf.science/vp/design.html) 强调尽早校验输入与清楚报告错误。本项目通过独立程序组织这些接口，没有改变 NNPDF 的物理计算或 reportengine 内部依赖图。

## 证据与状态

总目录保存 `task.json`、`benchmark_snapshot/`、`workflow_sources.json`、`environment_check.json`、`events.jsonl`、`stages/`、`science/`、`native/`、`grade.json`、`report.md` 和最终 `workflow.json`。v0.4 增加 `checkpoints/` 和 `workflow.lock`；接续时部分科学目录来自原尝试，实际路径与清单记录在 checkpoint 中。失败时只保存已产生的部分；缺少产物不会补造。

各外部命令记录实际 argv、cwd、PID、时间、超时和退出码，以及独立的 stdout/stderr 日志。科学 worker 沿用已有 manifest 与日志。总目录的产物索引保存相对路径、字节数与 SHA256；`workflow.json` 本身不递归计算自己的哈希。

状态字段分别表达：

| 字段 | 含义 |
| --- | --- |
| `status` | 整个任务的最终结果：`passed`、`failed`、`validation_failed`、`timed_out` 或 `interrupted`；运行中为 `running` |
| `calculation_status` | 科学计算与内部数值检查是否完成；不独自代表文献复现通过 |
| `native_execution_status` | 原生 CLI 是否完成且产出必需文件；数值一致性另由 checker 检验 |
| `independent_acceptance` | 独立 checker 的证据是否完整并全部通过 |
| `reference_validation` | 冻结论文的五项数值是否全部通过；未得到完整证据时为 `not_assessed` |
| `agent_autonomy_evaluation` | 当前固定为 `not_performed` |

独立验收不会只相信一个 `status: passed` 字符串：还要求正确的任务/运行身份、完整的数值结果、逐项布尔检查、五项论文目标及成功退出码。即使独立验收已通过，报告写入失败时整体仍不通过。哈希用于识别版本和意外漂移；同一可写仓库中的校验器并不是隔离的安全边界，未来评测自主 Agent 时需要单独控制评分环境。

## 失败处理与资源

| 分类 | 典型原因 | 下一步 |
| --- | --- | --- |
| `input_mismatch` | 冻结定义改变、文件清单/哈希不符 | 恢复正确输入；有意改变物理问题时建立新任务/benchmark |
| `environment_error` | 原生库加载失败、依赖或版本不符 | 查环境日志，修复安装/路径后新建运行 |
| `asset_unavailable` | 缓存缺失或下载失败 | 准备配置中指定的资产后新建运行 |
| `calculation_error` | worker 失败或内部数值检查失败 | 查科学运行中的错误、日志及输入 |
| `native_execution_error` / `missing_evidence` | 原生 CLI 失败，或成功退出但没有完整产物 | 查该阶段命令与日志 |
| `validation_error` / `reference_mismatch` | 验收证据不完整、交叉检查或论文目标不符 | 阅读 grade 逐项结果；保留差异，不修改目标或容差 |
| `timed_out` / `interrupted` | 超时或可处理的中断 | 停止受管理进程组，保留该次尝试 |
| `reporting_error` / `internal_error` | 报告写入或执行器异常 | 查明确记录的阶段及异常，修复实现或资源 |

退出码为：0 完成且全部通过；2 输入/环境/执行/证据/报告错误；3 独立验收未通过；124 超时；130 可处理的中断。无效的命令参数或无法建立输出目录会在工作流创建前失败，此时可能没有工作流报告。

环境检查限 60 秒，资产准备默认限 1800 秒，可用 `--preparation-timeout` 在 1–3600 秒内调整；科学 worker 使用冻结的 2 线程、600 秒；原生 CLI 限 600 秒；checker 限 120 秒。安装不在命令范围内。完整流程并不承诺 600 秒内结束，冻结的 600 秒预算针对科学 worker。

超时、Ctrl-C 及主线程收到的 SIGTERM 会尝试终止当前受管理子进程组，并清理仍存活的组内后代。SIGKILL、系统崩溃或存储彻底不可写时无法保证完成最终记录。v0.4 的 `resume` 可核对已落盘的阶段 checkpoint 并接续；未完成阶段重新执行。当前仍是同步的本地运行，不提供队列、自动重试或训练 checkpoint 恢复。

## 物理与评测范围

科学定义保持 [benchmark v1](../benchmarks/nnpdf-wplus-jet-v1/README.md) 原样：ATLAS 8 TeV W+jet 的 16 bins、NNPDF3.1 NNLO、theory 200、legacy 数据、指定 QCD 修正与实验协方差、成员 0 中心预测、100 个 replicas 及总体标准差。未重新拟合 PDF，也未重新生成 QCD 理论表。

原生 CLI 是独立进程，但与 worker 共用 NNPDF 物理实现；冻结 checker 从保存的预测和协方差重新计算二次型。这提供接口与统计计算的交叉证据，不构成独立 QCD 理论计算。

本轮验证了完整数值流程和失败处理。新开一个 Python 进程执行本命令，仍不能视为新 LLM 会话自主完成任务。宿主能否理解问题、挑选正确工具、诊断并修复异常，以及需要多少人工介入，应在后续正式 Agent 评测中分别测量。
