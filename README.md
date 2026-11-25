# PDF Agent

A reproducible NNPDF research executor for an external agent harness.

本项目面向 **PDF（parton distribution functions，部分子分布函数）研究**。技术参考为 [NNPDF 开源代码](https://nnpdf.mi.infn.it/nnpdf-open-source-code/)及其[技术文档](https://docs.nnpdf.science/index.html)，并为以后接入特定 PDF、分析工具或拟合程序预留接口。

目标是让研究者提供物理问题、数据和验收目标，由 Agent 理解指定文献，组织计算、验证和报告。**当前已实现两个可运行的分析后端，以及支持阶段接续、原生执行、独立验收和报告的 W+jet benchmark 工作流；自然语言理解与研究决策由外部 ChatGPT / Codex 等宿主承担。** 本包尚未内置 LLM 循环、全局重拟合或 HPC 调度。

## 已实际运行的任务

| 任务 | 输入与工具 | 验证状态 |
| --- | --- | --- |
| ATLAS W+jet 数据与理论的 χ² | 16 个数据点、NNPDF3.1 NNLO、theory 200、validphys / LHAPDF | [NNPDF 软件论文](https://arxiv.org/abs/2109.02671v1)图 3.3 的五项数值全部在公布精度内一致 |
| NNPDF4.0 与 NNPDF3.1 比较 | NNLO、Q = 100 GeV、8 个味道、公开 100-replica PDF 网格 | 数值接口检查通过；属于[原论文](https://arxiv.org/abs/2109.02653v4)§5.2.1 分析的部分复现，没有对原图进行逐点验收 |

首项实际结果：中心 χ² = **21.33043960**，N = **16**，χ²/N = **1.33315248**，replica χ² 均值 = **21.39802802**，标准差 = **1.11699832**。独立的协方差二次型计算还交叉检查了中心值与全部 100 个 replicas。范围、约定、参考值和兼容处理见 [复现记录](docs/reproduction.md)。这些计算使用已发布 PDF，没有重新训练 PDF。

## 首个冻结 benchmark

已有的 ATLAS 示例现已整理为 [NNPDF W+jet benchmark v1](benchmarks/nnpdf-wplus-jet-v1/README.md)：
固定原文图表、数据与理论输入、分箱、统计定义、五项参考值及舍入容差，并提供独立验收程序和未来新会话使用的固定任务。
它是公开的开发基准；当前只验收数值复现，尚未评测 Agent 自主完成率。
现可通过一个命令执行完整流程；七个必需阶段全部完成才返回 `passed`。本轮真实运行通过 **104/104 项独立检查**，详见 [工作流使用说明](docs/benchmark-workflow.md) 和 [实测记录](docs/benchmark-workflow-validation.md)。冻结的八个 benchmark 文件及科学任务配置保持原样。
PDF 研究的物理问题、典型文章结构以及 Han、Ma、Xie / CT18 的参考线索见 [PDF 论文与 Agent 能力地图](docs/pdf-paper-map.md)。

## 安装与运行

已执行的科学环境为 Linux x86_64、Python 3.12.14、NNPDF 4.1.6、LHAPDF 6.5.6。LHAPDF 是单独的编译依赖。环境文件提供本地 Conda 安装入口，详细步骤和实际测试范围见 [环境说明](docs/environment.md)。

```bash
git clone https://github.com/Lingfeng-povoq/physics-agent.git
cd physics-agent
conda env create -f environment.yml
conda activate pdf-agent
python -m pip install -r requirements-nnpdf.lock.txt
python -m pip install -e .
physics-agent doctor
```

先运行下载量较小的 PDF 比较：

```bash
physics-agent plan configs/nnpdf40-vs31.json
physics-agent prepare configs/nnpdf40-vs31.json --assets-dir data
physics-agent run configs/nnpdf40-vs31.json --assets-dir data --runs-dir runs
```

运行有固定文献参考值的完整 benchmark：

```bash
physics-agent benchmark nnpdf-wplus-jet-v1 \
  --repository-root . --assets-dir data --runs-dir runs
physics-agent status runs/<命令返回的工作流目录名>
```

已准备好指定资产时，添加 `--offline`：只核对缓存，不下载或重新解压。命令依次执行任务核对、环境检查、资产准备、科学计算、原生 validphys CLI、冻结验收器和报告。环境需事先安装；本命令不会自动改装环境。此前的 `plan / prepare / run` 单项入口继续保留，单独执行 `run` 不包含新增的完整 benchmark 验收。

**接续已有工作流：**

```bash
physics-agent resume "runs/之前的工作流目录" --repository-root . --offline
```

v0.4 会建立新尝试，保留旧目录，依据输入指纹和产物哈希决定复用或重算。原生阶段失败时可复用科学计算；报告失败时可复用已通过的计算、原生结果和 grade；代码或环境变化会使相关阶段及其后续结果失效。`--from-stage native` 等选项可要求额外重跑。旧版 v0.3 的完整记录也可核对迁移，详见 [使用说明](docs/resumable-workflow.md) 与 [真实接续实测](docs/resumable-workflow-validation.md)。复用证据仍在原目录，应与新尝试一同保留。

PDF 比较的两个压缩包合计约 98 MB；ATLAS 任务另需下载约 **2.81 GB** 的官方 theory 200 压缩包，但只解压本任务相关文件及原有目录。`prepare` 缓存下载并检查 SHA256；`run` 在本地资产上计算，使用线程限制、独立子进程和超时。

每次运行建立独立目录，保存任务快照、原生 validphys runcard、数据与软件版本/哈希、CSV、PNG/SVG、日志、数值检查、文献验收和产物索引。`manifest.json` 中的执行状态与 `reference_validation` 分开记录：没有文献数值参考的任务可以完成计算，但不得宣称已通过文献复现验收。
完整 benchmark 另外保存 `workflow.json`、独立验收 `grade.json` 和总报告 `report.md`；失败时记录责任阶段、错误类别与后续建议。超时和可处理的中断会停止所管理的进程组，保留该次尝试，重跑使用新目录。

## 如何交给 Agent

**通用 PDF 矩工具：** `physics-agent moments` 可对本地 LHAPDF 集计算任意味道线性组合的有限区间矩，逐成员传播 replica / Hessian 误差，并保存积分收敛、网格外贡献和可选的求和规则诊断。它使用独立任务配置，不改变原有 benchmark 的定义；详见 [接口说明](docs/pdf-moments.md) 和 [验证范围](docs/pdf-moments-validation.md)。

本地 LHAPDF 网格可直接用 Python [计算 PDF 派生量](docs/pdf-derived.md#direct-lhapdf-evaluation)。入口 `LHAPDFEnsemble` 支持 PDG-ID 线性组合的 `f`、`xf`、逐成员点值比和有限区间矩比，默认保留符号并限制在网格内。结果可保存原始成员、输入指纹、分母诊断和积分收敛，并按 replica 或普通 Hessian 误差表示汇总。

质子–质子[部分子亮度](docs/pdf-luminosity.md)可通过 `LHAPDFEnsemble.luminosity()` 逐成员计算。显式指定有序初态、尺度、快度范围和微分归一化，并用 `divide()` 计算同集能量比。

[原生数据—理论比较](docs/dataset-comparison.md#compare-a-registered-nnpdf-dataset)可用 `prepare_nnpdf_dataset()` 绑定已注册数据、理论、选点和固定实验协方差，再用 `compare_nnpdf_dataset()` 比较完整 PDF ensemble 和任意保留点子集。

将仓库放在有科学环境和数据访问权限的执行环境中，让具备读写文件、运行进程能力的宿主读取 `AGENTS.md` 与 [项目 skills](skills/README.md)，按需查阅 [Agent 工作流](docs/agent-workflow.md)。例如：

> 阅读 AGENTS.md，使用 $pdf-research-plan 组织并完成 nnpdf-wplus-jet-v1 的复现。检查实际 workflow.json、grade.json 与报告，汇报结果和复现范围；参考资料按 skill 指引读取，保持冻结的科学输入和验收定义。

Harness 在仓库外管理模型、工具调用和研究循环；本仓库提供领域约定、计算接口与证据记录。同一套接口可供本地 Codex、具备代码执行能力的聊天环境或后续独立应用调用。读取 GitHub 文件本身不会执行计算，也不会自动连接研究者的本地电脑。

## 代码边界

| 路径 | 当前职责 |
| --- | --- |
| `src/physics_agent/cli.py` | `doctor / plan / prepare / run / moments / benchmark / resume / status` |
| `src/physics_agent/tools/` | 资产准备、NNPDF / LHAPDF 薄适配、数值计算 |
| `src/physics_agent/workflows/` | 有界计算 worker、benchmark 控制器、checkpoint 与失效判断、进程管理和结果生成 |
| `src/physics_agent/state/` | 日志、环境与哈希、manifest |
| `src/physics_agent/validation/` | 配置约定和文献参考值验收 |
| `configs/` | 两个可运行任务，以及明确标记的长期设计草案 |
| `docs/` | 架构、Agent 操作规程、环境与复现记录 |
| `tests/` | 输入错误、资产完整性、物理选择条件与失败/超时状态测试 |

```bash
python -m pytest -q
```

轻量测试不自动下载大型资产；真实科学任务另行执行并记录。此前 W+jet 接续运行的原生执行和独立验收通过 104/104；新增矩工具的测试与真实网格回归见 [验证记录](docs/pdf-moments-validation.md)。完整设计见 [架构说明](docs/architecture.md)。原有两个后端支持 Monte Carlo replicas，W+jet 支持阶段接续；新增矩与成员统计工具支持普通 Hessian 表示，这不表示其他后端自动获得 Hessian 支持。任意数据导入、拟合与训练断点续训仍需各自实现和验证。已提供八个按通用研究步骤组织的 [skills](skills/README.md)，供宿主先分解问题，再按需组合；入口位于 `.agents/skills/`。具体案例在配置与案例参考中，执行可选择现有后端、NNPDF 原生工具或所需的新实现。方法说明与已完成的科学验证分别记录。MCP、Plugin 和 hooks 尚未部署。

仓库名 `physics-agent` 和包名 `physics_agent` 沿用初始项目。大型资产、内部资料和常规运行输出保存在仓库外；仓库目前未选择开源许可证，也未发布软件包。
