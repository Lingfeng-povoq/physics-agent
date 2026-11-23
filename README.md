# PDF Agent

A reproducible NNPDF research executor for an external agent harness.

本项目面向 **PDF（parton distribution functions，部分子分布函数）研究**。技术参考为 [NNPDF 开源代码](https://nnpdf.mi.infn.it/nnpdf-open-source-code/)及其[技术文档](https://docs.nnpdf.science/index.html)，并为以后接入特定 PDF、分析工具或拟合程序预留接口。

目标是让研究者提供物理问题、数据和验收目标，由 Agent 组织文献检索、计算、验证和报告。**当前已实现两个可运行的分析流程，并实际通过一项论文数值基准；自然语言理解与研究决策由外部 ChatGPT / Codex 等宿主承担。** 本包尚未内置 LLM 循环、全局重拟合或 HPC 调度。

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

再运行有固定文献参考值的数据分析：

```bash
physics-agent plan configs/atlas-wplus-jet.json
physics-agent prepare configs/atlas-wplus-jet.json --assets-dir data
physics-agent run configs/atlas-wplus-jet.json --assets-dir data --runs-dir runs
physics-agent status runs/<上一步返回的运行目录名>
```

PDF 比较的两个压缩包合计约 98 MB；ATLAS 任务另需下载约 **2.81 GB** 的官方 theory 200 压缩包，但只解压本任务相关文件及原有目录。`prepare` 缓存下载并检查 SHA256；`run` 在本地资产上计算，使用线程限制、独立子进程和超时。

每次运行建立独立目录，保存任务快照、原生 validphys runcard、数据与软件版本/哈希、CSV、PNG/SVG、日志、数值检查、文献验收和产物索引。`manifest.json` 中的执行状态与 `reference_validation` 分开记录：没有文献数值参考的任务可以完成计算，但不得宣称已通过文献复现验收。

## 如何交给 Agent

将仓库放在有科学环境和数据访问权限的执行环境中，让具备读写文件、运行进程能力的宿主读取 `AGENTS.md` 与 [Agent 工作流](docs/agent-workflow.md)。例如：

> 阅读 AGENTS.md 和 docs/agent-workflow.md。检查环境，复现 configs/atlas-wplus-jet.json 指定的论文基准；运行真实计算，检查数值验收，报告结果、失败原因和复现范围。

Harness 在仓库外管理模型、工具调用和研究循环；本仓库提供领域约定、计算接口与证据记录。同一套接口可供本地 Codex、具备代码执行能力的聊天环境或后续独立应用调用。读取 GitHub 文件本身不会执行计算，也不会自动连接研究者的本地电脑。

## 代码边界

| 路径 | 当前职责 |
| --- | --- |
| `src/physics_agent/cli.py` | `doctor / plan / prepare / run / status` |
| `src/physics_agent/tools/` | 资产准备、NNPDF / LHAPDF 薄适配、数值计算 |
| `src/physics_agent/workflows/` | 有界计算 worker、原生 runcard 和结果生成 |
| `src/physics_agent/state/` | 日志、环境与哈希、manifest |
| `src/physics_agent/validation/` | 配置约定和文献参考值验收 |
| `configs/` | 两个可运行任务，以及明确标记的长期设计草案 |
| `docs/` | 架构、Agent 操作规程、环境与复现记录 |
| `tests/` | 输入错误、资产完整性、物理选择条件与失败/超时状态测试 |

```bash
python -m pytest -q
```

12 项测试已通过；两个真实科学任务另行运行并记录，不在普通单元测试中自动下载大型资产。完整设计见 [架构说明](docs/architecture.md)。当前仅支持这两个后端及 Monte Carlo replicas；Hessian 误差、任意数据导入、拟合与作业恢复需要各自实现和验证。MCP、Plugin、hooks 或正式 skill 可以在工具接口稳定后增加，当前未安装这些集成。

仓库名 `physics-agent` 和包名 `physics_agent` 沿用初始项目。大型资产、内部资料和常规运行输出保存在仓库外；仓库目前未选择开源许可证，也未发布软件包。
