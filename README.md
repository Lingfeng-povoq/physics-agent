# PDF Agent

A reproducible NNPDF research executor for an external agent harness.

本项目面向 **PDF（parton distribution functions，部分子分布函数）研究**。技术参考为 [NNPDF 开源代码](https://nnpdf.mi.infn.it/nnpdf-open-source-code/)及其[技术文档](https://docs.nnpdf.science/index.html)，并为以后接入特定 PDF、分析工具或拟合程序预留接口。

研究者提供物理问题、输入和验收目标。外部宿主理解文献、确定定义并调用已有工具，科学代码负责计算并保存可复核的成员和输入。先从 [工具路线](docs/references/execution.md#find-the-tool)选择匹配的入口。定义超出既有接口时，查阅原生 NNPDF／LHAPDF provider，再按需扩展缺少的操作。

## 已实际运行的任务

从[原生执行入口](docs/native-execution.md)准备本地环境与资产，并查看 [NNPDF 27 项教程覆盖表](docs/nnpdf-tutorial-coverage.md)和[恢复入口](docs/native-recovery.md)。

| 能力 | 入口 | 已验证范围 |
| --- | --- | --- |
| 从配置启动新拟合 | [`physics-agent fit`](docs/fit-study.md) · [HERA 实测](examples/fit-iteration-dis/VALIDATION.md) | 训练与接续、全池筛选、EKO 演化、原生 postfit、LHAPDF 回读和两轮共同评价 |
| 专业分工与复核 | [`physics-agent roles` 和 `review`](roles/) | 七项职责，单代理自检与分进程复算。全球 χ² 的相关性对照和 HERA 网格偏差逐点核查 |
| 全球拟合档案复核 | [`physics-agent replay nn40-local50`](examples/nn40-local50/) | 从两份外部 ZIP 重算全局及分过程 χ²，核查候选、网格、误差带和成本。无需重新训练 |
| PDF 点值、组合、比值和有限区间矩 | [`LHAPDFEnsemble.point`、`point_ratio`、`moment`、`moment_ratio`](docs/pdf-derived.md#direct-lhapdf-evaluation) | 真实 LHAPDF 网格上的点值比和矩比，逐成员核验。保存输入指纹、分母诊断与积分收敛 |
| 单独运行有限区间矩任务 | [`physics-agent moments`](docs/pdf-moments.md) | LHAPDF 光子矩和总动量回归。独立任务配置可指定收敛、截断和尾部检查 |
| 质子–质子部分子亮度 | [`LHAPDFEnsemble.luminosity`](docs/pdf-luminosity.md) | 真实 gg、五味 qqbar、带权和非对称用例。含等价 validphys 原生核、独立积分、三种归一化及同集能量比 |
| 单数据集数据—理论比较 | [`prepare_nnpdf_dataset`、`compare_nnpdf_dataset`](docs/dataset-comparison.md#compare-a-registered-nnpdf-dataset) | theory 200、legacy FK，含 W+jet、HERA 的数据中心比较及 BCDMS 的固定 `t0` 子集 |
| 原始实验数据接入 | [发布表转换与局部 CommonData](docs/commondata-ingestion.md) | H1+ZEUS 920 GeV 质子束的 NC e⁺p 约化截面，逐行绑定 PineAPPL FK，验证固定 t0 协方差和完整成员 χ² |
| 多注册数据集联合比较 | [`compare_nnpdf_datasets`](docs/dataset-comparison.md#compare-registered-datasets-jointly) · [研究示例](examples/joint-dataset-comparison.md) | 原生联合实验协方差。双靶简单 PineAPPL DIS、固定 `t0`、replica 与对称 Hessian 真实调用 |
| PDF + alpha_s 复合误差 | [原生 bundle 与分量核验](docs/pdf-alpha-s.md) | NNPDF3.1 NNLO 的 replicas+as，成员级运行 alpha_s、逐点 PDF／亮度分量和合成误差 |
| MC／Hessian 表示转换 | [原生 runcard 与回读核验](docs/pdf-representation.md) | 真实 MC 压缩、对称与成对 Hessian 转 MC，固定种子，逐成员点值及 SLAC DIS FK |
| 成员统计 | [`MemberValues.summary`、`member_covariance`、`member_correlation`](docs/pdf-derived.md#statistics) | 真实 replica 与对称 Hessian 网格用于派生量和亮度。成对 Hessian 在公开 MSHT20 和 SLAC DIS 上实测 |
| 一步 Bayesian replica 重加权 | [`ReplicaPosterior.from_dataset_comparison`](docs/pdf-reweighting.md#python-core) | 与 validphys 的全部 replica 权重对照通过。固定伪数据更新验证预测、点值比和亮度的加权统计 |
| 固定协方差的线性 Hessian profiling | [`profile_dataset`](docs/pdf-profiling.md) | 已验证对称 Hessian 真网格卷积、单位高斯合成更新和推导量传播，成对响应有解析测试 |
| 固定边界 QCD 演化与阈值匹配 | [`prepare_operator`、`apply_operator`](docs/pdf-evolution.md#calculate-and-apply) · [验证入口](docs/pdf-evolution.md#verification-routes) | EKO 0.15.8 的 Les Houches 对照、阈值往返诊断、发布网格 101 成员传播 |
| 回溯性 Future Test | [官方子集拟合与原生 PDF 协方差](docs/pdf-future-tests.md) | PreHera 与 PreLHC 在同一 HERA NC 点轴上的实验和总协方差比较，完整成员及独立复算 |
| 外部理论协方差 | [原生 fitting/sampling、共同评价](docs/pdf-theory-covariance.md) | SLAC 质子和氘核数据，加／不加发布氘核误差的配对实验，以及独立矩阵、伪数据和权重复算 |
| 原生超参数扫描与过拟合诊断 | [两折 hyperopt、选定训练和 R_O](docs/pdf-hyperopt.md) | HERA DIS 的原生目标复算、postfit 成员验证交叉矩阵及固定种子的重采样 |
| 小型真实数据两轮拟合 | [NativeFit、原生迭代与共同评价](docs/pdf-fit-iteration.md) | HERA 318 GeV 两种束电荷的中性流 DIS。保留种子、权重、原生 veto、协方差、预测和比较报告 |
| 原生 QED 拟合与一次 LUX 迭代 | [FiatLux、EKO 与回读](docs/pdf-qed-fitting.md) | 成员级光子输入、含光子动量归一化、真实数据拟合和 QCD+QED 网格 |
| 原生极化 DIS 拟合与演化 | [极化 FK、TSR 与 LHAPDF](docs/pdf-polarized-fitting.md) | 固定非极化边界、带符号的原生训练、TSR 对齐的权重恢复与极化 EKO 数值核验 |
| 原生 PDF 拟合 | [`NativeFit`](docs/pdf-fitting.md#python-entry-point) · [HERA Level-0](docs/pdf-fitting.md#level-0-evidence) | 已运行 NNPDF 原生准备、n3fit、EKO 导出、postfit 及 Level-0 数值核验 |
| 不一致 closure 与误差模型诊断 | [原生误差缩放和配对 Level-2](docs/pdf-inconsistent-closure.md) | 双通道 HERA、同一个外层伪实验、两侧原生拟合及共同协方差评价 |
| Noisy closure 统计 | [`closure_diagnostics`](docs/pdf-closure.md#array-interface) · [HERA Level-1/2 示例](examples/closure-hera) | 共同固定协方差下的偏差、方差、`Δχ²`，并复核生成抽样、划分和通过原生 veto 的成员 |
| 原生数据分组与自定义图表 | [validphys 注册与小型回放](docs/native-execution.md#元数据分组与-provider) | 真实点号、替换数据和分组、跨组实验协方差完整重排 |
| 原生 PDF 分析与报告 | [validphys runcard 与数值验收](docs/native-pdf-analysis.md) | 两套完整 NNLO replica 网格。分布、比值、误差、replicas、两种距离、\(R_s\)、log-x 导数及 13 TeV \(gg\) 一维／二维亮度，含 HTML 与成员数据 |
| 已注册的 PDF 曲线比较 | [`configs/nnpdf40-vs31.json`](configs/nnpdf40-vs31.json) | NNLO、Q=100 GeV、8 个味道及两套公开 100-replica 网格，覆盖原论文 §5.2.1 的部分分析。[论文](https://arxiv.org/abs/2109.02653v4) |

表示转换的科学核验覆盖预选点值和单张线性 SLAC DIS FK。EKO 2.5.3 的 NNPDF4.0 网格对照保留 TRN 在小 (x)、低 (Q) 的 charm 超差记录。单通道 HERA 拟合可验证可观测量的恢复，味道方向仍存在退化。单次外层 noisy closure 的成员抽样结果仅描述该次实验，统计覆盖率需要独立的外层伪实验集合。参见[数据比较边界](docs/dataset-comparison.md)、[演化实测范围](docs/pdf-evolution.md#verification-routes)、[原生拟合](docs/pdf-fitting.md#level-0-evidence)和 [closure 统计](docs/pdf-closure.md#array-interface)。

上述工具以 Python 接口为主，并调用安装的 validphys、LHAPDF、EKO 或 n3fit。项目 CLI 覆盖注册任务和独立矩任务，有冻结合同的 W+jet 复现使用 benchmark 控制器。联合比较从 Python 或示例脚本进入。原生命令、Python API 与 CLI 的路由见[执行说明](docs/references/execution.md)。

## 首个冻结 benchmark

已有的 ATLAS 示例现已整理为 [NNPDF W+jet benchmark v1](benchmarks/nnpdf-wplus-jet-v1/README.md)：
固定原文图表、数据与理论输入、分箱、统计定义、五项参考值及舍入容差，并提供独立验收程序和未来新会话使用的固定任务。
它是公开的开发基准；当前只验收数值复现，尚未评测 Agent 自主完成率。
现可通过一个命令执行完整流程；七个必需阶段全部完成才返回 `passed`。本轮真实运行通过 **104/104 项独立检查**，详见 [工作流使用说明](docs/benchmark-workflow.md) 和 [实测记录](docs/benchmark-workflow-validation.md)。冻结的八个 benchmark 文件及科学任务配置保持原样。
PDF 研究的物理问题、典型文章结构以及 Han、Ma、Xie / CT18 的参考线索见 [PDF 论文与 Agent 能力地图](docs/pdf-paper-map.md)。

## 安装与运行

用 `git worktree list` 找到当前交付分支已检出的工作树并进入其根目录。应用阶段补丁时，按随附报告给出的父提交创建分支后用 `git am`。已有科学环境可通过 `PYTHONPATH="$PWD/src"` 绑定这个工作树。

本轮真实计算使用 Linux x86_64、Python 3.12.16、NNPDF 4.1.6、LHAPDF 6.5.6。新环境可从当前工作树使用下列入口，LHAPDF 安装及互操作范围见 [环境说明](docs/environment.md)。

```bash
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

在具有科学环境、数据权限和进程执行能力的宿主中打开仓库根目录。已明确的单项操作可以直接使用对应 skill 或工具。新研究需要选择方法、拆解多步依赖时，从 `pdf-research-plan` 开始。只打开选中的技能和相关工具说明。[技能索引](docs/skills.md) · [研究案例](examples/README.md) · [Agent 工作流](docs/agent-workflow.md)

> 使用 $pdf-compute-predictions。用已缓存的 NNPDF3.1 NNLO 计算指定 x、Q 处的奇异海比值，按 PDG 系数明确分子和分母，保留全部成员及统计约定。

固定案例按各自的合同运行。外部宿主负责理解问题和调用工具，本仓库提供领域约定、数值接口和证据记录。检查技能发现、接口可用性或数值结果时，分别记录证据来源。[验证层次](docs/skills.md#验证层次)

## 代码边界

| 路径 | 当前职责 |
| --- | --- |
| `src/physics_agent/cli.py` | `doctor / plan / prepare / run / replay / moments / benchmark / resume / status` |
| `src/physics_agent/tools/` | 资产准备、NNPDF / LHAPDF 薄适配、数值计算 |
| `src/physics_agent/workflows/` | 有界计算 worker、benchmark 控制器、checkpoint 与失效判断、进程管理和结果生成 |
| `src/physics_agent/state/` | 日志、环境与哈希、manifest |
| `src/physics_agent/validation/` | 配置约定和文献参考值验收 |
| `configs/` | 注册任务与示例，包括独立的矩工具配置 |
| [`.agents/skills/`](.agents/skills/) | 按物理问题选择项目技能 |
| [`examples/`](examples/README.md) | 具体研究的配置、脚本和验证方法 |
| [`roles/`](roles/README.md) | 专业职责、可移植派工协议和实测案例 |
| `docs/` | 架构、工作流、环境与复现记录。共享的[物理约定](docs/references/physics-conventions.md)和[工具说明](docs/references/execution.md)位于 `docs/references/` |
| `tests/` | 输入错误、资产完整性、物理选择条件与失败/超时状态测试 |

```bash
python -m pytest -q
```

轻量测试使用现有环境，真实网格和冻结工作流另有验证记录。项目使用已发布的 PDF 和本地缓存。已验收的科学计算可以在输入、实现与设置一致时复用，其范围和限制见 [工具路线](docs/references/execution.md) 和 [工作流实测](docs/benchmark-workflow-validation.md)。

仓库名 `physics-agent` 和包名 `physics_agent` 沿用初始项目。大型资产、内部资料和常规运行输出保存在仓库外；仓库目前未选择开源许可证，也未发布软件包。
