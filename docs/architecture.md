# PDF Agent 架构草案

## 目标与阶段

研究方向已确定为 PDF（parton distribution functions，部分子分布函数）。当前以 NNPDF 的公开软件和文档为技术参考，未来允许接入特定 PDF 或软件。首个可执行任务为公开 PDF 比较，以及 NNPDF 软件论文的 ATLAS W+jet χ² 分析复现。已在 Linux / Python 3.12 环境运行；LLM 宿主保持可替换。

通用 CLI 的 `plan / prepare / run` 支持 `pdf_compare` 和 `dataset_chi2`。矩计算和 W+jet 复现各有专用命令，详见[复现记录](reproduction.md)和[工作流实测](benchmark-workflow-validation.md)。真实数据小拟合从 [`physics-agent fit`](fit-study.md) 进入。它管理有界进程、候选顺序和恢复证据，角色分工不参与调度。单阶段原生操作从 Python 接口 [`NativeFit`](pdf-fitting.md) 或[具体案例](../examples/README.md#拟合与验证)进入。对应文档记录了 NNPDF 4.1.6 下验证过的范围。HPC 调度、自定义 PDF 格式和 MCP 服务仍属后续设计。

单独的 [`replay` 入口](../examples/nn40-local50/) 复核已经完成的研究。通用数值工具接收带标签的数组，案例适配器负责两份档案、版本和来源链，工作流写出新报告。

[科研分工](../roles/README.md)由 `roles` 提供长期职责，`review` 冻结具体任务、输入与主结果，记录能力匹配、意见和裁决。宿主负责授权、实际派工与隔离。数值复核只读任务包，通过另一条求解路径复算。采纳仅适用于指定的科学问题，原研究状态与发布权限不变。

## 从 NNPDF 复用什么

| 组件 | 上游提供的能力 | Agent 侧的职责 |
| --- | --- | --- |
| LHAPDF | PDF 集的读取、成员访问、插值与相关元数据 | 选择来源，明确尺度、味道、成员和误差约定 |
| validphys | PDF 分析、数据与理论比较、图表和报告；支持 YAML runcard 与 Python API | 生成明确任务，调用原有能力，保存配置和输出 |
| reportengine | 解析声明式 runcard，组织 provider 的依赖和执行 | 复用单次分析的依赖处理，管理跨作业的研究流程 |
| nnpdf_data | NNPDF 实验数据及其元信息 | 登记数据版本、选择条件、协方差和来源 |
| n3fit 与相关命令 | 配置准备、神经网络拟合、演化和后处理 | 在选定拟合任务后组织作业、记录状态并核验结果 |
| EKO / PineAPPL / FK 表等 | 按具体任务提供演化、快速卷积和理论预测资产 | 核验理论设置与输入兼容性，按需调用 |

这些组件不要求同时部署。读取已有 PDF、计算可观测量和重新拟合所需的环境分别确定。

## 三类可替换接口

### 1. PDF 数据接口

回答“使用哪套分布”：记录来源、格式、版本或内容哈希、可用味道与成员、有效的 x 和 Q 范围、误差类型及置信水平、相关理论元数据。

候选操作为描述元数据、查询指定成员的 `x f_i(x,Q)`、按接口支持情况读取 `alpha_s(Q)`。调用处显式使用 Q（GeV），与 Q² 接口区分。公开或内部来源与 LHAPDF 或自定义格式分别登记。

组内网格若已兼容 LHAPDF，可复用同一读取适配器。组内 Python/C++/Fortran 函数需要单独包装；包装为可求值接口不代表自动兼容全部 validphys provider。必要时生成并验证标准网格，或使用专门的分析适配器。

### 2. 分析后端

回答“对已有 PDF 或拟合结果做什么”：例如比较分布及误差、计算部分子光度、调用理论网格得到预测、按指定协方差与数据比较、生成图表和报告。

每项任务须声明所需能力和输入。只有 PDF 网格时，不能宣称可以恢复原始拟合的训练记录或数据 χ²；需要相应的实验数据、理论预测资产、选择条件和协方差。

### 3. 拟合后端

回答“是否以及怎样产生新 PDF”：例如准备输入、提交拟合、查询状态、演化、后处理和收集诊断。

[`NativeFit`](../src/physics_agent/tools/pdf_fitting.py) 调用 `vp-setupfit → n3fit → evolven3fit → postfit`，实际命令与参数以固定版本文档为准。上游的配置一致性检查应保留；配置变更后重新准备相关资源。组内拟合程序通过另一适配器接入，而不要求改写上层任务定义。

## 现有模块的职责

| 模块 | 职责 |
| --- | --- |
| `configs/` | 研究目标、PDF 引用、数据/理论资产引用、原生 runcard 引用和验收条件 |
| [`.agents/skills/`](../.agents/skills/) | [正式技能入口](skills.md)，说明适用问题、方法选择和交付要求 |
| [`docs/references/`](references/) | 多个技能共用的物理约定、推断方法、工具说明和研究记录格式 |
| [`examples/`](../examples/README.md) | 具体研究的配置、脚本和验收方法 |
| `physics_agent.tools` | PDF 数据接口、分析后端和拟合后端的薄适配 |
| `physics_agent.workflows` | 当前：有界分析、七阶段 benchmark、原生执行与独立验收；未来：长作业、依赖失效与恢复 |
| `physics_agent.state` | 配置、软件/数据版本、种子、成员清单、日志和产物引用 |
| `physics_agent.validation` | 输入约定、数值稳定性、物理基准和结论适用范围 |

宿主先把用户问题分解为科学操作及依赖，再选择对应 skills 和执行工具。一个步骤可以使用现有适配器、NNPDF 原生 API/runcard，或需要开发的计算。研究配置与案例定义实例化这些步骤；当前示例不能限定领域工作流的范围。产物与验证证据关联，失败时修复负责的层并重新判断依赖。详见 [通用研究流程](agent-workflow.md)。

优先使用 Python API 或 CLI；NNPDF 内部的分析配置保持原生 YAML runcard。通用 CLI 的两个分析后端使用外层 JSON 任务配置，并生成可检阅的原生 runcard。`study.example.json` 仍是长期设计草案。MCP 可在需要跨宿主调用时暴露稳定工具；Plugin 用于封装交付，hooks 用于确定性的前后检查。这些机制均按需求再实现。

## PDF 特有的验证边界

- 区分 f 与 xf、Q 与 Q²、味道编号与基底；检查请求是否在支持范围内。
- 根据 PDF 集的元数据处理 Monte Carlo replicas、Hessian、中心成员和置信水平；不得将所有成员一律按相同公式求标准差。
- 将 PDF 误差、实验误差和理论误差分别记录；是否合并及其相关性由具体统计任务确定。
- 比较理论阶数、alpha_s、重味方案、尺度设置和适用对象，明确哪些差异是有意研究的变量。
- 卷积或 χ² 任务须绑定过程、分箱、cuts、数据协方差及理论网格版本。
- 数值检查可包括对原生工具的复现、插值或积分收敛和预期极限。求和规则检查须注明积分范围与尾部处理。
- 拟合诊断需考虑训练/验证划分、随机种子、replica 失败、后处理选择和适当的 closure test；任务成功退出本身不构成物理结论。

## 未来特定资产如何接入

| 将来提供的资产 | 需要的配套说明 |
| --- | --- |
| LHAPDF 网格 | .info 与成员 .dat 文件、版本、误差约定、适用范围和引用 |
| 自定义 PDF 函数或数据格式 | 函数签名或格式、单位、味道约定、插值/演化行为和参考数值 |
| 内部拟合程序 | 代码版本、运行环境、runcard、输入数据、协方差、理论资产及已核验的小型示例 |
| 内部报告或理论笔记 | 方法、约定和预期结果；它们不能替代可执行的计算程序 |

资产本体默认留在受控的本地或组内存储，仓库保存可共享的引用和接口说明。实际位置由本地配置解析。交给云端模型、远端仓库或报告服务的信息范围，应遵循课题组的分享许可；本地执行不自动意味着返回给模型的内容也是本地的。

## 参考与本轮核对

用户确定方向：2026-11-23。以下为架构技术参考；实际运行环境与资产版本另见复现记录。

- [NNPDF 代码入口](https://nnpdf.mi.infn.it/nnpdf-open-source-code/)
- [NNPDF 文档](https://docs.nnpdf.science/index.html)
- [代码结构](https://docs.nnpdf.science/get-started/nnpdfmodules.html)
- [validphys 与 reportengine](https://docs.nnpdf.science/vp/index.html)
- [validphys Python API](https://docs.nnpdf.science/vp/api.html)
- [PDF 图、距离和光度教程](https://docs.nnpdf.science/tutorials/plot_pdfs.html)
- [拟合流程](https://docs.nnpdf.science/tutorials/run-fit.html)
- [LHAPDF 格式与设计](https://www.lhapdf.org/design.html)
- [LHAPDF PDF 接口](https://www.lhapdf.org/classLHAPDF_1_1PDF.html)

核对了 NNPDF/nnpdf 的 `README.md`、`pyproject.toml`、`validphys2/src/validphys/api.py` 及 `convolution.py` 的接口说明。核对的代码快照为 [396290146b1de48363a41120cdd769d0d2f1fcde](https://github.com/NNPDF/nnpdf/commit/396290146b1de48363a41120cdd769d0d2f1fcde)。此记录表示架构调研所依据的版本，不表示本项目已经兼容或运行了该版本。

## 首个可执行版本与 Agent 宿主

仓库保存领域约定、任务配置和可独立调用的计算工具。自然语言任务的理解、文献检索、方案选择、错误诊断与结论整理由外部 Agent harness 执行；本包没有内置 LLM API 循环。操作规程见 [Agent 工作流](agent-workflow.md)。

执行器的生命周期是 `plan → prepare → run → status`。`prepare` 下载显式列出的 HTTPS 资产，核对 SHA256 并保留上游目录语义；`run` 使用本地 NNPDF loader、独立子进程、线程上限和超时，生成原生 runcard、CSV、图、验证结果和 manifest。结果状态中分别记录程序退出和文献数值验收。每次重算建立新运行目录；目前提供状态读取与可复跑能力，不提供中断拟合的断点续训或作业调度。

在单项工具之上，`workflows/benchmark.py` 为冻结的 `nnpdf-wplus-jet-v1` 提供完整控制器：先验证冻结定义，再检查环境、准备资产、调用现有科学 worker、独立启动 validphys CLI、调用冻结的 `check.py`，最后形成报告。它只负责阶段顺序、证据关联、失败处理和完成条件；物理计算保持在原有适配代码与 NNPDF 中，参考值验收保持在冻结 checker 中。接口和状态定义见 [工作流说明](benchmark-workflow.md)。

`workflow.json` 与独立 checkpoint 现在共同支持 W+jet 的阶段接续。`resume` 在新目录重新核对输入、环境和资产，然后按数值输入指纹和产物哈希复用计算、原生结果或验收证据；失效从对应阶段向后传播。`workflows/recovery.py` 管理这些身份、证据与本地活动进程检查，不引入新的物理计算。详情见 [可恢复执行](resumable-workflow.md) 和 [实测记录](resumable-workflow-validation.md)。

控制器仍为同步本地进程，不提供分布式调度或训练断点续训。宿主的自然语言规划、工具选择及人工介入率还需要单独评测。

发布 PDF 的插值和部分实验数据分析已有项目验证。通用 skills 可以为新问题选择方法与组织步骤；具体新过程网格、拟合、更新和统计方法仍需绑定实际实现并提供相应证据。方法指导、可调用实现与已完成验证属于不同层次。
