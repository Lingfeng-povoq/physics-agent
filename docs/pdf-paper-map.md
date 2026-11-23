# PDF 论文与 Agent 能力地图

日期：2026-11-23。用途：帮助理解 PDF 研究的物理逻辑，并为 Agent 后续能力建设提供参考。本文是研究说明，后文提出的能力不代表已经实现。

技术主线继续采用 NNPDF 官方代码与文档；物理实例加入 Tao Han、Yang Ma、Keping Xie 的轻子 PDF 论文，以及 Keping Xie 等的 CT18 光子 PDF 工作。NNPDF、CT18 和轻子电弱 PDF 不是同一套拟合程序，不能仅因名称里都有 PDF 就互换后端。

## 1. PDF 研究的共同骨架

PDF 写作 f_{i/B}(x,Q)，描述指定束流粒子 B 中、与硬散射因子化对应的 parton i 分布。x 是纵向动量份额，Q 是因子化尺度。严格说它是依赖因子化方案和尺度的场论对象；简单概率图像有用，但在高阶计算中不能据此强制每一种方案下的每个 PDF 在所有位置都为正。

对强子碰撞，一个分箱的理论预测通常具有结构

$$
T_b[f]=\sum_{ij}\int dx_1\,dx_2\,
f_{i/B_1}(x_1,\mu_F)f_{j/B_2}(x_2,\mu_F)
\hat{\sigma}_{ij,b}(\mu_F,\mu_R;\theta_{\rm th}).
$$

实验提供 D_b 和误差/相关性；理论计算提供硬散射系数；PDF 将束流与硬散射连接起来。这里的 \hat{\sigma}_{ij,b} 已包含分箱和相空间定义，不能只给 PDF 网格便宣称可以算任意过程。

于是有两种基本问题：

- **正向预测**：给定 PDF 与理论设置，计算截面、分布或数据—理论 chi-squared。
- **反向确定**：给定数据和理论框架，推断 PDF 及其不确定度，并检验方法是否可靠。

本项目第一个 benchmark 属于正向预测与数值复现。PDF 全局拟合则属于第二种任务。

尺度依赖由 DGLAP 型方程组织：

$$
\frac{\partial f_i}{\partial\ln Q^2}
=\sum_j P_{ij}(\alpha_s,\alpha,\ldots)\otimes f_j.
$$

方程给出如何演化；还需要边界条件、粒子种类、阈值、耦合、微扰阶数和匹配约定。对质子，低尺度分布包含非微扰信息，需要实验等输入约束。对轻子，很多分布由可微扰计算的辐射产生，但低尺度 QCD 与匹配处理仍可能带来不确定性。[R1]、[R2]、[R4]、[R5]

## 2. 三类常见的 PDF 论文

| 类型 | 核心问题 | 典型产物 | 必需能力 |
| --- | --- | --- | --- |
| PDF 确定/拟合 | 哪些分布能同时解释数据？新数据或新理论如何改变它们？ | PDF ensemble、拟合质量、误差、稳定性/closure tests | 数据与协方差、理论预测、拟合、诊断 |
| 演化/形式体系 | 应纳入哪些 partons、分裂核、阈值与匹配？近似如何影响分布？ | 演化方程、初始条件、PDF 网格、守恒与极限检查 | 理论约定、数值演化、匹配、精度控制 |
| PDF 唯象应用 | 这些 PDF 对可观测量及其不确定度有什么影响？ | luminosities、截面、分布、不同 PDF 的比较 | PDF 接口、过程系数/网格、卷积与误差传播 |

一篇文章可以跨越多行。例如新 PDF 确定完成后，一般还会计算若干截面，说明这种改进对实验物理有什么意义。不能把第三类中的一次成功比较，自动计为第一类的拟合复现。

## 3. 一篇标准 PDF 文章怎样组织

以下是综合几篇参考论文得到的阅读与设计框架，不是强制所有作者采用的章节模板。

### 3.1 引言：到底缺少哪一块物理？

好的起点是一个具体缺口：某个 x 区间的 gluon 不确定度过大；新实验数据能否约束 strange/charm；光子诱导贡献是否影响高质量尾部；轻子束流在高能下是否仍可按单一入射粒子处理。

读完引言应能说清“相对于已有知识，本研究改变了什么”和“为什么值得改变”。Agent 应把它转成可检查的研究问题，而不只是识别文章中有哪些图。

### 3.2 输入与理论设置：比较发生在什么条件下？

应明确束流、PDF 种类、数据与版本、分箱、fiducial cuts、协方差、理论阶数、alpha_s、重味方案、因子化/重整化尺度、QED/EW 是否纳入等。

这些设置决定比较是否有物理意义。例如更换 cuts 会改变被研究的相空间，更换协方差可能改变 chi-squared；使用 NNLO PDF 不会自动把任意硬散射计算升级为 NNLO。

对于拟合文章，通常有数据清单和运动学覆盖图；对于演化文章，对应的是初始条件、匹配尺度和核的清单；对于应用文章，则是所用 PDF 集和过程定义。[R1]、[R2]、[R5]、[R6]

### 3.3 方法：怎样从输入到答案？

质子拟合需要选择初始尺度上的参数化、损失函数/似然、相关系统误差处理、优化与停止方法，以及不确定度生成方式。NNPDF 使用神经网络参数化和 Monte Carlo replica 思路，并通过相应的训练、超参数选择和验证体系控制方法。[R2]、[R7]

纯 QCD 的质子 PDF 还受到价夸克数与动量求和规则等约束，例如

$$
\int_0^1 (u-\bar u)\,dx=2,\qquad
\int_0^1(d-\bar d)\,dx=1,
$$

$$
\sum_{i=q,\bar q,g}\int_0^1 x f_i(x,Q)\,dx=1.
$$

若加入光子等 partons，动量求和的粒子集合必须相应改变。数值验证要记录积分范围、端点处理及精度；有限网格积分不等同于严格的 0–1 积分。

演化文章则着重说明分裂核、耦合、边界条件、阈值匹配和数值方法。它可能不包含任何神经网络训练。不要把“生成 PDF”一律解释为“拟合 PDF”。

### 3.4 主结果：新分布是什么样，变化来自哪里？

常见图包括 xf_i(x,Q)、相对于基线的比值、PDF 不确定度、不同 Q 的演化、不同数据或理论变体的对照，以及各数据集的 chi-squared。

需要区分中心值变化、误差变化与统计显著性。误差带变窄可能来自更多信息，也可能来自更强假设或不充分的误差处理；必须结合方法验证讨论。

### 3.5 验证：为什么相信这些结果？

软件成功退出是最低层检查。还要检查数值收敛、物理极限、求和规则和近似的一致性。

对拟合方法，closure test 的做法是用已知 PDF 产生伪数据，再检查拟合能否恢复已知生成规律及合理的不确定度。NNPDF 官方区分不同噪声层次；这与在真实数据上得到较小 chi-squared 的信息不同。[R8]

还可以研究更换数据子集、理论设置、随机种子、网络/超参数或匹配尺度时，结论是否稳定。每种变化应服务于一个明确的不确定性或稳健性问题。

### 3.6 唯象：新的 PDF 对什么观测量有影响？

从 PDF 图继续到 parton luminosity 或实际过程。例如有序初态的一种定义为

$$
\frac{d{\cal L}_{ij}}{d\tau}
=\int_\tau^1\frac{dx}{x}f_{i/B_1}(x,Q)f_{j/B_2}(\tau/x,Q),
\qquad \tau=\hat s/s.
$$

然后结合硬过程得到可观测量。应传播 PDF 不确定度，并将其与尺度变化或其他理论误差分开说明。Hessian 与 Monte Carlo ensemble 的成员含义和误差计算不同，置信水平也必须读取元信息。[R2]、[R5]

### 3.7 交付与结论：别人能用什么、能复现到哪里？

除物理结论外，还应说明 PDF 网格/代码、runcards、参考数据、软件版本和有效范围。复现某张图的分析不等于复现生成这套 PDF 的拟合，读取 LHAPDF 网格也不等于拥有其完整训练或演化实现。

## 4. 用三组具体论文看这个结构

### 4.1 NNPDF4.0：完整的全局拟合实例

[The Path to Proton Structure at One-Percent Accuracy, 2109.02653v4][R2] 的结构包括：

| 章节 | 作用 |
| --- | --- |
| 2：实验与理论输入 | 定义数据、覆盖和理论预测 |
| 3：拟合方法 | 参数化、约束、优化、停止与超参数 |
| 4：基线数据集的确定 | 选择 cuts，讨论数据质量与相容性 |
| 5：NNPDF4.0 parton set | 展示拟合质量、分布及数据比较 |
| 6：方法验证 | closure testing、future testing 等 |
| 后续变体与唯象分析 | 研究输入/方法依赖和物理应用 |

这说明“PDF 曲线”只是研究链条的一部分。架构上需要数据、理论、拟合、验证和应用模块共同支撑。

配套软件论文 [2109.02671v1][R1] 侧重软件结构、validphys 与应用示例。我们的 W+jet benchmark 选自软件论文，是一个清晰的小型入口；它不覆盖上面整套全局拟合。

### 4.2 Han、Ma、Xie：轻子中的电弱、夸克和胶子 PDF

建议先读短文 [High Energy Leptonic Collisions and Electroweak Parton Distribution Functions, 2007.14300v5][R3]，建立物理图像；再读较完整的 [Quark and Gluon Contents of a Lepton at High Energies, 2103.09844v3][R4]。

后者的实际组织是：

- Section 1：为什么高能轻子碰撞需要包含辐射产生的 partonic channels。
- Section 2.1：QED 与 QCD 演化、初始条件与匹配。
- Section 2.2：算出的 PDF 与 partonic luminosities。
- Section 3.1：标准电弱过程。
- Section 3.2：喷注产生及其物理影响。
- Appendix A：以价轻子 non-singlet 为例讨论 DGLAP 的近似解析与数值解。

基本图像是轻子辐射光子/电弱玻色子，这些粒子进一步产生夸克，夸克再辐射胶子。论文将分布计算连接到 luminosity 和截面，展示了“理论定义—数值结果—物理后果”的完整顺序。

这类问题通常从可微扰的轻子边界条件出发，而不是把质子低尺度 PDF 拟合方法原样搬过去。论文明确讨论低尺度 QCD 处理、匹配与重味近似，因此不能宣称所有轻子 parton 分布都完全没有非微扰不确定性。

对 Agent 的启示是预留 beam species、polarization/basis、evolution theory、boundary conditions、matching 和 kernel accuracy 等能力描述。读取 LHAPDF 格式只解决数据访问问题，不保证现有 NNPDF 的每个分析 provider 都适用于这些对象。

### 4.3 Keping Xie 等：CT18 光子 PDF，连接质子结构与精密唯象

[The photon PDF within the CT18 global analysis, 2106.10299v4][R5] 是与质子 PDF 技术主线很合适的对照读物。

其主线是：在精密强子碰撞计算中，需要更可靠的质子光子分布。文章比较两种构造：

- CT18lux：在各个尺度直接利用 LUX 关系确定光子 PDF。
- CT18qed：在较低尺度用 LUX 关系给出输入，再进行联合 QCD+QED 演化。

LUX 关系利用质子电磁结构函数等输入；这里不仅是给拟合器增加一个任意自由函数。论文随后讨论数值方法、不同物理来源与不确定度、动量守恒，再研究光子诱导的 LHC 过程。

章节 II 讲两种方法的关系，III、IV 分别展开两套构造及其检查，V 讨论高质量 Drell–Yan、WH、W+W- 和 top pair 等应用，附录处理 elastic/inelastic 分解及因子化方案转换。[R5]

当前本项目只支持 Monte Carlo PDF ensembles。CT18 的误差集采用 Hessian 语义；接入其发布网格以前，要实现并核验相应的误差与置信水平处理。复现发布网格上的一张比较图，也应与重新构造 CT18lux/CT18qed 区分。

## 5. 对本项目后续架构的具体含义

建议按物理任务组织能力，而不按“每一篇文章一个完全独立 Agent”组织。

| 研究步骤 | 应保留的对象 | 验证内容 |
| --- | --- | --- |
| 研究问题 | 目标观测量、研究变量、基准与结论范围 | 是否回答用户指定问题 |
| PDF 来源 | 束流、成员、基底、尺度/格式、误差语义 | 范围与成员语义是否兼容 |
| 数据输入 | 分箱、fiducial 定义、中心值、误差和相关性 | 版本、单位、顺序与协方差 |
| 理论预测 | 硬过程、理论网格、阶数、尺度、匹配 | 与数据/PDF 设置相容 |
| PDF 生成（按任务需要） | 拟合或演化配置、状态与输出 | 收敛、稳定性、物理约束 |
| 分析与推断 | luminosity、截面、chi-squared、误差传播 | 独立数值检查与参考验收 |
| 研究报告 | 图表、支持结论的数值、限制与可复跑入口 | 结论是否超出证据范围 |

NNPDF 官方 validphys/reportengine 已经组织很多单次分析依赖关系，Agent 应优先调用这些现成能力。[R6]、[R9] 后续的跨作业状态、错误恢复与任务级判断则需要我们补充。仅靠收集论文文本，不能代替可调用的理论与数值后端。

当前不因引入轻子 PDF 参考而更换技术主线。先完成并稳定评测 NNPDF 基准；以后根据选定物理问题决定接入拟合、QCD+QED/电弱演化或其他工具。

## 6. 与 Han / Xie 交流时最有帮助的具体问题

1. 哪个公开图或表最适合作为首个可复现目标，能否提供未舍入的参考数组？
2. 对应代码、网格、版本和输入卡在哪里，是否有最小可运行示例？
3. 初始条件、演化阶数、阈值匹配、低尺度处理及极化约定是什么？
4. 哪些误差来源进入发布的误差集，置信水平和成员语义如何解释？
5. 原文数字的预期数值精度是多少，哪些近似必须保留？
6. 最值得 Agent 自动完成的重复工作，是 PDF 演化、不同设置的比较、数据影响研究，还是过程截面与误差传播？

这些回答能直接变成输入合同、适配器需求和验收条件。

## 参考文献与技术资料

[R1]: https://arxiv.org/abs/2109.02671v1
[R2]: https://arxiv.org/abs/2109.02653v4
[R3]: https://arxiv.org/abs/2007.14300v5
[R4]: https://arxiv.org/abs/2103.09844v3
[R5]: https://arxiv.org/abs/2106.10299v4
[R6]: https://docs.nnpdf.science/tutorials/datthcomp.html
[R7]: https://docs.nnpdf.science/n3fit/methodology.html
[R8]: https://docs.nnpdf.science/tutorials/closuretest.html
[R9]: https://docs.nnpdf.science/vp/index.html

- R1: NNPDF Collaboration, An open-source machine learning framework for global analyses of parton distributions.
- R2: NNPDF Collaboration, The Path to Proton Structure at One-Percent Accuracy.
- R3: Tao Han, Yang Ma, Keping Xie, High Energy Leptonic Collisions and Electroweak Parton Distribution Functions.
- R4: Tao Han, Yang Ma, Keping Xie, Quark and Gluon Contents of a Lepton at High Energies.
- R5: Keping Xie, T. J. Hobbs, Tie-Jiun Hou, Carl Schmidt, Mengshi Yan, C.-P. Yuan, The photon PDF within the CT18 global analysis.
- R6–R9: NNPDF 官方的数据—理论比较、拟合方法、closure tests 和 validphys 文档。
