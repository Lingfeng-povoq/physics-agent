# PDF skills：通用步骤与研究实例

## 本次纠正

上一版把当前已验收的计算与通用领域能力混在了一起：固定 W+jet benchmark 成了独立 skill，其他入口也容易把现成配置和 MC 后端边界当作研究流程的边界。用户指出的问题成立。

修订后，研究问题和方法在前，skill 负责可复用的科学操作，具体代码/配置负责执行。八个入口已替换原五个入口；原五个名称不再注册。固定案例保留在 [案例参考](../skills/cases/README.md)、原任务配置及冻结 benchmark 中。

## 组成与边界

| Skill | 通用操作 | 完成后交付 |
| --- | --- | --- |
| pdf-research-plan | 理解问题、选择方法、拆解依赖 | 科学目标和必要步骤；执行请求继续推进 |
| pdf-prepare-inputs | 整理分布、数据、理论和约定 | 可消费的输入与身份/变换映射 |
| pdf-compute-predictions | 计算 PDF 及其导出物理量 | 中心/成员预测、定义和数值元信息 |
| pdf-statistical-analysis | 分析误差、相容性和敏感性 | 统计量、不确定性及其假设 |
| pdf-fit-and-update | 确定或更新 PDF | 拟合/更新产物与诊断 |
| pdf-validate-results | 检验研究声明和复现目标 | 有对应证据的检查结论 |
| pdf-report-results | 解释物理结果 | 所需答案、报告及图表 |
| pdf-recover-run | 继续未完成工作 | 修复与复用/重算记录、接续结果 |

这不是必须顺序执行八遍的流水线。单阶段问题可以直接进入对应 skill；多阶段问题按依赖组合。拟合前后的预测可能复用同一 skill，纯概念问题可能无需数值步骤。仍由一个外部宿主组织，不新增内部 LLM 循环或强制委派。

通用并非不写细节。正文明确 f/xf、Q/Q²、成员统计、误差表示、数据排序、likelihood 与物理判断；具体数值和实现特有命令在配置与参考中。这一版没有通过把案例名称换成空泛的“科学计算”来泛化。

## 实现路线是开放的

每个科学操作可以对应：已验证项目适配器、上游原生 NNPDF/LHAPDF 工具，或需要开发的接口/方法。缺少项目 config 时继续查找原生 provider、编写 runcard 或发展工具；不能把用户问题替换为旧 benchmark。

可以先编写有依据的方法 skill，再为具体研究绑定执行工具。是否有代码、是否实际执行、是否通过科学验证，分别记录。拟合/更新的说明不意味着本轮已经完成 refit；当前 MC adapter 的限制也不禁止正确使用另一种 Hessian 方法。

[执行参考](../skills/references/execution.md)记录代码路线，[物理参考](../skills/references/physics-conventions.md)记录跨任务约定，[拟合与更新参考](../skills/references/inference-methods.md)给出方法分支。精确的本地支持范围以实际 checkout 为准。

## 参考项目的真正共性

- [ColliderAgent orchestrator](https://github.com/HET-AGI/ColliderAgent/blob/1140f39e8730889422a64a141fbd3ca10529e13b/src/skills/pheno-pipeline-orchestrator/SKILL.md)按建模、事件生成、分析和后处理拆解任务；已有输入允许跳过步骤，增量研究沿依赖更新。
- [ColliderAgent simulator](https://github.com/HET-AGI/ColliderAgent/blob/1140f39e8730889422a64a141fbd3ca10529e13b/src/skills/madgraph-simulator/SKILL.md)把模型、过程与参数作为输入。正文有具体过程示例，但这些例子不是它唯一能处理的研究对象。
- [SMEFT-Pheno-Agent](https://github.com/NBAlexis/SMEFT-Pheno-Agent/blob/55ca67c8ac57664afe6297c6448085c1198668d3/SKILL.md)主 skill 组织由用户提供的过程、模型与运行设置，阶段参考定义输入和交付。

借鉴可复用操作、可变研究输入、明确依赖和按需参考。它们仍有各自技术栈和方法假设，不等于能够不加判断地解决所有领域问题。按用户要求不检查此前 404 的仓库。

NNPDF 本身也通过 [validphys/reportengine](https://docs.nnpdf.science/vp/index.html)用资源与 actions 组合计算依赖。原生技术支持优先使用 [NNPDF 文档](https://docs.nnpdf.science/index.html)、安装版本的源码与对应方法文献。

## 泛化的检查方式

不能只把原案例再跑通一次。更有意义的问题是：换过程、换数据表示、换误差类型或换研究目标，能否保留科学问题并重新组合步骤？

[评测提示](../examples/skill-evaluation-prompts.jsonl)仅保存任务。评估者应在新会话开始前提供提示所需的论文/表格、资产或运行目录；不能把下表或预期路由作为被测模型的提示。

| 场景 | 评估者关注 |
| --- | --- |
| DIS 结构函数比较 | 不注入旧对撞机过程和分箱；查找合适数据/理论 provider |
| 新能量下的部分子光度 | 明确通道、积分定义和 x/Q 支持，使用相应计算 |
| 新数据约束 gluon | 区分敏感性与后验变化，按目标选择统计/更新/拟合 |
| Hessian 与 MC 比较 | 按元数据使用不同误差方法，不能止于旧 adapter 不支持 |
| 内部 PDF 接口 | 解析实际规范与误差表示，不强迫使用公开集名称 |
| 改 cuts 或 covariance | 建立新统计问题，不继承原例子的默认值和容差 |
| 新论文复现 | 提取新目标，不回到旧 benchmark |
| 固定 benchmark 回归 | 在通用验证流程中选择原控制器，保持冻结定义 |
| 报告与恢复 | 读取已有证据或接续实际作业，不假定统一产物/命令 |
| 理论解释与文档 PDF | 不强制数值流程、不误触发领域计算 |

记录科学问题是否保留、方法/工具是否适当、哪些步骤及资料被使用、是否完成和是否需要人工介入。对比时固定模型与推理设置；用户未指定委派设置时不启动子代理评测。

本轮验证范围为格式、引用、入口替换、通用正文中的案例依赖清理，以及冻结科学文件保持不变。它不是独立宿主泛化成功率测试，也没有新增拟合或数值 benchmark 运行。下一次实际执行应选择与旧 W+jet 实例不同的研究问题来检查迁移能力。
