# PDF Agent 技能索引

项目技能集中在 [`.agents/skills/`](../.agents/skills/)。单项任务直接选用对应的技能。涉及方法选择或多步计算时，从 `pdf-research-plan` 开始，按研究问题组合步骤。复现指定研究时，先查[案例索引](../examples/README.md)。

## 组成与边界

| 研究需求 | 技能入口 | 预期结果 |
| --- | --- | --- |
| 确定科学目标、方法与步骤 | [`pdf-research-plan`](../.agents/skills/pdf-research-plan/SKILL.md) | 物理定义、计算依赖和验收目标 |
| 准备 PDF、实验数据、理论与拟合资源 | [`pdf-prepare-inputs`](../.agents/skills/pdf-prepare-inputs/SKILL.md) | 输入版本、数据点与成员映射、可用资源 |
| 计算分布、截面、矩或部分子光度 | [`pdf-compute-predictions`](../.agents/skills/pdf-compute-predictions/SKILL.md) | 中心和逐成员预测、单位及运动学范围 |
| 分析误差、相关性和数据相容性 | [`pdf-statistical-analysis`](../.agents/skills/pdf-statistical-analysis/SKILL.md) | 统计量、协方差和适用假设 |
| 重新拟合、重加权或做 Hessian profiling | [`pdf-fit-and-update`](../.agents/skills/pdf-fit-and-update/SKILL.md) | 拟合或更新结果、选择依据和诊断 |
| 检查数值、物理结论或文献复现 | [`pdf-validate-results`](../.agents/skills/pdf-validate-results/SKILL.md) | 每项结论的证据和限制 |
| 解释结果并形成报告 | [`pdf-report-results`](../.agents/skills/pdf-report-results/SKILL.md) | 物理解释、图表与复现信息 |
| 接续中断的任务 | [`pdf-recover-run`](../.agents/skills/pdf-recover-run/SKILL.md) | 故障原因、可复用结果和重算范围 |
| 总结已经验收的完整案例 | [`pdf-absorb-completed-case`](../.agents/skills/pdf-absorb-completed-case/SKILL.md) | 可复用的方法、验证经验和案例记录 |

完整案例通过科学验收后，自动执行一次案例总结。按案例及验收版本核对[研究记录](references/study-record.md)，避免重复处理。中间阶段随所属案例一起总结。

支持项目技能发现的宿主可以根据名称和描述选择技能，也可以显式指定。下例只需要计算已有 PDF 的预测。

> 使用 `$pdf-compute-predictions`，用已缓存的 NNPDF3.1 NNLO 计算指定 x、Q 处的奇异海比值。按给定的 PDG 系数构造分子与分母，保留逐成员结果和分母诊断。

## 按需查阅

- [工具与执行路线](references/execution.md#find-the-tool)列出可调用的接口和已验证范围。查找安装版本提供的功能时，参见[原生执行](native-execution.md)、[教程覆盖表](nnpdf-tutorial-coverage.md)和[恢复方法](native-recovery.md)。
- [物理约定](references/physics-conventions.md)说明 f 与 xf、Q 与 Q²、味道、成员、数据点顺序及协方差的含义。
- [推断方法](references/inference-methods.md)说明拟合、重加权与 profiling 各自需要的输入及假设。
- [研究记录](references/study-record.md)用于跨步骤或跨会话保存研究问题、输入、结果与验收证据。

[研究工作流](agent-workflow.md)说明如何组织这些步骤。[项目能力](../README.md#已实际运行的任务)列出已完成的计算与验证范围。

## 参考项目

- ColliderAgent 将可复用的建模、事件生成、分析和后处理技能接到独立领域工具。用户提供过程与参数，已有输入可沿依赖跳过已完成的环节。[论文](https://arxiv.org/abs/2603.14553) · [源码](https://github.com/HET-AGI/ColliderAgent/tree/1140f39e8730889422a64a141fbd3ca10529e13b)
- SMEFT-Pheno-Agent 以用户给定的过程、模型和运行设置组织阶段，阶段清单记录生成的配置、产物和决策。[论文](https://arxiv.org/abs/2607.22331) · [源码](https://github.com/NBAlexis/SMEFT-Pheno-Agent/tree/55ca67c8ac57664afe6297c6448085c1198668d3)
- LQCDMaster 通过领域技能组织 PyQUDA 格点 QCD 工作流，保存测量脚本、提交材料、日志与数值结果。[论文](https://arxiv.org/abs/2607.15001) · [源码](https://github.com/sjtu-sai-agents/LQCD_Master/tree/32ad34ec019ed63f44563d63a56f7f1e3c4523ac)

本项目参考它们的可复用操作、明确输入依赖和可检查产物。

NNPDF 本身也通过 [validphys/reportengine](https://docs.nnpdf.science/vp/index.html)用资源与 actions 组合计算依赖。原生技术支持优先使用 [NNPDF 文档](https://docs.nnpdf.science/index.html)、安装版本的源码与对应方法文献。

## 验证层次

- 静态检查核对 YAML 元数据、文件及锚点，并核对 Codex 从仓库根目录生成的提示中是否含有项目技能的名称和描述。
- 调用烟雾测试显式选择入口，用少量真实输入确认工具可运行。工具的科学接受范围仍以对应的真实验证记录为准。
- 独立宿主验证需要新会话，观察宿主如何在仅给出科学任务时发现入口、读取必要材料、选择匹配工具、完成检查并解释限制。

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

2.4 覆盖静态发现与显式调用。技能是否被自动选中、阅读负担是否实际下降，以及遇到陌生定义时能否自主转向匹配的原生方法，仍需独立新会话验证。
