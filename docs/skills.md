# PDF skills：通用步骤与研究实例

## 新版入口

新版沿用八个通用技能名称。每个入口说明何时使用、匹配的工具、关键物理约定及交付证据。详细接口、通用物理和统计方法放在各自的工具文档或参考中，按当前问题读取。固定案例保留对应的 [案例参考](../skills/cases/README.md)、配置和冻结验收。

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

单项任务进入匹配的 skill。多项任务按物理依赖组合，概念问题可直接推导，报告可读取已有结果。先查 [执行路线](../skills/references/execution.md#find-the-tool) 找符合定义的工具，再按需使用匹配的原生 NNPDF／LHAPDF 方法或最小扩展。

保留 f/xf、Q/Q²、完整成员、数据点号和似然等科学约定。共享细节在 [物理约定](../skills/references/physics-conventions.md) 和 [推断方法](../skills/references/inference-methods.md)。2.1–2.3 已提供点值与有限区间矩比、pp 亮度和注册数据的固定实验协方差比较，其证据范围见 [项目能力](../README.md#已实际运行的任务)。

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
