# PDF research skills

从研究者的物理问题出发。对已明确的单项操作，只打开匹配的 skill 和它指向的工具说明。需要选择方法或组织多项依赖时，从 `pdf-research-plan` 开始。目录只用于按需定位。

## 阶段入口

| Skill | 通用职责 | 入口 |
| --- | --- | --- |
| `pdf-research-plan` | 明确科学目标、拆解依赖、选择方法和执行路线 | [SKILL.md](../.agents/skills/pdf-research-plan/SKILL.md) |
| `pdf-prepare-inputs` | 准备 PDF、实验数据、协方差、理论与拟合资源 | [SKILL.md](../.agents/skills/pdf-prepare-inputs/SKILL.md) |
| `pdf-compute-predictions` | 计算分布、组合、矩、光度、结构函数或截面 | [SKILL.md](../.agents/skills/pdf-compute-predictions/SKILL.md) |
| `pdf-statistical-analysis` | 处理成员误差、数据比较、相关性与敏感性 | [SKILL.md](../.agents/skills/pdf-statistical-analysis/SKILL.md) |
| `pdf-fit-and-update` | 选择并执行 refit、reweighting 或适当的 profiling 方法 | [SKILL.md](../.agents/skills/pdf-fit-and-update/SKILL.md) |
| `pdf-validate-results` | 按研究声明选择数值、物理与文献复现检查 | [SKILL.md](../.agents/skills/pdf-validate-results/SKILL.md) |
| `pdf-report-results` | 从证据形成物理解释和所需报告 | [SKILL.md](../.agents/skills/pdf-report-results/SKILL.md) |
| `pdf-recover-run` | 诊断未完成工作，按实际机制接续或局部重算 | [SKILL.md](../.agents/skills/pdf-recover-run/SKILL.md) |
| `pdf-absorb-completed-case` | 完整案例通过科学验收后，自动提炼可复用的方法和验证经验，每个验收版本处理一次 | [SKILL.md](../.agents/skills/pdf-absorb-completed-case/SKILL.md) |

拟合或更新取决于用户的科学目标，恢复取决于实际运行状态。一个宿主可以按依赖组合所需步骤。

## 选择工具及参考

[安装版原生发现](../docs/native-execution.md)给出资源查找、图表扩展和最小输入。[27 项教程覆盖表](../docs/nnpdf-tutorial-coverage.md)记录路线的证据范围。失败或保存权重回放见[恢复入口](../docs/native-recovery.md)。

先在 [执行路线](references/execution.md#find-the-tool) 找匹配的项目工具。确认其物理、输入和统计约定。已有定义覆盖不足时，选用原生 NNPDF 或 LHAPDF provider，必要时扩展缺少的操作。入口涵盖[原生 PDF 分析与报告](../docs/native-pdf-analysis.md)、派生量和亮度、[误差表示转换](../docs/pdf-representation.md)、[PDF + alpha_s](../docs/pdf-alpha-s.md)、单数据集与联合比较、重加权、profiling、EKO 演化、原生拟合和 closure 统计。各接口的实测条件和限制见 [项目能力](../README.md#已实际运行的任务)。

- 对约定有疑问时查 [物理约定](references/physics-conventions.md)。
- 有跨步骤或跨会话依赖时使用 [研究记录](references/study-record.md)。
- 涉及实际 PDF 推断时查 [拟合与更新方法](references/inference-methods.md)。
- 执行指定案例时读对应的 [案例配置与合同](cases/README.md)。
- 区分工具验证与宿主评估时查 [验证层次](../docs/skills.md#验证层次)。

仓库根目录的 `.agents/skills/` 提供项目级入口。支持项目技能发现的宿主可匹配名称和描述，也可显式指定，例如：

```text
使用 $pdf-compute-predictions。按我给定的 PDG 系数和 x、Q 计算逐成员点值比，
保留分子、分母、比值及诊断。
```
