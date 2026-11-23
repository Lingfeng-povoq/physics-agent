# PDF research skills

这些 skills 按可复用的研究步骤组织。宿主先理解物理问题并分解依赖，再调用相关步骤；具体过程、数据集和 benchmark 是传入的研究实例。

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

不要求每个问题经过全部步骤。拟合/更新只在问题需要时加入；恢复只在未完成运行时加入。一个宿主可以顺序组合这些 skills，无需每个 skill 对应一个 agent。

## 通用方法与当前实现

命名和正文不绑定实验、过程、PDF 家族、固定理论 ID 或某个 benchmark。NNPDF 是技术实现的首选来源，其他兼容或内部来源可以通过适当接口进入相同步骤。

实际计算按需选择已有项目后端、NNPDF/LHAPDF 原生 API/runcard，或需要开发的工具。方法说明不表示每条执行路线都已在本项目运行验证；当前实现范围由代码和科学记录说明。

[现有案例](cases/README.md)保存具体示例的配置、命令和约定。仅在请求对应案例时读取。一个新问题缺少已有案例配置时，继续选择原生方法或开发相应能力。

## 使用与按需参考

入口位于 `.agents/skills/`，随完整仓库使用。可以让宿主自动匹配，也可显式请求，例如：

```text
使用 $pdf-research-plan。研究我给定的新数据对 gluon PDF 的约束，
先确定需要的是敏感性分析、reweighting 还是 refit，再组织必要步骤。
以 NNPDF 为技术基础，按现有授权继续完成可执行工作。
```

- [研究记录](references/study-record.md)：多阶段任务的输入、依赖、输出、完成条件。
- [物理约定](references/physics-conventions.md)：分布、误差、观测量与统计模型。
- [执行路线](references/execution.md)：项目适配器、原生工具、新实现和恢复。
- [拟合与更新方法](references/inference-methods.md)：按所选推断方法读取。
- [设计与评测](../docs/skills.md)：本次纠正、参考项目与跨案例评测设计。

这些是项目工作流，不是已安装到当前 ChatGPT 账号的个人 skills。数值计算继续由科学代码执行。
