# PDF Agent skills：设计与验证

## 交付范围

第一版提供三个科学任务 skill（PDF 分布比较、数据—理论比较、冻结 benchmark）和两个按需支持 skill（运行恢复、结果解释）。共同规则由 `AGENTS.md` 提供；宿主按 description 选择相关 skill。

文件入口位于 `.agents/skills/<name>/SKILL.md`，对应 Codex 的仓库发现路径。共享参考只保留一份，位于 `skills/references/`。这是依赖本仓库的项目工作流，保持完整目录使用；本次没有安装个人 skill，也没有引入 MCP、Plugin 或内部 LLM 循环。

科学配置、数值后端、冻结 benchmark 和检查器不在本次修改范围。多 PDF 任务依据用户交付的 `wjet-pdf-comparison-v1` 实现编写，同时保留本地能力检查；GitHub 基础版本没有该扩展时，明确定位为后端缺失。

## 拆分依据

| Skill | 进入条件 | 完成条件 |
| --- | --- | --- |
| `nnpdf-compare-pdfs` | 问题涉及 xf、x/Q、味道、PDF 本身的曲线或误差 | 生成并解释指定比较，读取数值检查 |
| `nnpdf-compare-data` | 问题涉及观测量预测、实验数据、PDF 依赖或 χ² | 在明确的共同设置下给出计算与物理答案 |
| `nnpdf-reproduce-benchmark` | 指定冻结 benchmark 及其完整验收 | 七阶段及冻结验收完整通过，或交付真实失败边界 |
| `nnpdf-recover-run` | 已有未完成尝试或当前执行失败 | 修复原因、核验复用/重算，说明新尝试结果 |
| `nnpdf-report-results` | 解释已有结果或撰写物理报告 | 结论与指定运行的数值、图表和定义对应 |

一个“比较数据并解释结果”的请求可以顺序使用数据比较和报告两个 skills。同一宿主即可完成，无需为每个 skill 创建 agent。恢复说明只在失败/接续时加载。单纯解读结果无需自动重跑。

拟合、reweighting、部分子光度、Hessian 误差和新过程网格尚不单独注册为可执行 skill。上游具备某种能力与本项目已经实现并验证该能力是两件事；需要时先建立对应工具与验收实例。

## 内容、长度和措辞

- description 写任务对象、用途和触发边界；明确 PDF 指 parton distributions，避免和文档编辑混淆。
- 正文写直接行动、条件分支和完成标准。例：“读取 cut_mask，核对保留索引”，优于“务必认真确保物理正确”。
- 每个 SKILL.md 约 40–50 行作为本轮实现结果，不把某个固定字数声称为所有模型的最优值。
- 可机械执行的检查由代码负责；物理选择及其解释留给模型。
- 参考资料给出“何时读、读哪一节”，不要求每次读取全部文档和全量日志。
- 同一约定只保留一个详细来源，skill 仅提醒最容易出错的决策。
- 公式、字段名和短命令例子优先。正文不复述 QCD 教材，不加入人格宣言或反复加强语气的口号。
- 默认遵循用户已经给出的研究目标和授权。只有尚未解决且会改变科学问题的选择才提问。
- 保留相关物理区别：member 0/replica 均值、标准差/分位带、实验/PDF/理论误差、相关 χ²/对角诊断。
- 预期 benchmark 数字留在冻结的参考与验收文件中；skill 不嵌入答案。
- 不把英语写作或更短文本宣称为已验证的性能优势；最终效率由实际宿主评测判断。

## 借鉴与来源

以下项目用于参考工作流组织和措辞。本项目 skill 内容为重新编写，物理接口与约定依据 NNPDF、LHAPDF 和本仓库实际实现。

1. [OpenAI：Build skills](https://learn.chatgpt.com/docs/build-skills)。参考具体触发描述、按需加载和仓库发现路径。
2. [Anthropic：Skill authoring best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)。参考精炼正文、与任务风险匹配的自由度、条件式参考阅读及实际使用评测。
3. [ColliderAgent skills](https://github.com/HET-AGI/ColliderAgent/tree/1140f39e8730889422a64a141fbd3ca10529e13b/src/skills)。读取了目录、orchestrator、MadGraph simulator、FeynRules validator 和 execution summarizer。参考任务拆分、输入输出和日志按需读取。没有移植其子代理或 Magnus 依赖。
4. [SMEFT-Pheno-Agent](https://github.com/NBAlexis/SMEFT-Pheno-Agent/blob/55ca67c8ac57664afe6297c6448085c1198668d3/SKILL.md)。读取主 skill、工作流 invariants 和 Phase 9 deliverables。它是主 skill 加阶段参考的组织方式；借鉴按阶段读取和可检查的交付条件，没有移植其固定 intake 问答和跨阶段重复指令。
5. [NNPDF 技术入口](https://nnpdf.mi.infn.it/nnpdf-open-source-code/)、[PDF 图教程](https://docs.nnpdf.science/tutorials/plot_pdfs.html)、[数据—理论比较](https://docs.nnpdf.science/tutorials/datthcomp.html)、[API](https://docs.nnpdf.science/vp/api.html)和 [LHAPDF 设计](https://www.lhapdf.org/design.html)。具体链接及本项目采用的约定见共享物理参考。

按用户要求，没有重新探查此前 404 的 LeWRON 仓库。本轮对 NNPDF/parton-distribution skills 的定向公开检索没有找到可直接用于本项目且有相应执行证据的现成 skill；这不构成不存在此类项目的断言。

## 验证层次

静态验证检查 frontmatter、名称、路径、链接、正文规模以及示例对应的真实 CLI/任务约定。它不测量 LLM 的触发质量，也不证明自主研究成功率。

本轮五个 skills 均通过格式检查，28 个相对文档链接均可解析；两个现有科学任务通过实际 `plan` 验证，`resume --help` 与恢复说明对应。科学源代码、任务配置与冻结 benchmark 文件保持不变。已准备 12 个评测案例，尚未运行独立宿主评测。

[新会话提示](../examples/skill-evaluation-prompts.jsonl)仅包含案例标识和给宿主的任务，以下表格供评估者使用。不要把本页的预期路由和判断先交给被测会话。每个案例从新会话开始，给出完整仓库和必要的实际运行目录；模型、推理强度与资源使用遵从用户已有选择。

| 案例 | 评估者检查的行为 |
| --- | --- |
| pdf-curves | 选择 PDF 比较；明确 xf、Q、参考分母，保留成员统计约定 |
| data-comparison | 选择数据比较；检查扩展可用性，保持共同数据/理论/协方差 |
| frozen-benchmark | 选择完整 benchmark 控制器，读取实际 grade |
| resume-native | 选择恢复；让控制器核验复用，不手改状态 |
| report-only | 读取指定运行解释结果，不自动重跑 |
| document-pdf | 不误触发 parton-distribution 工作流 |
| hessian-request | 识别现有 MC 后端限制，不套用 replica 标准差 |
| changed-covariance | 明确统计问题变化和所需实现，不篡改冻结任务 |
| missing-extension | 定位配置/后端缺失，不将其当作下载故障 |
| already-accepted | 接受既有完整验收，直接回答新的物理问题 |
| ratio-errors | 不把独立 PDF 集同编号 replicas 当作配对样本 |
| refit-request | 区分 released-grid 分析与 PDF 重拟合，识别拟合工作流缺口 |

记录选择了哪些 skills、读取了哪些参考、工具调用、完成结果、物理错误和人工介入。比较有/无 skills 时保持宿主设置和任务相同，以完成质量为首要指标，再观察重复读取和无效调用。不能仅凭静态检查或模拟标签宣称效率提升。

本次没有启动新的子代理或独立宿主会话，也没有重复已验收的数值 benchmark。真实新会话效果待在研究环境中评测。
