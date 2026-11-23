# PDF Agent skills

五个项目内 skills 已写入 [`.agents/skills/`](../.agents/skills)，供 Codex 按任务发现；其他宿主也可以直接读取相应 `SKILL.md`。共享的物理约定和命令说明在本目录的 `references/` 中。

| Skill | 适用任务 | 入口 |
| --- | --- | --- |
| `nnpdf-compare-pdfs` | 已发布 PDF 的味道分布、中心比值和不确定性比较 | [SKILL.md](../.agents/skills/nnpdf-compare-pdfs/SKILL.md) |
| `nnpdf-compare-data` | 实验数据与理论预测、PDF 依赖和 χ² 比较 | [SKILL.md](../.agents/skills/nnpdf-compare-data/SKILL.md) |
| `nnpdf-reproduce-benchmark` | 冻结 W+jet benchmark 的完整数值复现 | [SKILL.md](../.agents/skills/nnpdf-reproduce-benchmark/SKILL.md) |
| `nnpdf-recover-run` | 未完成运行的诊断和受支持的阶段接续 | [SKILL.md](../.agents/skills/nnpdf-recover-run/SKILL.md) |
| `nnpdf-report-results` | 从已有产物解释物理结果、撰写报告 | [SKILL.md](../.agents/skills/nnpdf-report-results/SKILL.md) |

## 使用方式

在完整项目目录中启动宿主。Codex 可以按 description 匹配，也可以在提示中显式指定，例如：

```text
使用 $nnpdf-compare-data，按仓库已有能力比较 NNPDF3.1 和 NNPDF4.0
对 ATLAS W+jet 的预测，保持任务约定，给出图表和中文物理解释。
```

多 PDF 扩展仅在相应后端和配置已经存在的工作副本中执行。Skill 会检查本地能力；它不会因被加载而自动安装后端或科学环境。

这些是随项目交付的操作规程，引用本仓库的代码、配置和共享资料，使用时保留完整仓库。它们没有被安装为当前 ChatGPT 账号的个人 skills。MCP、Plugin 和 hooks 仍未部署。

## 按需阅读

- [物理约定](references/physics-conventions.md)：PDF 值、成员统计、数据与理论、相关误差。
- [执行接口](references/execution.md)：本地能力、命令、产物入口和失败处理。
- [设计、来源与验证说明](../docs/skills.md)：任务拆分、写作原则和新宿主评测办法。

计算和强制检查继续由 `src/` 与 NNPDF 执行。`AGENTS.md` 保存项目共同规则；每个 skill 只组织本类任务需要的操作。优先读取结果摘要及相关数据，出现问题后再查看对应日志。
