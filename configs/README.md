# 任务配置

可执行 schema version 1 配置：

- `nnpdf40-vs31.json`：公开 MC PDF 的分布与误差比较，文献逐点验收未设置。
- `atlas-wplus-jet.json`：NNPDF 软件论文图 3.3 的五项 χ² 数值基准。

先运行 `physics-agent plan <task.json>` 检查输入。物理设置、软件版本、资产 SHA256、线程与时间上限、参考值和容差均在任务中明确。`prepare` 获取资产，`run` 使用本地缓存计算并生成原生 validphys YAML runcard。

`study.example.json` 保留早期架构设计，是**不可执行的长期任务草案**，不通过当前 CLI 的 schema 校验。不能把该草案或其中未实现的能力当成可运行科研流程。
