# PDF Agent

A scaffold for a parton distribution function research agent.

本项目面向 **PDF（parton distribution functions，部分子分布函数）研究**。当前技术参考为 [NNPDF 开源代码](https://nnpdf.mi.infn.it/nnpdf-open-source-code/)及其[技术文档](https://docs.nnpdf.science/index.html)，并为以后接入课题组内部 PDF、分析工具或拟合程序预留接口。

**当前状态：骨架阶段。** 已确定研究方向；首个具体任务、运行环境和模型宿主仍待确定。尚未接入 LHAPDF、validphys、n3fit 或内部软件，未实现科学计算、任务执行或结果验证。配置示例是字段草案，不是可运行的 NNPDF runcard。

## 架构重点

- 将 PDF 来源、分析后端和拟合后端分开，避免把某套 PDF 与某套拟合程序绑定。
- 优先复用 NNPDF 已有的 Python API、命令行和 YAML runcard；Agent 负责组织任务、保存证据与解释经过验证的结果。
- 组内 PDF 若采用 LHAPDF 格式，可接入相同的 PDF 数据接口；其他格式按实际接口增加适配器。
- PDF 网格、完整拟合资产和内部技术资料是不同种类的输入，分别登记其格式、版本、约定和可用范围。

具体边界、可选能力及参考来源见 [架构说明](docs/architecture.md)。

## 项目结构

| 路径 | 预留职责 |
| --- | --- |
| `src/physics_agent/tools/` | PDF 数据接口、分析和拟合后端适配 |
| `src/physics_agent/workflows/` | 研究步骤、依赖与任务推进 |
| `src/physics_agent/state/` | 运行状态、产物索引、版本与执行记录 |
| `src/physics_agent/validation/` | 输入约定、数值和物理检查 |
| `configs/` | 研究任务配置草案与原生 runcard 引用 |
| `skills/` | 将来面向 Agent 的 PDF 领域操作说明 |
| `docs/` | 架构、物理约定和参考资料 |
| `examples/` | 将来可人工核验的最小工作示例 |
| `tests/` | 将来的接口测试和科学基准 |

仓库名 `physics-agent` 和包名 `physics_agent` 沿用初始骨架；配置说明见 [configs/README.md](configs/README.md)。

## 安装骨架

需要 Python 3.11 或更新版本。建议在虚拟环境中安装：

```bash
python -m pip install -e .
python -c "import physics_agent; print(physics_agent.__version__)"
```

当前没有运行时第三方依赖，也没有可执行的科研命令。

## 建议的实现顺序

1. 明确一个有固定输入、输出和参考答案的 PDF 分析任务。
2. 登记公开 PDF 集、物理约定与可信基准。
3. 接入 LHAPDF 或 validphys，完成一个可复现的小型分析。
4. 加入运行记录、必要验证与对应 skill。
5. 按研究需要扩展数据与理论比较、拟合任务及内部后端，再决定 MCP 或插件的交付方式。

这是候选实现顺序，尚未将“使用已有 PDF”“诊断已有拟合”或“重新拟合”中的任一项选为首个任务。

组内数据、网格和结果优先保存在受控的本地或组内存储，仓库记录可共享的接口说明与引用。仓库目前未选择开源许可证，也未发布软件包。
