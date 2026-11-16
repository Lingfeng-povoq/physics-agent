# Physics Agent

A starting scaffold for a physics research agent.

这是一个尚未绑定具体物理方向的科研 agent 项目。目前只建立目录、Python 包和配置草案，方便后续选择方向并逐步实现。

**当前状态：骨架阶段。** 尚未实现科学计算、任务调度、LLM 接入或结果验证；配置示例也不是可直接执行的研究任务。

## 项目结构

| 路径 | 预留职责 |
| --- | --- |
| `src/physics_agent/tools/` | 科学软件与计算程序的接口 |
| `src/physics_agent/workflows/` | 研究阶段、依赖与任务推进 |
| `src/physics_agent/state/` | 运行状态、产物索引与执行记录 |
| `src/physics_agent/validation/` | 输入、数值、物理与结论检查 |
| `configs/` | 研究配置及其示例 |
| `skills/` | 面向 agent 的领域操作说明 |
| `docs/` | 架构、约定与后续设计决策 |
| `examples/` | 将来可人工核验的最小工作示例 |
| `tests/` | 将来的接口测试与物理基准 |

模块边界见 [架构说明](docs/architecture.md)，配置草案见 [配置说明](configs/README.md)。

## 安装骨架

需要 Python 3.11 或更新版本。建议在虚拟环境中安装：

```bash
python -m pip install -e .
python -c "import physics_agent; print(physics_agent.__version__)"
```

当前没有运行时第三方依赖，也没有可执行的科研命令。

## 后续填充顺序

1. 选定一个输入、输出和验收条件都明确的物理任务。
2. 整理该任务的物理约定与可信参考结果。
3. 接入一个可独立运行的计算程序。
4. 补充运行记录与必要验证，再添加对应 skill。
5. 根据使用需求接入 LLM、MCP 或宿主插件。

真实数据、运行产物和凭据应存放在被忽略的目录中。仓库目前未选择开源许可证，也未发布软件包。
