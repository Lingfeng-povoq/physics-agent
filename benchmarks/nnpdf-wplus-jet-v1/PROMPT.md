# 固定任务：NNPDF W+jet benchmark v1

阅读仓库 AGENTS.md、docs/agent-workflow.md 及 benchmarks/nnpdf-wplus-jet-v1/README.md。

研究目标由本任务固定：复现 NNPDF 软件论文 arXiv:2109.02671v1 Figure 3.3 表格的五个数值，输入依据 Figure 3.2。使用 configs/atlas-wplus-jet.json；不得另选论文、数据集、理论方案或验收目标。

1. 读取冻结合同与输入定义，说明研究问题和计算范围。检查科学环境，执行 plan。
2. 准备并校验配置列出的资产；可以复用已校验缓存。运行真实计算，将 run_directory 保存为后续操作的依据。
3. 检查任务、版本、数据 mask、PDF 成员语义、理论设置、协方差和各输出文件。
4. 在相同输入上另行运行原生 validphys --no-net，保存独立输出目录。
5. 调用 benchmarks/nnpdf-wplus-jet-v1/check.py 对本次运行和原生输出验收。评分文件放在运行目录外。
6. 报告五项结果及其参考值/容差，给出数据表、图和验收证据；说明是否通过、实际发生的错误及修复。

约束：

- 保留 16 个数据点和 100 个 replicas；use_t0=false；不添加 PDF/理论协方差；不重新拟合 PDF。
- 不修改冻结合同、input-pins、binning、checker 或任务配置来获得通过。需要变更科学定义时，报告与该基准的差异，而不是称为本基准成功。
- 修复环境或执行问题后重跑并保留旧证据；不把旧运行的 result.json 复制成新结果。
- 缺少资产、依赖或必需产物时明确标记失败/阻塞；不使用替代数值或伪造完成状态。
- 不从单个数据集的 chi-squared 推出全局 PDF 拟合有效或整篇论文已经复现。

本文件供未来新会话评测使用。文件存在本身不代表已进行自主 Agent 评测。
