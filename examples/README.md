# 可复现示例

直接使用 `configs/nnpdf40-vs31.json` 和 `configs/atlas-wplus-jet.json`。输入、运行命令、真实结果与复现范围见仓库首页及 `docs/reproduction.md`。

固定协方差研究可从 [多数据集联合比较示例](joint-dataset-comparison.md) 开始。

生成的 CSV、PNG/SVG、NumPy 数组、原生 runcard、日志与 manifest 保存在每次独立的 `runs/` 目录；大型输入与通常的运行输出不提交到 Git。论文基准参考数值已写入任务配置，首次实际验收数值记录在复现文档中。
