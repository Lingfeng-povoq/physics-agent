# PDF 研究案例

按研究问题选择案例，打开对应配置和验证说明。复现时保留该案例的数据、理论、成员与统计约定。开展新研究时，按[物理约定](../docs/references/physics-conventions.md)重新确定输入与验收目标。通用方法见[技能索引](../docs/skills.md)与[工具说明](../docs/references/execution.md#find-the-tool)。

## 拟合与验证

| 研究问题 | 案例和配置 | 方法与验收 |
| --- | --- | --- |
| 如何核对独立全球拟合的 χ²、筛选与成员来源？ | [nn40-local50 档案重放](nn40-local50/) | [中心、相关性与交付核查](../docs/references/global-fit-checks.md) |
| 如何用真实 HERA 数据拟合，并在更新 t₀ 后比较两轮结果？ | [拟合控制器](../docs/fit-study.md) · [实测](fit-iteration-dis/VALIDATION.md) · [首轮 runcard](fit-iteration-dis/round1.yml) · [研究设置](fit-iteration-dis/study.json) | [训练、迭代与共同评价](../docs/pdf-fit-iteration.md) |
| 无噪声时能否恢复生成模型的可观测量？ | [HERA Level-0](level0-hera/) | [原生拟合与网格回读](../docs/pdf-fitting.md#level-0-evidence) |
| 如何分辨训练波动与伪数据抽样的影响？ | [HERA Level-1 和 Level-2](closure-hera/) | [偏差、方差与单次伪实验的限制](../docs/pdf-closure.md) |
| 低估部分相关系统误差会怎样影响拟合？ | [双通道 HERA 对照](inconsistent-closure/) | [配对拟合与协方差复核](../docs/pdf-inconsistent-closure.md) |
| 如何选择超参数并检查过拟合？ | [DIS 扫描](hyperopt-dis/) | [原生扫描与验证](../docs/pdf-hyperopt.md) |
| 理论协方差如何影响训练和抽样？ | [SLAC 对照](theory-covariance/) | [外部矩阵与共同评价](../docs/pdf-theory-covariance.md) |
| 如何引入光子，或拟合极化分布？ | [QED](qed-fitting/) · [极化 DIS](polarized-fitting/) | [LUX 迭代](../docs/pdf-qed-fitting.md) · [极化拟合](../docs/pdf-polarized-fitting.md) |

## 使用已有 PDF

- [原始实验数据接入](data-ingestion/)和[多数据集联合比较](joint-dataset-comparison.md)说明如何对齐原始点号、FK 表和跨数据集相关性。
- [Future Test](future-test/) 和 [PreHera / PreLHC 光度研究](prehera-prelhc/README.md)使用已发布的拟合成员，检验预测与误差传播。
- [原生分析](native-analysis/)与[数据分组](native-grouping/)展示 validphys 报告、表格和图形。
- [PDF 表示转换](pdf-representation/)、[PDF 与 αₛ](pdf-alpha-s/)和[光子矩](../configs/photon-moments-v1.json)分别展示成员转换、复合误差和积分。矩任务使用[单独的命令和配置格式](../docs/pdf-moments.md)。

## 注册任务与复现

### 已发布的 PDF 曲线

[`pdf_compare` 配置](../configs/nnpdf40-vs31.json)比较两套 MC PDF 的单味道 xf。中心取成员 0，replica 的总体标准差用 `ddof=0`，分位数另存。归一化曲线固定第一套 PDF 为分母，误差带只传播分子的不确定性。

查阅 `pdf_values.csv`、`pdf_inputs.json`、比值与误差图，以及 LHAPDF 和 validphys 的数值检查。该例没有逐点文献目标，保留 `reference_validation: not_assessed`。运行命令与实测范围见[复现记录](../docs/reproduction.md)。

### ATLAS W+jet

[`dataset_chi2` 配置](../configs/atlas-wplus-jet.json)使用 `ATLAS_WJ_8TEV_WP-PT` 的 legacy 数据、全部 16 个分箱、theory 200 和 QCD 修正。中心预测取成员 0，另取 100 个 replica 计算总体标准差。该例采用实验协方差，`use_t0=false`，不加 PDF 或理论协方差。

普通计算输出数据与理论表、逐成员 χ²、协方差、预测数组和原生 runcard。需要复现[冻结基准](../benchmarks/nnpdf-wplus-jet-v1/README.md)时，从仓库根目录执行完整流程。

```bash
physics-agent benchmark nnpdf-wplus-jet-v1 --repository-root . --assets-dir data --runs-dir runs
```

已备齐缓存时可加 `--offline`。按[工作流说明](../docs/benchmark-workflow.md)核对七个阶段、原生运行产物、`workflow.json`、`grade.json` 和报告。单独执行 `run` 只覆盖其中的计算。中断后可用 `physics-agent resume <workflow-directory> --repository-root . --offline` [接续已验证的阶段](../docs/resumable-workflow.md)，保留原目录供核验。

### 历史的多 PDF 扩展

WSL 分支 `wjet-pdf-comparison-v1` 曾提供 `dataset_compare`，当前分支没有注册该后端。在其他工作树复用前，检查 `configs/nnpdf-wplus-jet-pdf-comparison-v1.json`、`src/physics_agent/tools/dataset_compare.py` 和任务校验器。当前分支的相关接口见[数据集比较](../docs/dataset-comparison.md)。

原扩展在相同的 W+jet 数据、理论和协方差下比较 2–4 套 MC PDF。每套使用成员 0 与 100 个 replica，展示未平移预测和实验对角误差。查看 `chi2_summary.csv`、`data_theory.csv`、`pdf_ratio.csv` 和 `result.json` 中每套 PDF 的数组及检查路径。内部原生对照与计算共用 validphys 卷积，只能检验这一实现范围内的一致性。

## 记录新案例

把具体的研究问题、配置、运行方式、结果、验收依据和适用限制保存在相应案例目录或已有的专题文档中。新增案例时，在本页链接到它的配置和说明。共享的物理方法放在[参考文档](../docs/references/)，完整验收后的总结流程见[项目技能](../.agents/skills/pdf-absorb-completed-case/SKILL.md)。

运行日志、网格、数组及其他大型产物保留在各自的运行目录。提交可共享的配置、脚本和验证摘要，避免将私有输入或常规运行输出加入仓库。
