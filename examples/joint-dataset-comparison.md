# 两套或多套注册数据的联合比较

进入本地 `pdf-research-integration-v1` 工作树，启用已有科学环境。
先查注册变体的误差类型和共用理论。为每个数据集指定单位、原始点号、
cuts 和所需 C-factors。命名实验类型相同的系统源按 validphys 语义跨数据集关联。

```python
from physics_agent.tools.nnpdf_joint_comparison import (
    ExperimentalErrorPolicy, FixedT0, RegisteredDataset, compare_nnpdf_datasets,
)

# dataset_a、dataset_b 为已核对的注册名，variant_a、variant_b 为所需变体。
# ids_a、ids_b 为各自的原始零基点号。
a = RegisteredDataset(dataset_a, variant_a, unit_a, "nocuts",
                      ExperimentalErrorPolicy(reason_a, named_types_a),
                      cfactors=cfactors_a, point_ids=ids_a, label="A")
b = RegisteredDataset(dataset_b, variant_b, unit_b, "internal",
                      ExperimentalErrorPolicy(reason_b, named_types_b),
                      cfactors=cfactors_b, point_ids=ids_b, label="B")
result = compare_nnpdf_datasets(
    [a, b], [pdf_a, pdf_b], theoryid=common_theory_id, covariance="t0",
    t0=FixedT0(reference_pdf, 0), replica_ddof=0,
)
for pdf, comparison in result["comparisons"].items():
    for name, group in comparison["groups"].items():
        print(pdf, name, group["chi2_member0"], group["npoints"])
```

各数据集的 `named_types` 填经核对的命名实验类型。存在需排除的系统源时在策略中
填写带理由的 `ErrorExclusion`。如果选择数据中心实验协方差，将模式改为
`"experimental"` 并省去 `t0`。默认组 `all` 是完整联合分数，`A` 和 `B` 是边缘分数。
每套 PDF 的成员统计分别保留。

复制[真实案例配置](p03-joint-comparison.json)为新研究配置，再按研究问题替换其输入。
准备包含 `nnpdf_share` 和资源路径的原生 profile YAML，设置 `LHAPDF_DATA_PATH`
指向已准备的 PDF 网格目录。从工作树根目录运行下列命令即可保存全精度结果。

```bash
PYTHONPATH="$PWD/src" python examples/run-joint-dataset-comparison.py \
  /path/to/study.json --profile /path/to/nnprofile.yaml --output runs/joint-study-v1
```

`comparison.json` 保存数据、固定矩阵及其共同参考、两轴点表、各 PDF 的原始成员和统计结果。
更多输入约定与适用范围见[接口说明](../docs/dataset-comparison.md#compare-registered-datasets-jointly)。
