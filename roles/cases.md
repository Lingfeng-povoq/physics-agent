# 两个可复算的研究问题

使用 Python 3.12、支持文件锁的本地 Linux 目录及 `python -m pip install '.[replay]'`。将 `INPUT` 设为本地档案目录。输入 ZIP 由研究者保存，仓库只包含读取、计算和核查方法。测试中的小型合成数据无需下载档案。

## 全球拟合的分过程加权能代表完整 χ² 吗？

```bash
physics-agent roles statistics
for mode in self process
do
  physics-agent review prepare nn40-local50 --study "runs/review/$mode" --id global \
    --archive "$INPUT/pdf-agent-phase2-global-fit-v1.zip" \
    --supplement "$INPUT/pdf-agent-phase2-supplement-v1.zip"
  physics-agent review run "runs/review/$mode/global" --mode "$mode" --attempt try1
  physics-agent status "runs/review/$mode/global"
done
```

两个目录模拟两次独立的使用方式。相同的任务、输入和最低要求应有相同请求摘要。`self` 在协调者进程中计算。`process` 在新 Python 进程中执行同一个复核工具。两者都使用共享工作区，均无盲审资格。独立性来自相对于主分析的另一种数值方法。新进程仅提供技术复算。

[主分析](../examples/nn40-local50/)核查两份档案、成员、预测列、协方差与点序，使用白化与线性求解。复核包只保留逐实验块的点键、过程键、未扰动数据 D、原生成员预测均值 T 和两份协方差。复核程序将矩阵按标准差归一化，在相关矩阵本征基下计算二次型，另解各过程主子矩阵和跨过程项置零的完整矩阵。每种处方独立计算分子，最后除以 4,618 个保留点。

| 本次实测 | 完整 χ²/点 | 按点数加权 | 置零对照 |
| --- | ---: | ---: | ---: |
| 实验协方差 | 1.160139064 | 1.140656661 | 1.140656661 |
| 固定 t₀ 协方差 | 1.233039109 | 1.210874051 | 1.210874051 |

两种模式分别核对 138 项。实验协方差下，完整 χ² 减去分过程 χ² 之和为 +89.9697。ATLAS 贡献 +66.9804，NUCLEAR 贡献 −3.7639。跨过程相关性会改变残差在不同方向的权重，修正可正可负。仅采纳这一结论，前提是采用档案中的实验块独立性和共同点序。此次计算未独立重建相关源、演化或卷积。

```bash
physics-agent review decide runs/review/process/global --by coordinator \
  --disposition adopt --reason '在既定实验块和点序下，分过程结果与置零对照吻合，保留完整协方差计算全局值。'
```

## HERA 网格与直接网络预测有多大差别？

```bash
physics-agent roles evolution
for mode in self process
do
  physics-agent review prepare hera318-readback --study "runs/review/$mode" --id hera \
    --archive "$INPUT/PDF_Agent_M3_HERA318_v1.zip"
  physics-agent review run "runs/review/$mode/hera" --mode "$mode" --attempt try1
  physics-agent status "runs/review/$mode/hera"
done
```

[原始诊断](../examples/fit-iteration-dis/VALIDATION.md)记录两轮各 6 个候选。按每轮 536 点、原候选轴、发布成员映射和本轮拟合协方差复算。令直接网络和演化网格预测分别为 N、G。逐点检查 $|G-N|>3\times 10^{-6}(1+|N|)$。用一个双线性型独立求得分数变化

$$
\frac{\Delta\chi^2}{n}=\frac{(G-N)^\mathsf{T} C_{\rm fit}^{-1}(G+N-2D)}{n}.
$$

两种模式分别核对 84 项，其中包含 24 个带数据集与点 ID 的有符号差。首轮候选 5 对应发布误差成员 4，最大绝对差为 1.03267637 × 10⁻⁵，χ²/点变化为 −2.01472186 × 10⁻⁵。第二轮无超差点。记录值 `published_error_member_or_zero=0` 表示该候选未被发布，与中心成员无关。

```bash
physics-agent review decide runs/review/process/hera --by coordinator \
  --disposition hold --reason '首轮 24 个点超过原始容差。确认分数变化，保留插值问题待查。'
```

复算与档案一致也可以保留意见。`review_satisfied` 只表示本次交接达到证据和复核要求。裁决单列，保留原拟合的 `review_required`。未重训、换成员、放宽容差或重新计算演化算子。

## 测试

```bash
python -m pip install '.[test,replay]'
python -m pytest -q tests/test_handoff.py tests/test_review.py
PDF_AGENT_NN40_ARCHIVES="$INPUT" \
PDF_AGENT_HERA318_ARCHIVE="$INPUT/PDF_Agent_M3_HERA318_v1.zip" \
python -m pytest -q tests/test_review.py -k real_two_modes
```

第一条测试命令在未设置档案变量时跳过两个真实数据用例。测试覆盖并发去重、角色不可用、取消与重试、共享目录与错误独立性声明、错误数值、过期意见和人工裁决。外部审查者身份与隔离在协议测试中用模拟回执验证，两个实测案例均未启动外部科研代理。
