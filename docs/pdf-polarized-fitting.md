# 原生极化 PDF 拟合

本入口用 NNPDF 4.1.6 的原生数据、n3fit、时空极化 EKO、postfit 和 LHAPDF。示例在 `examples/polarized-fitting/`，可从独立的新 runcard 换用兼容的极化实验和参考 PDF。数据、种子、网络、后选择和验收范围由示例配置给出。此入口以一个紧凑的 DIS NLO QCD 拟合作为验证。

## 输入与极化路由

- 用极化理论卡与匹配的已发布 FK。读取各操作数的 `convolution_types`、靶、点号、插值节点及修正。示例的 HERMES 是质子和氘核的 $g_1$，使用已发布的 NRM。HERMES 氘核在 FK 中用等标量的质子–中子平均。E155 使用质子和中子的 $g_1/F_1$，包括实际的独立分母 FK。核效应与归一化约定由原始数据和已发布的理论输入决定。
- 显式设置 `datacuts.t0pdfset`、`datacuts.unpolarized_bc` 和 `positivity_bound.unpolarized_bc`。在 Python 中给极化 t0、恢复后的 N3PDF、发布 PDF 和公开比较 PDF 调用 `register_boundary`，再交给 validphys。对于 `RATIO`，每个极化分子成员使用同一个未移位的非极化 member 0 分母。需要另设理论协方差时，应验证它自己的边界参数和点轴。
- 对 `POLARIZED_EVOL_CMP` 用 6 个输出和 `fitting.sum_rules: TSR`。保留带符号的实验数据、伪数据和 PDF。使用 native FK 的完整操作及其点序，局部检查包含 `SUBTRACT_ABS` 与 `SUBTRACT_ABSPAIR`。训练版 positivity 的 unpolarized tensor 在 FK 基底取 member 0 加 `n_std` 倍误差成员的总体标准差，随后才与 FK 收缩。
- $x\Delta f$ 是 LHAPDF 返回值。T3 和 T8 的归一化使用第一矩。独立积分可以令 $y=\log x$，在 $y$ 上直接积分 $x\Delta f$。报告原生有限网格、截断区间和尾部敏感度。低 x 的单态和胶子外推仍受预处理和约束选择影响。

## 执行和恢复

原生训练成员 ID 与发布的 LHAPDF member ID 分开。示例脚本 `fit_stage.py` 通过 `NativeFit` 运行原生阶段并保留每个阶段的日志。训练记录实际的伪数据抽样、矩阵、掩码、非极化边界 tensor 和 TSR 归一化目标。

4.1.6 的训练模型在保存时调用拆分模型生成器，该生成器将种子设为 0。4.7b 的真实 n3fit 记录显示，训练和拆分后的 TSR 目标确实不同。 `restore.py` 使用原生单成员模型结构、原 HDF5 权重以及原训练种子，重建供演化的 exportgrid，同时保留原始导出。脚本先使用种子 0 回读原始导出，随后验证校正导出的训练目标，并重算依赖导出的 arclength 与 integrability 元数据。后选择使用重建后的网格和元数据以及原生训练的其他记录。

4.8 的[单成员回放](native-recovery.md#极化-tsr-的适用入口)在新进程从既有资产校验修复、导出元数据和实际 FK 预测。

`NativeFit.evolve(replicas, operator=archive, polarized=True)` 检查算符卡并以
`evolven3fit --no-net evolve FIT_DIR --load ARCHIVE` 调用安装版命令。 `--use_polarized` 是生产算符时的参数。应用已发布算符时应核对 QCD 阶数、QED、时空标志、初始尺度、阈值、质量、alpha_s、x 与味道轴和算符的来源。示例将原生演化与独立的全味道张量收缩对照，再读回 LHAPDF 节点，并通过本轮 FK 检查离节点预测。此对照共用已发布的硬过程输入。

发布网格需要保留符号和正确的中心、误差成员编号。对固定非极化分母的 DIS 比值可用接受成员的预测逐点验证中心的线性关系。比较 `vp-comparefits --use_polarized` 时使用真实且完整的 fit 目录。只有一份 fit 时，可明确作模板自比较，另读取公开网格作独立可观测量对照。

4.7b 的原生模板在相关自旋矩椭圆和逐数据集的旧式分箱标签处报错。示例的 `native_report.py` 使用同一个 CompareFitApp 和极化模板，关闭这两个动作并保留说明。证据中有独立的实验比较图和截断第一矩图。原生模板的失败日志留在证据包。

## 复现入口

使用已安装的 4.1.6 科学环境。准备清单中的公开 PDF、理论归档和 EKO。 `NNPDF_PROFILE_PATH` 指向本次数据目录， `LHAPDF_DATA_PATH` 包含参考集合。配置单数值线程、 `KERAS_BACKEND=tensorflow` 与 CPU。下列脚本的第三个参数是证据提供的有界 worker 监控器。

```bash
stage=examples/polarized-fitting
python "$stage/fit_stage.py" "$raw" "$stage/study.json" "$monitor" prepare "$stage/dis-nlo.yml"
for i in 1 2 3 4; do
  python "$stage/fit_stage.py" "$raw" "$stage/study.json" "$monitor" train "$i"
done
python "$stage/restore.py" "$stage/study.json" "$aligned" "$raw" "$raw" "$raw" "$raw"
python "$stage/fit_stage.py" "$aligned" "$stage/study.json" "$monitor" evolve "$operator"
python "$stage/fit_stage.py" "$aligned" "$stage/study.json" "$monitor" postfit
python "$stage/analyse.py" "$aligned" "$stage/study.json" "$analysis"
python "$stage/publication.py" "$aligned" "$stage/study.json" "$operator" "$analysis" "$publication"
python "$stage/verify_arrays.py" "$analysis" "$publication" "$stage/study.json"
python "$stage/figures.py" "$analysis" "$publication" "$figures"
```

留存原生权重、TSR、后选择和恢复审计。通过解包后的 `analyse.py` 可验证恢复权重所需的配置及实际输入，无需重新训练。少量 DIS 点和几个成员支持实现与流程诊断。全局 PDF 误差、独立的轴矢荷测量及质子自旋分解需要另行研究。

[NNPDF 极化教程](https://docs.nnpdf.science/tutorials/polarized_fits.html) · [4.1.6 示例](https://github.com/NNPDF/nnpdf/blob/4.1.6/n3fit/runcards/examples/nnpdfpol20_dis_nlo.yml) · [NNPDFpol2.0](https://arxiv.org/abs/2503.11814)
