# PDF 与 alpha_s 复合误差

用发布的普通 MC PDF 作基准，追加同系列、同阶且只改变 \(\alpha_s(M_Z)\) 设置的两个公开变体的 member 0。当前入口处理原生 `replicas+as`，追加顺序为低值、高值。它适用于表格型 `AlphaS_Type: ipol` 且原生写出器所继承的设置在输入间相同的情况。[NNPDF bundle 教程](https://docs.nnpdf.science/tutorials/bundle-pdfs.html)

## 生成并回读

在已配备 NNPDF 4.1.6 和 LHAPDF 6.5.6 的工作树根目录运行。源目录包含三套发布网格和当前 LHAPDF 的 `lhapdf.conf`。传入新输出目录和与源集合区别开的 `target_name`。示例工具先核对输入类型、alpha_s 顺序与原生动作会继承的元数据，然后调用 validphys 的 `alpha_s_bundle_pdf`。同系列身份须从发布资料确认。

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
EX=examples/pdf-alpha-s
SOURCE=/path/to/pdfsets
BUNDLE="$PWD/runs/pdfas-native-v1"
validphys --help alpha_s_bundle_pdf
python "$EX/bundle.py" "$EX/bundle.yml" --source-root "$SOURCE" --output "$BUNDLE"
export LHAPDF_DATA_PATH="$BUNDLE:$SOURCE::"
python "$EX/check.py" "$EX/bundle.yml" --source-root "$SOURCE" --bundle-root "$BUNDLE" \
  --output runs/pdfas-check-v1
```

`bundle.yml` 是标准 validphys runcard，`pdf` 是基准，`pdfs` 是两个变体。原生 writer 保留全部基准成员的顺序和数据，随后添加两个标为 `central` 的成员，每个都有自己的 `AlphaS_MZ` 与 `AlphaS_Vals`。 `AlphaS_Qs` 及其它 evaluator 设置从基准继承，因此要核对两侧运行时的 \(\alpha_s(Q)\)。原生 .info 继承基准的数字 `SetIndex`，本地 bundle 按集合名在隔离路径中读取。

`check.py` 保存全部成员的源身份及 `AlphaS_MZ`、\(\alpha_s(M_Z)\) 的实际插值、任意预先指定尺度与格点上的实际 \(\alpha_s(Q)\)、逐成员可观测量和误差表。变更案例时编辑 runcard 与验证配置。当前实测为 NNPDF3.1 NNLO 的 0.118 基准、0.117 和 0.119 变体，实际覆盖五个 \(xf\) 点和 13 TeV \(pp,gg\) 亮度。

## 组合处方和调用边界

`physics_agent.tools.pdf_alpha_s.ReplicaAlphaSBundle` 用 LHAPDF 核对原生 error groups 和成员类型，再对覆盖完整整数成员 ID 的可观测量映射调用 `summary`。可观测量先逐成员算完，再计算误差。末两个变体成员应用与基准相同的可观测量定义。普通 `LHAPDFEnsemble` 和安装版 validphys `PDF.stats_class` 仍拒绝该复合集。其它复合类型由本入口明确拒绝，可查 LHAPDF `PDFSet.errorInfo` 和原生 `uncertainty` 是否支持相应类型，并先核对其完整语义。[LHAPDF 6.5.6 处方源码](https://gitlab.com/hepcedar/lhapdf/-/blob/lhapdf-6.5.6/src/PDFSet.cc)

设基准 PDF replicas 是编号 \(1,\ldots,N\)，\(c\) 为其平均可观测量，\(\sigma_P\) 为其样本标准差（\(\mathrm{ddof}=1\)）。落盘 member 0 与 \(c\) 分开报告，两者可因非线性观测量而异。对于附加的两个预测 \(a_l,a_h\)，原生的两侧参数误差分别为

\[
\Delta^-_a=c-\min(c,a_l,a_h),\qquad
\Delta^+_a=\max(c,a_l,a_h)-c.
\]

总误差为 \(\sqrt{\sigma_P^2+(\Delta_a^\pm)^2}\)，对称栏目是上下结果的算术平均。单侧包络可以为零。附加成员既不进入 \(c\) 也不进入 \(\sigma_P\)。当前入口采用 LHAPDF 默认一标准差处方（约 68.26895%）直接解释选定两侧的跨度。0.117／0.119 是此示例的输入，换跨度需说明物理含义。误差组合逐可观测量执行，未构造全量跨观测量的复合协方差。

示例亮度用 \(Q=M\)、\(\lvert y\rvert\le2\) 与物理支持的交集，保存 \(d\mathcal L/dM^2\)（GeV⁻²）。图表的 \(\alpha_s\) 分量来自各发布 PDF 的变化，亮度函数无显式硬过程 \(\alpha_s\) 系数。若把该方法接到固定 FK，同一硬系数下得到的是 PDF 输入响应。完整截面误差需要相匹配的硬系数、演化和理论设置。阶段验证未生产或使用新理论表。
