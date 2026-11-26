# 原生 PDF 分析与报告

对已发布 PDF，使用 validphys 原生 provider 生成固定 \(Q\) 的分布、误差与比较图、指定基下的组合、导数，以及 \(pp\) 部分子亮度。示例使用两套完整的 NNLO replica 网格，在 NNPDF 4.1.6、LHAPDF 6.5.6、reportengine 0.32 和 Pandoc 3.14 上实测。[示例配置](../examples/native-analysis/report.yml) · [上游发布版](https://github.com/NNPDF/nnpdf/releases/tag/4.1.6)

## 从本地网格运行

在已配置环境的工作树根目录中运行。将 `LHAPDF_DATA_PATH` 指向含各 PDF 集子目录的缓存父目录。确认 `validphys`、`vp-list` 和 `pandoc` 来自已经验证的运行环境。报告保持本地，不需要拟合目录、实验数据或 FK 表。

```bash
export PYTHONPATH="$PWD/src"
export LHAPDF_DATA_PATH=/path/to/pdfsets
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
vp-list --local-only pdfs
validphys --help plot_pdf_uncertainties
validphys --help lumigrid2d

validphys examples/native-analysis/report.yml --no-net --no-parallel \
  -o runs/native-analysis-v1 --formats png svg \
  -x physics_agent.tools.native_pdf_report
python examples/native-analysis/check.py runs/native-analysis-v1 \
  --output runs/native-analysis-checks-v1
```

打开 `index.html`。保留同目录下的 `figures/`、`tables/` 和 `report.css`。适配层提供本地样式，核验 HTML 路径、锚点和 CSS 资源。表格文件使用 TSV 分隔及 `.csv` 扩展名，由 reportengine 写出。原生运行另保存有效 runcard 与解析锁文件。验收输出 `checks.json`、`reference-arrays.npz` 和 `ensemble-inputs.json`。原生报告与核验分别使用新目录。示例核验固定为两套完整 replica、配置给定的味道定义及质量节点、相同 `y_cut`／`y_lim` 下的 \(gg\)。

## 定义和替换参数

| 要研究的量 | 已执行的配置及可调入口 |
| --- | --- |
| 固定尺度 PDF 与带误差图 | `xplotting_grid` 和 `plot_pdfs`。设置 `pdfs`、`Q`、`basis`、`flavours`、`xmin/xmax/npoints`。示例原生 `pdg` 基的胶子有 1/10 缩放，价夸克为 \(u-\bar u\)，海夸克用 `total_sea` 的 \(2(\bar u+\bar d)+s+\bar s\)。同步调整专门的图形命名空间及说明文字。原生 PDF 图有自动裁幅，必要时设置 `ymin/ymax`。 |
| 绝对值、跨集比值和误差 | `plot_pdfs`、`plot_pdf_uncertainties`、`plot_pdfreplicas`。曲线是 \(xf(x,Q)\) 或相应线性组合。比值以指定集合的 member 0 作逐点公共分母。\(\sigma\) 用 replica 的总体标准差（`ddof=0`），区间用 15.87% 和 84.13% 分位数。成员按原始顺序，跨发布集不配对。 |
| 中心和方差距离 | `plot_pdfdistances`、`plot_pdfvardistances`。当前绘图动作以两套 PDF 为输入。配置 `normalize_to` 用集合 ID 或从 1 开始的序号。对 Monte Carlo，设 \(c=f_0\)、\(v=\mathrm{Var}(f_{1:})\)、\(m_4=\mathrm{mean}[(f_{1:}-c)^4]\)，并设 \(N=\mathrm{NumMembers}\)（含 member 0）。两种距离分别为 \(\lvert c_1-c_2\rvert/\sqrt{v_1/N_1+v_2/N_2}\) 和 \(\lvert v_1-v_2\rvert/\sqrt{w_1+w_2}\)，其中 \(w=[m_4-(N-3)v^2/(N-1)]/N\)。自身距离按原生定义输出零。 |
| 奇异海比值 \(R_s\) | `strange_fraction` 原生基给出 \((s+\bar s)/(\bar u+\bar d)\)。替换 `rs_xmin/rs_xmax/rs_npoints`，按物理量级设置分母的 `rs_denominator_atol/rtol`。分母用各成员的 \(x(\bar u+\bar d)\)。若任意成员的分母非有限、不大于 `atol + rtol * max(abs(denominator))` 或比值非有限，整点标为 NaN。成员表留存分母，核验用 `point_ratio` 的原始诊断。 |
| 固定尺度导数 | 用 `derivative: 1`，按研究需要设置味道和内部 \(x\) 区间。validphys 先在 \(x\) 轴用 `numpy.gradient` 计算逐成员梯度，再乘 \(x\)，得到 \(\partial(xf)/\partial\ln x\)。核验在同一 \(Q\) 用 \(xe^{\pm h}\) 独立求中心差分，并对齐节点加密原生网格。 |
| 质量亮度及质量–快度亮度 | native `lumigrid1d`、`lumigrid2d` 与两种原生绘图。\(x_{1,2}=M e^{\pm y}/\sqrt{s}\)，\(Q=M\)，\(gg\) 采用同一成员且每个有序 \((g,g)\) 只计一次。核 \(d^2\mathcal L/(dM^2dy)=(x_1g_1)(x_2g_2)/M^2\)，量纲 GeV⁻²。一维积分用 \(\lvert y\rvert\le \min(y_{\rm cut},\ln(\sqrt{s}/M))\)，量纲同为 GeV⁻²。可修改两个区域的 `sqrts`、`lumi_channel`、快度上限和网格分辨率。1D 的质量区间用 `mxmin/mxmax`；4.1.6 的 2D 质量轴固定为 10 GeV 到 \(\sqrt{s}\)。 |

原生 `xgrid` 采样包含 `xmin`，省略 `xmax`。检查替换输入的有效 \(x,Q\) 域、误差类型、member 0 分母及原生通道定义。不同集合的成员数以各自元数据为准，宽表合并时超出该集合成员数的列为空。比值和距离在分母为零或方差退化时需单独检查。1D 图的 `lumi_yscale: log` 只用于有限且严格为正的绘出区间和中心。用 `linear` 查看有符号结果。2D 采用原生色标范围，保留带符号原始值及运动学掩膜。报告适配层给原生色条标注实际核的 GeV⁻² 单位，并保留原生半轴反射及 SVG 内的栅格热图。

\(gg\) 核在质子–质子碰撞下关于 \(y=0\) 对称。验证把原生 2D 成员值积分至与 1D 同一边界，并显式评估 2D 掩膜排除的运动学端点。绝对量级很小时，默认 1D QUADPACK 的 `epsabs` 可限制相对精度。对精度要求更高的研究，按期望量级选择独立积分容差，并与原生核及收敛的离散积分核对。现有工具支持显式快度区间、通道和归一化。[亮度工具](pdf-luminosity.md)

## 原生资源与已验证的教程范围

用 `vp-list --help` 查版本支持的资源类别，`vp-list --local-only <类别>` 查实际安装。验证保留了 `pdfs`、`datasets`、`theories`、`fits`、`hyperscans`、`ekos` 和 `photons` 的本机清单。命令输出是当前缓存视图，数据集被列出也仍需核对 FK、理论与 cuts。[资源发现教程](https://docs.nnpdf.science/tutorials/list-resources.html)

| 教程 | 本轮范围 |
| --- | --- |
| T07 生成报告 | 已验证本地报告模板、PNG/SVG、表格及 HTML 引用。官网的 fit χ² 直方图范例尚未运行。[报告教程](https://docs.nnpdf.science/tutorials/report.html) |
| T10 PDF、距离和亮度 | 已验证表中的动作和 \(gg\)；`gq` 已实跑替换参数示例，其科学核验及其它通道、图形选项和 basis 仍待逐例验证。教程正文写 `plot_uncertainties`，本版示例／实际命令为 `plot_pdf_uncertainties`。[绘图教程](https://docs.nnpdf.science/tutorials/plot_pdfs.html) |
| T11 非平凡 PDF 组合 | 已验证本版原生 `strange_fraction` 与现有逐成员比值工具。使用教程同一定义，额外含分母掩膜。[组合教程](https://docs.nnpdf.science/tutorials/pdfbases.html) |
| T12 数据—理论比较 | 报告可复用同样的 `template_text` 调用原生数据动作。先用 `validphys --help plot_fancy`，选择已核验的 PDF、数据变体、理论和 cuts。已有单／联合 FK 路线与冻结 W+jet 验收；本轮未重复官网的位移／残差示例。[数据比较路线](dataset-comparison.md) · [官方范例](https://docs.nnpdf.science/tutorials/datthcomp.html) |
| T21 资源清单 | 已实测本机已安装资源；远端、上传和权限管理仍待验证。[资源教程](https://docs.nnpdf.science/tutorials/list-resources.html) |
| T23 添加 provider | 已实测 `-x` 加载本仓库的 `@table`、`@figure` 和 `@figuregen` 适配层。产出直接来自原生数组和绘图。未改写安装包内的 provider。[扩展教程](https://docs.nnpdf.science/tutorials/newplottingfn.html) |

完整 `vp-comparefits` 拟合报告、Hessian／复合误差、拟合和演化属于后续阶段。
