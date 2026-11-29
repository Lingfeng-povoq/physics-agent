# NNPDF 教程覆盖与可执行入口

本表的版本列统一为 **NNPDF 4.1.6**，查阅官方教程页并以安装版 CLI / Python 接口及各阶段原生证据为准。T14 的算符验证另固定 **EKO 0.15.8**，T08–09 的运行器另固定实测的 **reportengine 0.32 / distributed 2026.8.0**。表中路径相对仓库，证据目录在项目工作区根。各证据包内的 REPORT、清单和原生日志记录精确配置及成员。环境与资产查找见[执行入口](native-execution.md)。

| 编号及官方教程 | 状态 | 入口和最小资产 | 已执行输入、成员、证据和限制 |
| --- | --- | --- | --- |
| [T01 标准拟合](https://docs.nnpdf.science/tutorials/run-fit.html) | 示例已运行 | [NativeFit](pdf-fitting.md#python-entry-point) 或 `examples/run-native-fit.py` 的 prepare/train/evolve/postfit。卡、Cuts、CommonData、理论卡、FK、t₀、约束和匹配 EKO | 4.3，HERA 318 GeV NC 536 点，两轮共 12 个训练成员。2.5.4a 有 Level-0。合作组上传属外部条件。 |
| [T02 迭代拟合](https://docs.nnpdf.science/tutorials/run-iterated-fit.html) | 示例已运行 | [iterate.py](../examples/fit-iteration-dis/iterate.py) 调 `vp-nextfitruncard`。前轮完整 postfit fit 和网格、目标 fit 名及种子 | 4.3，536 点、6+6。t₀、预处理和种子同轮变化。离节点 FK 第一轮有 19 点、第二轮有 1 点超原门槛，见两轮 `analysis.json`。 |
| [T03 QED/LUX](https://docs.nnpdf.science/tutorials/run-qed-fit.html) | 示例已运行 | [QED 路线](pdf-qed-fitting.md)，`examples/qed-fitting` 的 photon/fit/publication。QED 理论 40000100、FK、F₂/FL、NLO 光子输入成员、FiatLux、前后向 EKO、成员缓存 | 4.7a，HERA 536 点、四套光子及训练成员 1–4，一轮 LUX。保留 γ／xγ 及归一化，未做原教程所有全局选择或重复迭代。 |
| [T04 极化拟合](https://docs.nnpdf.science/tutorials/polarized_fits.html) | 示例已运行 | [极化路线](pdf-polarized-fitting.md)，`examples/polarized-fitting/fit_stage.py`。极化 41100010、FK/NRM、极化 t₀、非极化边界、TSR、匹配 EKO | 4.7b，HERMES/E155 78 点，训练 1–4，postfit 原 ID 1、2、4。4.8 新进程仅回放原成员 1。4.1.6 拆分 seed=0 的 TSR 偏移有专门恢复入口。 |
| [T05 一般理论协方差](https://docs.nnpdf.science/tutorials/general_th_covmat.html) | 示例已运行 | [user_covmat](pdf-theory-covariance.md)，`examples/theory-covariance/build_inputs.py` 和 `fit_stages.py`。三层 cut 轴 CSV、固定 t₀、SLAC FK、配对卡、EKO | 4.5a，SLAC 33+34 点、4+4 训练、3+3 保留。同一发布氘核低秩矩阵用于 fitting/sampling。其它理论处方需自带矩阵与轴审计。 |
| [T06 拟合比较](https://docs.nnpdf.science/tutorials/compare-fits.html) | 部分支持 | `vp-comparefits --no-net --lite` 及[报告适配](pdf-fit-iteration.md)。完整 fit 目录、同名 postfit PDF、理论与 Pandoc。极化用 [native_report.py](../examples/polarized-fitting/native_report.py) | 4.3 两轮 HERA，数据变体文本需适配写表。4.7b 以一份 78 点 fit 自比较，相关自旋椭圆、逐数据集旧式分箱图均在原模板失败，省略并保存失败证据与独立图。 |
| [T07 报告](https://docs.nnpdf.science/tutorials/report.html) | 示例已运行 | `validphys CARD --no-net -o OUT`，按需 `-x MODULE`。本地 PDF 或数据与 FK、Pandoc、模板 | 4.1，两个 101 成员发布集，见 `native-final/`。4.8，三个本地 CommonData 报告，78／78／39 点，无需 PDF。账户发布未执行。 |
| [T08 显式 scheduler](https://docs.nnpdf.science/tutorials/reportengine_parallel.html) | 示例已运行 | [单 worker 本机示例](native-execution.md#显式-dask)。同一个小型分析，Dask 和 Pandoc | 4.8 使用 loopback TCP、一个 worker/线程。相同 78 点的 nocuts 卡和串行数值一致。内部 cuts 图触发序列化问题并保留日志。 |
| [T09 无显式 scheduler](https://docs.nnpdf.science/tutorials/reportengine_parallel.html#using-dask-without-a-scheduler) | 未执行 | 原生 `validphys CARD --parallel`。需预先固定自动 worker 数、内存和插件 API | 安装版 `Client(threads_per_worker=1)` 不固定自动 worker 数和内存。无本轮结果或加速结论。 |
| [T10 PDF／距离／亮度](https://docs.nnpdf.science/tutorials/plot_pdfs.html) | 示例已运行 | [report.yml 和校验](native-pdf-analysis.md)。两个同阶 LHA 网格、Q／x／味道，亮度还需能量及质量或快度轴 | 4.1，NNPDF3.1/4.0 NNLO 各 101 成员，13 TeV gg 1D/2D。默认 1D 在约 1513、4435 GeV 超 0.05%，严容差复算通过。 |
| [T11 非平凡 PDF 组合](https://docs.nnpdf.science/tutorials/pdfbases.html) | 同类已验证 | `LHAPDFEnsemble.point_ratio` 或[原生报告的 provider](native-pdf-analysis.md)。PDF 成员、基底、味道系数、分母门槛、Q和 x | 4.1 同两套 101 成员验证逐成员 `R_s` 与 log-x 导数。官网列出的其它基底、图和相位空间未逐项运行。 |
| [T12 数据–理论](https://docs.nnpdf.science/tutorials/datthcomp.html) | 示例已运行 | [单集和联合 API](dataset-comparison.md)，指定数据／变体／cuts、理论/FK、PDF/成员，按需固定 t₀ | 2.3 单集、3.x 联合、4.5b HERA 377 点、中心及 100 replicas。4.7b 极化使用专题分母和 78 点。额外数据集/FK 需匹配输入。 |
| [T13 R_O](https://docs.nnpdf.science/tutorials/overfit_metric.html) | 示例已运行 | [native_ro.py 与 verify_ro.py](pdf-hyperopt.md)。完整 fit、postfit ID 映射、伪数据、掩码、矩阵及抽样种子 | 4.4，536 点、8 入选成员、原生 8000 次重采样，独立复算交叉矩阵。保留发布 FK 在 61 个成员–点的原回读超差。 |
| [T14 任意 PDF 演化](https://docs.nnpdf.science/tutorials/evolution.html) | 部分支持 | [prepare_operator/apply_operator](pdf-evolution.md) 或 `evolven3fit --no-net evolve FIT --load EKO`。边界、Q/nf/x/味道轴和匹配理论/算符 | 2.5.3，NNPDF4.0 NNLO 101 成员、Les Houches、阈值回转。TRN 小 x charm 在 3 GeV 超差。4.3 已发布切片。4.7a/b 各四成员的专用 QED／极化路径。任意新基底或方案需单验。 |
| [T15 closure](https://docs.nnpdf.science/tutorials/closuretest.html) | 示例已运行 | [原生 Level-0](pdf-fitting.md#level-0-evidence)、[Level-1/2](pdf-closure.md)。生成律、理论/FK、实验及采样矩阵、种子、拟合和 EKO | 2.5.4a/b，单通道 HERA 159 点，L1/L2 训练 2/30、保留 1/28。4.6b 的控制臂是配对扩展。固定单外层抽样。 |
| [T16 inconsistent closure](https://docs.nnpdf.science/tutorials/inconsistent_closuretests.html) | 示例已运行 | [native_filter.py、dispatch.py 与两张卡](pdf-inconsistent-closure.md)。误差源缩放/相关名、同外层数据/生成律、匹配的采样和拟合矩阵 | 4.6b，双 HERA 536 点，20+20 训练，保留 20+19。一个外层实验。保留一侧 veto 与控制比较。 |
| [T17 closure 分析](https://docs.nnpdf.science/tutorials/closureestimators.html) | 同类已验证 | [closure_diagnostics](pdf-closure.md#array-interface)、[analyse.py/verify.py](pdf-inconsistent-closure.md)。共享点轴、固定生成矩阵和真实后选择成员 | 2.5.4b、4.6b，偏差、方差和 Δχ² 独立复算。官网多外层 closure 统计未逐项运行，本例不能估计一般覆盖率。 |
| [T18 PDF+alpha_s](https://docs.nnpdf.science/tutorials/bundle-pdfs.html) | 示例已运行 | [bundle.py / check.py](pdf-alpha-s.md)。同系列、同阶 MC 基准和两个 αs 变体中心，输入／输出网格根 | 4.2b，NNPDF3.1 NNLO，101 基准 + 2 变体中心，核验各自 αs(Q)、点值、gg 亮度和组合误差。 |
| [T19 MC→Hessian](https://docs.nnpdf.science/tutorials/mc2hessian.html) | 示例已运行 | [native-cli.py + mc2hessian.yml](pdf-representation.md)。MC 全网格、Q、x、秩和可选输出回读 | 4.2a，100 replicas 压缩为 16 方向。网格能量留存 99.9745%，SLAC 验收点仅保留 47–74% 原标准差。 |
| [T20 Hessian→MC](https://docs.nnpdf.science/tutorials/hessian2mc.html) | 示例已运行 | [native-cli.py，paired/symmetric-to-mc.yml](pdf-representation.md)。发布方向、CL、MC 数与种子。对称分支显式适配 | 4.2a，真实成对 MSHT20 与对称 Hessian，各抽样 256 个误差成员并逐成员回读。对称投影一项均值 z=4.618703 超 4.564788，保留原结论。 |
| [T21 资源列表](https://docs.nnpdf.science/tutorials/list-resources.html) | 示例已运行 | `vp-list --local-only datasets/theories/pdfs/fits` 分别调用。profile、`LHAPDF_DATA_PATH`。`validphys --help ACTION` | 4.1、4.8 本地清单。4.8 选用 41100010、已存 PDF 及 fit。存在条目时再验证科学文件，未列举远端全量或下载。 |
| [T22 取得伪数据](https://docs.nnpdf.science/tutorials/pseudodata.html) | 示例已运行 | [原生保存和回读](pdf-closure.md) 与 [native_ro.py](../examples/hyperopt-dis/native_ro.py)。完整 fit、点序、切分、随机种子和 replica 映射 | 2.5.4b 伪数据、4.3 两轮 12 成员、4.4 八个后选成员用 `read_pdf_pseudodata`。不同选择不能按一条共同位置索引。 |
| [T23 自定义图表 provider](https://docs.nnpdf.science/tutorials/newplottingfn.html) | 示例已运行 | `validphys CARD --no-net -o OUT -x physics_agent.tools.native_grouping`。CommonData、切选及 FK、Pandoc、工作树 src | 4.8，原生注册 78 点两种分组，另一个 39 点输入。表、图及点身份核对。4.1 已有 PDF provider。 |
| [T24 元数据分组](https://docs.nnpdf.science/tutorials/addspecialgrouping.html) | 部分支持 | [runcard 或命名映射](native-execution.md#元数据分组与-provider)。数据集／变体／cuts、完整协方差点轴 | 4.8，`custom_group` 和可复用映射通过。4.1.6 任意持久字段仍需贯通解析与 PlotInfo。旧 `groups_covmat` 跨靶分组漏相关，本例完整矩阵重排保留。 |
| [T25 conda 构建](https://docs.nnpdf.science/tutorials/conda.html) | 条件未满足 | 新环境声明 `environment.yml`。包构建另需上游 recipe、`conda-build`、可用构建依赖及隔离安装验证 | 本轮沿用既有 venv。尚无本轮构建或隔离 conda 包安装。 |
| [T26 Future Test](https://docs.nnpdf.science/tutorials/futuretests.html) | 示例已运行 | [inspect-fits.py、run.py、native-report.py](pdf-future-tests.md)。原归档、入拟证据、共同 cuts、HERA FK、两套完整 PDF | 4.6a，PreHera/PreLHC 各 100 个误差成员、共 377 点。复用公开 fit，保留中心和 PDF 预测协方差两种效应。 |
| [T27 新数据接入](https://docs.nnpdf.science/tutorials/data-implementation.html) | 部分支持 | [convert.py / run-native.py / verify.py](commondata-ingestion.md)。发布原表、行 ID、误差、局部 CommonData、匹配的发布 FK | 4.5b，HERA 485→377 点、101 成员，与安装版逐点相同。验证局部注册和回读。新 FK 生产/上游合入未执行。 |
| [补充 · Hyperopt](https://docs.nnpdf.science/n3fit/hyperopt.html) | 示例已运行 | [native_scan.py](../examples/hyperopt-dis/native_scan.py)，`n3fit --hyperopt`。fold、搜索空间、seed、同轴 t₀/FK，入选权重与 EKO | 4.4，六次 TPE trial、两折，后续八位训练成员，进程内清理跨 fold 的同名缓存。大型搜索未执行。 |
| [补充 · 源码示例](https://github.com/NNPDF/nnpdf/tree/4.1.6/n3fit/runcards/examples) | 部分支持 | [n3fit 极化卡](pdf-polarized-fitting.md)，[validphys 分析卡](native-pdf-analysis.md)，[App](https://github.com/NNPDF/nnpdf/blob/4.1.6/validphys2/src/validphys/app.py) 与 [config](https://github.com/NNPDF/nnpdf/blob/4.1.6/validphys2/src/validphys/config.py) | 4.7b 从官方极化卡缩至已验证数据和成员预算。4.8 核对 4.1.6 源码指纹及入口。版本差异以安装版实测记录为准。 |

## 实测证据索引

| 阶段 | 工作区内目录与读入点 |
| --- | --- |
| 2.3、3.x | `pdf-dataset-comparison-2.3-evidence-v1`。`pdf-research-integration-v1-evidence`。[联合示例](../examples/joint-dataset-comparison.md) |
| 2.5.3、2.5.4a/b | `pdf-evolution-2.5.3-evidence-v1/REPORT.md`。`pdf-fitting-2.5.4a-evidence-v1`。`pdf-closure-2.5.4b-evidence-v1/portable/REPORT.md` |
| 4.1、4.2a/b | `pdf-native-analysis-4.1-evidence-v1/REPORT.md`。`pdf-representation-4.2a-evidence-v1/REPORT.md`。`pdf-alpha-s-4.2b-evidence-v1/REPORT.md` |
| 4.3、4.4、4.5a | `pdf-fit-4.3-evidence-v1/REPORT.md`。`pdf-hyperopt-4.4-evidence-v1/REPORT.md`。`pdf-theory-covariance-4.5a-evidence-v1/REPORT.md` |
| 4.5b、4.6a/b | `pdf-data-ingestion-4.5b-evidence-v1/REPORT_ZH.md`。`pdf-future-test-4.6a-evidence-v1/REPORT_ZH.md`。`pdf-inconsistent-closure-4.6b-evidence-v1/REPORT_ZH.md` |
| 4.7a/b | `pdf-qed-fitting-4.7a-evidence-v1/REPORT_ZH.md`。`pdf-polarized-fitting-4.7b-evidence-v1/REPORT_ZH.md`。后者的首个报告失败和适配日志均在 `logs/` |
| 4.8 | `pdf-execution-integration-4.8-evidence-v1/REPORT_ZH.md`。`discovery/`、`reports/`、`tsr-replay/` 和 `logs/` |
