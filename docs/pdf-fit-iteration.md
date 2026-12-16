# 小型真实数据拟合与原生迭代

这里的入口面向固定实验数据、理论和 cuts 的两轮原生 n3fit。先用一套发布 PDF 的 member 0 建立训练用 t0，然后由第一轮 postfit 网格产生新 t0 与新的预处理区间。每轮重新原生采样伪数据和训练；共同评价另用一份冻结的矩阵。[NNPDF 原生迭代](https://docs.nnpdf.science/tutorials/run-iterated-fit.html)

[从配置运行两轮](fit-study.md) · [实测与未通过的诊断](../examples/fit-iteration-dis/VALIDATION.md)。`run_study.py` 将以下阶段连起来，也可单独调用各脚本。

## 输入与训练

示例卡 [round1.yml](../examples/fit-iteration-dis/round1.yml) 使用已缓存 NLO theory 40000001、HERA 318 GeV 的两组非极化中性流约化截面。按原生内部 cuts 同时固定 \(Q^2\)、\(W^2\) 门槛，两组属于同一个 HERACOMB 误差组。实验中心来自发布数据。 `genrep: true` 生成训练 MC 伪数据，不启用 closure。 [study.json](../examples/fit-iteration-dis/study.json) 声明成员、postfit 及迭代种子和诊断门槛。

先配置已安装科学环境、`NNPDF_PROFILE_PATH`、对应 theory 与 EKO 缓存、`LHAPDF_DATA_PATH` 和有界 launcher。复用 [NativeFit](pdf-fitting.md#python-entry-point) 或 [单阶段 runner](../examples/run-native-fit.py) 顺序运行 prepare、各 replica 的 train、evolve、postfit。需要在训练前运行 [preflight.py](../examples/fit-iteration-dis/preflight.py)，核对落盘点轴、实验中心、t0 和完整拟合协方差，并保存原生种子映射、伪数据和预期掩码。例子选标准数据点拆分，按实验误差组采样，关闭理论协方差和分离乘法误差。其它设置需在原生控制和复算中同时落实。

把成功准备的 fit 目录以 fit 名放到原生 profile 的 `results_path`，把 postfit LHAPDF 输出以同名放在本地 LHAPDF 路径。在新目录运行 [iterate.py](../examples/fit-iteration-dis/iterate.py)，它用预先声明的 Python 随机流调用安装版 `vp-nextfitruncard --no-interactive`，保留原生生成的 YAML、差异和各 seed。第二轮直接使用该 YAML，仍执行完整 prepare、train、evolve、postfit。新旧实验数据和理论输入须逐项相同。用区别开的 fit 名和目录保留每轮证据。[EKO 演化接口](https://docs.nnpdf.science/tutorials/evolution.html)

## 数值检查和报告

[analyse.py](../examples/fit-iteration-dis/analyse.py) 恢复原生保存权重，对原始数据点重新卷积，并对照 EKO 输出及 postfit 成员。训练和验证分别使用各自伪数据与本轮拟合协方差的对应主子阵。n3fit 的实验 `chi2` 用全点实验中心与本轮完整拟合矩阵。脚本分别检查原生位置、伪数据、掩码、三个数值以及 veto 成员。相同的 EKO 边界读取另可用 [audit_evolution.py](../examples/fit-iteration-dis/audit_evolution.py) 检查已有官方算符切片的再应用。

[compare.py](../examples/fit-iteration-dis/compare.py) 只从数组和元数据复核，不需要 NNPDF 或 LHAPDF。两轮的主比较固定使用第一轮的实验 t0 协方差、原始数据和点轴。保留 member 0 的 \(\chi^2\)、replica 均值预测的 \(\chi^2\) 和各 replica \(\chi^2\) 的平均。分数据集行用共同矩阵的主子阵，保留全组合的跨集关联。

使用 `vp-comparefits --lite --no-net --no-parallel` 查看原生训练／验证、PDF、约束和拟合记录。通过 `--title`、`--author`、`--keywords` 提供非交互参数。此例用无权重实验协方差，未开启 `--thcovmat_if_present`。给 `vp-comparefits` 加载例子中的 `report_tables` 适配器，保留安装版在数据变体相同条件下返回的文本，并按原生表格输出。 [补充原生报告卡](../examples/fit-iteration-dis/report.yml) 读取共同评价、逐成员 veto、t0 和有效预处理边界。同目录的 `check_html.py` 核对两份报告。补充报告由 validphys/reportengine 生成，须配置 `comparison_dir` 和 `iteration_dir` 并加载例子中的 `report_tables`。形成整套本地 HTML 后检查图片、样式和锚点。[原生 comparefits 教程](https://docs.nnpdf.science/tutorials/compare-fits.html)

后续的 [原生超参数扫描与过拟合诊断](pdf-hyperopt.md) 复用此案例输入和首轮固定评价矩阵。

因为新旧拟合使用不同的 t0、预处理和原生随机种子，观察到的变化是整个更新流程的共同结果。该小样本和同一组实验数据仅支持流程与拟合诊断，PDF 离散带和共用数据的拟合优度不能用作全局精度或独立预测的依据。
