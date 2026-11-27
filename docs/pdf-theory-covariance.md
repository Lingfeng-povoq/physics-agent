# 外部理论协方差与匹配拟合

固定观测量、数据中心、中心理论和稳定点身份。先声明理论误差的物理来源、其位移是中心修正还是误差模式，以及与实验误差的相关假设。只有在假定实验和理论误差独立时，合成矩阵才为 \(C_{\mathrm{exp}}+S\)。保持 \(S\) 独立可复算、允许半正定或奇异，核验合成矩阵正定。拟合中的 PDF 展宽需要单独解释，同一源也不能同时出现在实验表和外加项中。[NNPDF 一般理论协方差教程](https://docs.nnpdf.science/tutorials/general_th_covmat.html)

## 本地原生入口

以 validphys 过程分组、数据集名、原始点号组成三层 DataFrame 轴，行列完整同序，使用绝对观测量单位的平方。使用安装版 `user_covmat` 裁点和原生 fitting 顺序重排。NNPDF 4.1.6 的本地查找可以读 profile 的 `nnpdf_share/vp-cache` 下的 basename；用该 basename 作为 `user_covmat_path`。先核对装载后的原生表，避免把丢掉的行当作零误差。该示例一组实验相关结构显式用于两个匹配臂。生成后的矩阵标签和实际训练组标签保留为不同的元数据，以数据集与原始点号对齐。

- 有理论项的卡在 `theorycovmatconfig` 显式设置 `use_thcovmat_in_fitting: true` 和 `use_thcovmat_in_sampling: true`。使用相同固定实验 t0 且选择 `use_t0_sampling: true`、`separate_multiplicative: false` 时，此例实测两个入口都收到 \(C_{\text{exp}}^{t_0}+S\)。
- 纯实验匹配卡在顶层显式设置两个开关为 `false`，不放置 `theorycovmatconfig` 表。此安装版对任何出现的该命名空间都安排额外写表，即使两个开关关闭；没有来源时会出现无返回 provider 错误。
- 通用情形可按目的选择其它开关和抽样规则，分别记录拟合实际矩阵、抽样实验项和合成方式，最终评价矩阵则单独固定。切换采样的 t0 或分离乘法误差会改变抽样定义，需要对应的复算。[原生配置源码](https://docs.nnpdf.science/_modules/validphys/config.html)

## SLAC 氘核示例和复算

[study.json](../examples/theory-covariance/study.json) 固定两组 SLAC \(F_2\)、cuts、NLO theory 40000001、单位、原始发布 t0、配对种子和 4+4 个成员的预算。 [build_inputs.py](../examples/theory-covariance/build_inputs.py) 从已安装 CommonData 的 `legacy_dw` 构造局部只含实验误差的副本，保留中心和命名系统误差，只剥离氘核的 100 个 ADD 列。将已发布的绝对误差模式组成 \(B\)，在同一轴上生成 \(S=BB^\mathsf{T}\)。以 unshifted/deweighted 处方保留发布中心和中心 FK。这里复用误差向量的发布归一化，以零均值的加性扩散使用其矩阵；单独的理论中心修正未从这些列重新推定。[氘核误差方法](https://arxiv.org/abs/2011.00009) · [NNPDF4.0 核效应处方](https://arxiv.org/html/2109.02653v4)

调用 [NativeFit](pdf-fitting.md#python-entry-point) 准备两份生成的卡。 [fit_stages.py](../examples/theory-covariance/fit_stages.py) 复用原生训练、EKO 和 postfit，在进程内记录原生 `make_replica` 的矩阵与因子及交给 ModelTrainer 的矩阵和目标。历史闭合例子的纯实验 preflight 不适用于这个有理论项的臂。 [audit.py](../examples/theory-covariance/audit.py) 从冻结 CommonData 重建实验项，以独立线性代数核对切点、实际精度矩阵、种子和伪数据，恢复权重并核对原生训练、验证、全数据统计和网格回读。切点数据和点轴一致时，用同一个观测值向量和 \(C_{\mathrm{exp}}\)、\(C_{\mathrm{exp}}+S\) 两个固定矩阵对两侧各自预测打分。原生 validphys 结果和 NumPy 二次型分别保存。

[verify.py](../examples/theory-covariance/verify.py) 只需 NumPy，可以从落盘数组重算 rank 0/1/2 toy、点序置换、实际抽样和拟合统计。 [plot.py](../examples/theory-covariance/plot.py) 用同一数据的固定二次型和单独的中心位移／成员散布展示结果。若保持同一残差，加入半正定 \(S\) 的二次型下降是权重效应。有限成员散布仅是这个数据子集的拟合诊断。此例针对公开氘核向量。MHOU 需使用实际尺度变化预测及其匹配理论，[尺度协方差教程](https://docs.nnpdf.science/tutorials/thcov_tutorial.html) 给出对应原生入口。
