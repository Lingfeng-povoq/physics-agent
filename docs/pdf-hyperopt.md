# 小型原生超参数扫描与过拟合诊断

该例用相同真实 HERA 中性流 DIS 点轴、NLO theory 40000001、cuts、误差处方、发布 t0 和预处理区间组织数据集级 k-fold。每组 HERA 数据轮流整组留出。e⁻p 与 e⁺p 共享实验系统误差，数据组继续共用一张实验 t0 协方差。[NNPDF hyperopt](https://docs.nnpdf.science/n3fit/hyperopt.html)

## 原生扫描和固定所选配置

使用安装版 n3fit 的 Hyperopt 后端，在已有科学环境之外加入所需依赖。示例用 [scan.yml](../examples/hyperopt-dis/scan.yml) 和 [study.json](../examples/hyperopt-dis/study.json) 声明搜索宽度、学习率、训练预算、试验数、folds、seed、门槛和最后的成员数。每次 trial 由原生 TPE 按种子取样，允许重复访问。扫描成员在实验中心值上训练，沿用每个数据集训练／早停验证拆分。两个完整数据集各留出一次，在选择后才用新种子生成真实 MC 伪数据并训练所选配置。

复用 [NativeFit.prepare](pdf-fitting.md#python-entry-point)，用 [native_scan.py](../examples/hyperopt-dis/native_scan.py) 调用 n3fit --hyperopt 并保留最佳权重恢复时的实际预测、fold 点轴、精度矩阵、掩码、停止记录和原生 trial 状态。例子中的安装版 N3PDF 实例跨 fold 使用同名缓存键。运行器在转换 fold 时清理两种卷积缓存，记录预测用无缓存调用。这个进程内适配保持 n3fit 目标函数和搜索器。

本例的安装版 loss_type=chi2 在单扫描成员下用原生验证损失加 max(0, held chi2/point − 2)。fold loss 等权平均后，加入 LossHyperopt 的收敛项。该项是 100 × ELU(z−1.2, α=1e−10)，其中 z 为各 fold 保留数据上的实验中心化 χ²/点的平均值。其它扫描 penalties 在本例为空，正性、可积性和训练停止条件仍由原生模型执行。达到 fold 阈值的提前终止 trial 依原生状态保存。在给定预算内用 [verify_scan.py](../examples/hyperopt-dis/verify_scan.py) 独立复算完整 trial 的组成与排序，只在完整且原生状态成功的有限目标中选择最小值。精确并列按 trial ID。输出独立的 selected.yml，再用 NativeFit 完成新 replica 的 prepare、train、evolve、postfit。

安装版在图内对完整精度矩阵上的残差做掩码。因此留出项使用整组逆的对应块。它在跨块相关非零时与留出协方差的独立边缘逆数值不同。训练／验证分别使用各自拆分的逆，再施加 fold 掩码。例子记录了原生验证分母和实际参与点数，保持安装版的归一化参与排序。最后的真实数据比较固定 4.3 首轮的实验 t0 协方差，用相同实验中心和点序。选择 fold、早停点和最终比较来自同一组合，结果是共有数据上的方法与拟合诊断。

## 原生 R_O

[native_ro.py](../examples/hyperopt-dis/native_ro.py) 读取已保存的原生 read_pdf_pseudodata，依据 postfit 与原始训练编号映射构造输入，调用安装版 validphys.overfit_metric。对每个 PDF 行 \(i\)，锁住其验证集合 \(V_i\)。用 \(C[V_i,V_i]\) 的逆计算该 PDF 对所有伪数据列 \(j\) 的 χ²/点。分别用恢复网络和真实 LHAPDF 网格与原生记录核对对角项，member 0 不进入矩阵。

安装版对同一组有放回抽到的成员索引截取行和列，计算原始验证分数平均减去该方阵的交叉分数平均。负值对应自己的伪数据的分数较低。原生平均、总体标准差与分位数都随实测输出保存。[verify_ro.py](../examples/hyperopt-dis/verify_ro.py) 仅需 NumPy，可从落盘数组独立重算整个交叉矩阵、对角项和原生重采样。负值和重采样波动仅诊断这批入选样本。[原生定义和符号](https://docs.nnpdf.science/tutorials/overfit_metric.html)

[原生报告卡](../examples/hyperopt-dis/report.yml) 显示候选、每个 fold、入选者、共同评价与供核验的交叉矩阵，并调用原生过拟合直方图。小规模预算、数据组和搜索种子共同限定了结果的解释。增加重采样次数不会增加原始拟合的样本量。
