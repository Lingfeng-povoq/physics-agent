# PDF 表示转换

对固定发布 PDF 改变误差表示，先确定输入是普通 MC replicas、每方向一个位移的 `symmhessian`，还是每方向一对成员的 `hessian`。这三种输入采用不同的成员轴。转换保留 PDF 输入和尺度约定，并可能改变误差大小、非对称性及关联。适用性取决于后续可观测量的核验。

## 原生路线

在已安装 NNPDF 4.1.6、LHAPDF 6.5.6 的工作树根目录，用 `PYTHONPATH=$PWD/src`。准备独立可写的 grid root，放入要用的发布集合目录或其符号链接，以及同环境的 `lhapdf.conf`。可用 `validphys --help mc2hessian`、`validphys --help write_hessian_to_mc_watt_thorne` 确认安装接口。下列示例输出名和目录为独立身份。资源配置沿用单数值进程和线程，按输入成员与网格尺寸估算内存和磁盘。

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
EX=examples/pdf-representation
GRID_ROOT=/path/to/isolated-pdfsets
python "$EX/native-cli.py" "$EX/mc2hessian.yml" --grid-root "$GRID_ROOT" --output runs/mc2hessian-v1
python "$EX/native-cli.py" "$EX/paired-to-mc.yml" --grid-root "$GRID_ROOT" --output runs/pair-to-mc-v1
python "$EX/native-cli.py" "$EX/symmetric-to-mc.yml" --grid-root "$GRID_ROOT" --output runs/symm-to-mc-v1
```

- **普通 MC → 对称 Hessian**。原生 `mc2hessian` 对固定 `Q`、默认 flavour basis 和 `mc2hessian_xgrid` 形成 `replica - member0` 矩阵，对其做 SVD。截取 `Neig` 个右方向，发布每个方向的位移除以 \(\sqrt{N_{rep}-1}\)。运行入口在调用前以相对最大奇异值阈值查秩，阈值可用 `--rank-relative-threshold` 指定。原生输出写到 validphys 输出下，`installgrid: false`。保留特征谱，另量化实际可观测量的损失。围绕 member 0 的二阶矩与围绕 replica 均值的样本协方差分开记录。[MC→Hessian 教程](https://docs.nnpdf.science/tutorials/mc2hessian.html)
- **成对 Hessian → MC**。原生 `write_hessian_to_mc_watt_thorne` 分组 \((1,2),(3,4),\dots\)，使用 \((f_{2j}-f_{2j-1})/2\) 和 MT19937 正态系数。相同成员编号和随机种子必须保留，翻转方向会改变固定种子的样本。这个原生实现直接使用输入位移，所以直接路线限于原生有效 CL 为一标准差的普通成对集合。所用 4.1.6 源码对写入路径执行 Path 运算，运行入口将只返回字符串的路径绑定转成 `Path`。原生写出器使用 grid root。教程正文提及 `Neig`，安装动作从成对成员数推导方向数，runcard 设 `num_members` 为生成 replica 的数量。[Hessian→MC 教程](https://docs.nnpdf.science/tutorials/hessian2mc.html)
- **对称 Hessian → MC**。原生检查接受 `symmhessian` 标签，但写出器会把连续成员解释为成对方向。用本仓库薄适配器 `write_symmetric_hessian_to_mc`，将每个发布单方向 \(d_j=f_j-f_0\) 用高斯 CL 因子换成一标准差，再把 \(f_0-d_j\) 与 \(f_0+d_j\) 交给原生数值写出器。`num_members` 和 `watt_thorne_rnd_seed` 与成对路线含义相同。真实运行验证了有效 CL 为一标准差的发布网格。[对称 runcard](../examples/pdf-representation/symmetric-to-mc.yml)

`native-cli.py` 设置 `LHAPDF_DATA_PATH=<grid-root>::`，尾部双冒号隔离安装目录。输入名、输出名和新目录在 native 调用前检查。原生 4.1.6 一些写出路径会覆盖同名目录，调用者应保留一条独占的本地写入路线。每个输出保留原生副本。用 `promote.py <raw-set-dir> <new-parent>/<new-set-name>` 创建待回读的独立副本，去掉继承的官方 `SetIndex`，补写无显式 CL 的新对称 Hessian 的一标准差元数据。某些原生 MC writer 把 member 0 标成 `replica`，它仍是原 Hessian 中心，修正的是类型及错误继承的抽样编号。实际数值数据体需逐文件匹配。用集合名回读本地未注册网格。

MSHT20 NLO 发布档的第 0 个文件含 `PdfType: centra`。真实成对 FK 核验用保留原网格数据体的本地独立副本，将该标签修为 `central`。原生转换读取了发布原档。原始文件哈希及别名到原档的映射应与科学结果一同保存。两种 Hessian 输入 .info 缺省 `ErrorConfLevel` 时，LHAPDF 6.5.6 返回 \(68.268949\ldots\%\)，普通 replica 的返回值为 \(-1\)。[LHAPDF 软件文档](https://www.lhapdf.org/classLHAPDF_1_1PDFSet.html)

## 实际验收入口

`check.py` 读原生 runcard、先验选点 [validation.json](../examples/pdf-representation/validation.json)、用于回读的网格根及配置好的 NNPDF profile。运行以下命令前，将发布／转换的 LHAPDF 路径加入读路径，`--output` 使用新目录。

```bash
python "$EX/check.py" "$EX/mc2hessian.yml" --profile /path/to/profile.json \
  --raw runs/mc2hessian-v1/PA42a_NNPDF40NLO_sym16_native \
  --published /path/to/converted/PA42a_NNPDF40NLO_sym16 \
  --output runs/check-mc2hessian-v1
```

三套示例均通过发布名字的回读、现有逐成员点值、现有单数据集预测接口和独立的逐行 DIS FK 数值收缩。FK 使用公开的 SLAC 质子 \(F_2\)，NLO theory 40000001 的单张 PineAPPL 表，沿用预先指定的变体、原始点号与单位。直接收缩共用已加载的 FK 系数、原生味道变换和 LHAPDF 插值，核验的是成员与点轴、求和与统计，不构成独立的硬散射理论计算。表内 PDF/原理论重味参数可能不同，比较目标固定为同一源 PDF 的表示变化。

成对 Hessian 的半差协方差和非对称主公式均经过原始成员、项目 API 与 LHAPDF 对照。LHAPDF 的 `errsymm_pdf` 是对应的半差误差，`errsymm` 是最终上下误差的算术平均。MC 路线区分落盘 member 0 和抽样均值，对照用样本方差 `ddof=1`。LHAPDF 的 raw-moment 计算与稳定两遍方差可在浮点舍入级别有差异。[LHAPDF 6.5.6 实现](https://gitlab.com/hepcedar/lhapdf/-/blob/lhapdf-6.5.6/src/PDFSet.cc)

保留 `checks.json`、`arrays.npz`、FK 结果、三类网格身份与原生锁文件。转换确定性误差按预设源误差尺度比较。Hessian→MC 用固定轴、及标准化轴的两两加减，应用正态均值和卡方方差检验，按整个比较族修正多重比较，保留每个失败标记。固定种子重放可区分导出错误与该次随机抽样的偏离。验证范围为普通误差表示、所列实际输入和固定的线性 DIS。一般非线性过程需直接复核，非对称信息和有限维截断可能造成不可逆损失。
