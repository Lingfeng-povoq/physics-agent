# NNPDF W+jet benchmark v1

状态：**冻结的公开开发基准**。冻结日期：2026-11-23。

这是本项目的第一个正式数值 benchmark。它将已有、已成功运行的分析示例整理为可审阅、可重跑、可判定的任务。目标与参考值已经公开，且开发期间已跑过，因此不将它称作盲测或独立留出测试。

## 1. 物理问题与复现范围

使用已发布的 NNPDF31_nnlo_as_0118，按 NNPDF 软件论文指定的 theory 200、QCD C-factor 和数据选择，计算 ATLAS 8 TeV W+ + jets 的 16 点 W 横动量分布与理论预测之间的 chi-squared。

主参考：[NNPDF 软件论文 arXiv:2109.02671v1](https://arxiv.org/abs/2109.02671v1)，Section 3：

- Figure 3.2：原生 validphys runcard 与输入定义。
- Figure 3.3：本基准验收的五项数值，取**表格**显示精度。
- [Figure 3.3 原图](https://arxiv.org/html/2109.02671v1/vpreport.png)。

技术依据以 [NNPDF 开源代码入口](https://nnpdf.mi.infn.it/nnpdf-open-source-code/)、[validphys 文档](https://docs.nnpdf.science/vp/index.html)、[数据与理论比较教程](https://docs.nnpdf.science/tutorials/datthcomp.html)、[cuts 文档](https://docs.nnpdf.science/vp/cuts.html)及实际固定版本源码为准。

允许的结论：复现该数据—理论分析的五个公布数值，并通过原生 CLI 与独立二次型检查。

这项任务不重新拟合 PDF，不重建原始实验，不重新计算 FK 表，不复现整篇 NNPDF4.0 论文，也不测量一般 Agent 的自主成功率。

## 2. 冻结输入

| 项目 | 固定内容 |
| --- | --- |
| 实验 | ATLAS，pp，sqrt(s) = 8 TeV，20.2 fb^-1 |
| 过程与观测量 | W+ -> e+ nu，至少一个 jet；d sigma / d pT(W+)，fb/GeV |
| 原数据名称 | ATLAS_WP_JET_8TEV_PT |
| 当前名称 | ATLAS_WJ_8TEV_WP-PT，variant = legacy |
| 数据来源 | [ATLAS 1711.03296v3](https://arxiv.org/abs/1711.03296v3)；NNPDF 元信息指向 HEPData ins1635273 v2，Tables 13、14 |
| 分箱 | 16 点，pT(W+) 从 0 到 800 GeV；完整边界与中心数据见 [binning.csv](binning.csv) |
| PDF | NNPDF31_nnlo_as_0118，NNLO，alpha_s(MZ) = 0.118 |
| 成员语义 | member 0 为中心 PDF；members 1–100 为 100 个 replicas |
| 理论 | theoryid = 200，cfac = [QCD]；使用已固定的 legacy FK 和 C-factor 文件 |
| 数据点选择 | nocuts：保留索引 0–15，不追加 NNPDF 数据点 cuts |
| 协方差 | legacy 数据对应的实验协方差，use_t0 = false；不另加 PDF 或理论协方差 |
| 科学软件 | NNPDF 4.1.6，LHAPDF 6.5.6 |

实验 fiducial 定义来自 ATLAS Section 5 / Table 2：一个 dressed electron，pT(e) > 25 GeV、|eta(e)| < 2.5；missing pT > 25 GeV、mT > 40 GeV；anti-kt R = 0.4 jets，pT(j) > 30 GeV、|y(j)| < 4.4、DeltaR(e,j) >= 0.4。这里使用已展开到 fiducial 区域的数据，该区域没有 detector signal region 的 b-jet veto。**nocuts 不代表取消这些原始实验定义。**

NNPDF metadata 的概括性 description 使用了 “Jet Transverse Momentum Distribution”，但本任务的 WP-PT 变量定义和绘图轴明确是 **W boson pT**；不要把它换成另一个 PTJ observable。

theory 200 卡的注释包含 “NNPDF4.0 NNLO”，这不意味着应该将输入 PDF 改成 NNPDF4.0。原文 Figure 3.2 明确组合 theory 200 与 NNPDF3.1。理论阶数与尺度等设置由该卡和预计算表共同定义，不以文件注释代替输入合同。

现代 validphys 的适配使用 internal cuts 加显式 True 规则产生全点 mask，逻辑请求仍是 nocuts。必须检查实际 mask 为 0–15。详见已有的 [兼容处理记录](../../docs/reproduction.md)。

## 3. 统计定义与验收

对中心 PDF 和每个 replica 分别计算

$$
\chi_k^2=(T_k-D)^T C_{\rm exp}^{-1}(T_k-D).
$$

中心结果用 member 0 的卷积预测。强子过程一般有两个 PDF 因子的乘积，因此“先对 PDF 求平均再卷积”与“对每个 replica 的预测求平均”不必相等。不得用后一种平均替换中心结果。

replica 均值和标准差取 members 1–100 的 chi-squared，标准差按当前原生 validphys 使用的 population 定义，即 ddof = 0。chi2_per_data 的分母是 16，不扣除拟合参数数目。

| 指标 | Figure 3.3 表格值 | 绝对容差 |
| --- | ---: | ---: |
| central_mean | 21.33 | 0.005 |
| npoints | 16 | 0 |
| chi2_per_data | 1.333 | 0.0005 |
| perreplica_mean | 21.40 | 0.005 |
| perreplica_std | 1.117 | 0.0005 |

五项必须全部通过。容差是公布末位小数单位的一半，沿用已有任务中预先设定的值；没有根据本次新运行结果放宽。直方图必须生成，但不做逐像素评分。

额外必需条件：

1. 执行的任务与冻结任务一致，输入版本、成员数、数据 mask 和关键输入哈希一致。
2. worker 正常完成；必需产物齐全，manifest 中的哈希与实际文件相符。
3. 保存的协方差、逐点预测、100 个 replica 预测与 chi-squared 表相互一致。
4. 独立 checker 从数组重新求解协方差二次型，核验中心与所有 replicas，而非仅相信 result.json 的 passed 标记。
5. 另行运行原生 validphys CLI，核验其 runcard、五项表格数值及直方图。

数值交叉检查使用 rtol = atol = 1e-9；它与上表的文献舍入容差是不同条件。原生 CLI 仍然共享 NNPDF 库，这不构成独立的 QCD 理论计算。

## 4. 文件与冻结方式

| 文件 | 内容 |
| --- | --- |
| [contract.json](contract.json) | 任务身份、物理设置、目标、容差、资源、必需产物及结论范围 |
| [contract.sha256](contract.sha256) | 合同文件的校验和 |
| [input-pins.json](input-pins.json) | 数据与理论卡哈希、PDF 成员文件集合哈希、解压资产清单哈希、原生参数 |
| [binning.csv](binning.csv) | 数据点、W pT bin 边界和中心数据 |
| [PROMPT.md](PROMPT.md) | 以后交给新 Agent 会话的固定任务 |
| [check.py](check.py) | 可独立调用的数值验收程序 |
| [VALIDATION.md](VALIDATION.md) | 本轮基准定义与检查器的验证记录 |

执行配置仍使用 [configs/atlas-wplus-jet.json](../../configs/atlas-wplus-jet.json)，没有复制第二份可漂移的 task。合同保存其 canonical JSON SHA256；空白排版不影响这个哈希，字段和值的变化会被识别。

改变数据、PDF、理论设置、统计定义、参考值、容差或 cuts，必须创建新版本。正常任务不能通过修改本 benchmark 文件获得通过。校验和用于发现意外漂移，并不是不可修改的安全边界；未来 Agent 评测应由评测方保留基准 commit 和独立 grader。

## 5. 重跑方法

先按 [环境说明](../../docs/environment.md)准备环境。以下在仓库根目录执行：

~~~bash
physics-agent doctor
physics-agent plan configs/atlas-wplus-jet.json
physics-agent prepare configs/atlas-wplus-jet.json --assets-dir data
physics-agent run configs/atlas-wplus-jet.json --assets-dir data --runs-dir runs
~~~

读取最后一条命令返回的真实 run_directory，将其赋给变量。目录必须来自实际输出：

~~~bash
benchmark_run=/absolute/path/from/run_directory
benchmark_native="$benchmark_run-native"
export NNPDF_PROFILE_PATH="$benchmark_run/nnprofile.yaml"
export LHAPDF_DATA_PATH="$(pwd)/data/pdfsets:$(lhapdf-config --datadir)"
validphys "$benchmark_run/native-runcard.yaml" --no-net -o "$benchmark_native"
python benchmarks/nnpdf-wplus-jet-v1/check.py "$benchmark_run" \
  --native-dir "$benchmark_native" \
  --output "$benchmark_run-grade.json"
~~~

使用另一 assets-dir 时，要将 LHAPDF_DATA_PATH 第一项换成该目录下的 pdfsets。源码安装 LHAPDF 时还要按环境说明设置动态库路径。checker 只使用当前科学环境已有的 NumPy 和 ruamel.yaml；不调用 LLM，不联网。

checker 的退出码 0 表示所有必需条件通过，1 表示失败；缺失证据不会标记为通过。评分 JSON 写在运行目录外，避免修改已封存的产物清单。

资源：数值 worker 为 2 threads、600 秒上限；安装与下载不计入这 600 秒。首次需要约 43.2 MB 的 PDF 压缩包和 2.812 GB 的 theory 200 包，只选择性解压相关理论表。已有缓存仍需要校验。参考结果不要求重新训练 PDF 或使用 GPU。

## 6. 与后续 Agent 评测的关系

当前只交付第一项：固定 benchmark 及可判定的验收。check.py 输出的 agent_autonomy_evaluation 固定为 not_performed。

以后可将 PROMPT.md 交给干净的新会话，同时记录宿主、模型、代码 commit、环境、开始/结束时间、人工介入和失败原因。那时才能讨论这个固定任务上的自主完成率。公开数值基准通过，并不能推出对任意新 PDF 物理问题都能自主完成。
