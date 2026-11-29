# 发现与运行原生 PDF 能力

宿主从仓库根打开[执行路线](../skills/references/execution.md#find-the-tool)。[教程覆盖表](nnpdf-tutorial-coverage.md)给出实际入口、原生资产和已验证范围。已安装的科学环境可直接使用。将工作树的 `src` 放在 `PYTHONPATH` 首位后核对 `physics_agent.__file__`，再开始行动。

## 本地发现与准备

在 Linux / WSL 已有环境中，从仓库根运行以下命令。将 `PROFILE` 替换为本地 NNPDF profile 文件、`PDF_ROOT` 替换为本地网格根。profile 的 `nnpdf_share` 在本例包含 `theories/` 和 `results/`。检查真实路径和文件内容，尤其是从其它运行复制的配置。

```bash
export PYTHONPATH="$PWD/src"
export NNPDF_PROFILE_PATH="$PROFILE" LHAPDF_DATA_PATH="$PDF_ROOT"
python -c 'import physics_agent, validphys, nnpdf_data; print(physics_agent.__file__, validphys.__file__, nnpdf_data.__file__, sep="\n")'
python -m physics_agent.cli doctor
vp-list --local-only datasets
vp-list --local-only theories
vp-list --local-only pdfs
vp-list --local-only fits
validphys --help groups_index
vp-setupfit --help
n3fit --help
evolven3fit evolve --help
postfit --help
vp-comparefits --help
```

1. `doctor` 是安装探测，记录发行包与 LHAPDF 路径。上面的显式 import 核对所用模块。当前运行版本和导入路径随证据保存。
2. `vp-list` 是本地发现。用 `validphys --no-net --dry CARD -o NEW_CHECK` 和相同的 `-x MODULE` 做原生依赖图解析。有数据时读取 `local_api().commondata(dataset_input=... ).load()` 验证实际行。核对 variant、cuts 和原始点号。
3. 具体任务还要核验下列输入。需要实验协方差时核对所有命名误差及点轴。需要硬过程时，用相同选点检查每个 FK 操作数与修正因子。对训练和发布用同一理论标识、实际 EKO 卡和选中成员列表。优先用已缓存资源。需要联网时只下载已确认的对象，按来源、大小和 SHA256 验证。对于已有项目任务，使用 `physics-agent prepare TASK --assets-dir ROOT --offline` 作直接身份核验。

| 要做的任务 | 最小资料和原生路线 |
| --- | --- |
| 本地 PDF 图、亮度、表示转换 | 本地 LHAPDF .info 和实际所选成员，基底、尺度、x 域及误差语义。按需 Pandoc、碰撞能量和亮度定义。用 [native report](native-pdf-analysis.md)、[转换](pdf-representation.md)或[复合误差](pdf-alpha-s.md)。 |
| CommonData 分组报告 | 数据集及变体、CommonData 和 cuts，当前卡还解析理论卡及 FK 路径。HTML 需要 Pandoc。分组表与数据中心化实验协方差无需 PDF、EKO 或训练目录。 |
| 数据–理论或拟合评价 | 匹配理论卡及所有 FK/修正，数据和原点轴，所选 PDF 及成员，指定实验协方差和 t₀ PDF。极化比值另需固定非极化分母。见[联合比较](dataset-comparison.md)与[极化路线](pdf-polarized-fitting.md)。 |
| 原生拟合 | `vp-setupfit --no-net --no-eko-download -o FIT CARD` 用缓存准备数据与矩阵，`n3fit --no-net -o FIT CARD ID` 执行指定训练成员。需要卡、数据/cuts、理论、FK、约束、t₀ 和种子。EKO 与训练分开准备。用 [NativeFit](pdf-fitting.md#python-entry-point) 保留阶段和错误。 |
| QED/极化训练及静态恢复 | QED 需要匹配的每成员光子缓存、FiatLux 配置及前后向 EKO 用于生成/演化。极化的非极化边界同时受 FK 操作和 positivity 处方约束。权重回放要点见[恢复说明](native-recovery.md)。 |
| 现成权重出图或重新导出 | 相同卡/基底/原训练 seed、匹配的模型构造器、原 HDF5 权重和必要额外输入。为预测还需 FK。用匹配 EKO 才能扩到其它 Q。 |
| 已训练 fit 的演化、后选择、比较 | `evolven3fit --no-net evolve FIT --load EKO` 消费精确的 exportgrid 集合。`postfit --at-least-nrep MIN FIT` 另需成员元数据和已演化网格。比较用完整 fit 目录、postfit 网格和模板所需理论资产，按需 Pandoc。 |
| 冻结 W+jet benchmark | 固定任务与合同、已登记的理论/实验和 PDF 缓存、数值环境、独立验收器。[运行与恢复](benchmark-workflow.md)。 |

## 元数据分组与 provider

`dataset_inputs[*].custom_group` 与 `metadata_group: custom_group` 是 4.1.6 的原生 runcard 接口。也可把一套命名映射存为 JSON，按 dataset 名物化到同一个原生字段。一个数据集应只出现一次。换 cuts、变体或数据组合时，核对映射和原始点轴。脚本对缺少的组名或重复数据集报错。示例映射和替换案例在 [examples/native-grouping](../examples/native-grouping)。

```bash
# 先设置上面的 PROFILE/PDF_ROOT，并配置现场单线程及资源限额。
ex="$PWD/examples/native-grouping"
mkdir -p "$RUN"
python "$ex/render-card.py" "$ex/report.yml" "$ex/schemes.json" target "$RUN/target.yml"
validphys "$RUN/target.yml" --no-net -o "$RUN/report" -x physics_agent.tools.native_grouping
```

查看 `report/index.html` 和 `tables/`。native App 从 `-x` 注册该工作树中的 provider。原生 `groups_index` 提供分组、数据集和切后保留的零基原始点号。一个 `@table` 输出点轴，另一个聚合点数。 `@figure` 直接读取同一个点数表。默认分组按组首次出现排列，组内按输入卡次序。数据匹配使用 `(dataset, point_id)`。

实验数据中心化的联合矩阵一次从原生 `dataset_inputs_covmat_from_systematics` 计算。provider 对矩阵的两条轴同时按点身份置换，保留共享系统误差。本案例中旧 `groups_covmat` 在自定义分组路径遗漏 E155 两靶的 1,152 个非零跨组条目。采用完整矩阵重排后，以归档发布中心为残差参考，数据中心化的联合 χ²/点为 2.0850243239。归档固定 t₀ 的联合 χ²/点为 2.0453319980。两个处方独立重排残差和矩阵并通过不变性检查。各组分数定义为其残差和协方差主子阵的二次型。总联合分数由完整矩阵求解。

4.1.6 的持久分组解析从 `nnpdf_data/commondataparser.py` 读取 CommonData 与 `PlottingOptions`，后者在 `validphys.plotoptions.plottingoptions`。`get_info` 产生 `PlotInfo`，`produce_group_dataset_inputs_by_metadata` 对它使用 `getattr`。新 YAML 字段需要同时穿过字段解析、元数据读取和 `PlotInfo`。本轮可重用方案是命名映射与原生 `custom_group`。任意持久字段没有进行扩展验证。[分组教程](https://docs.nnpdf.science/tutorials/addspecialgrouping.html) · [4.1.6 配置](https://github.com/NNPDF/nnpdf/blob/4.1.6/validphys2/src/validphys/config.py) · [4.1.6 数据解析](https://github.com/NNPDF/nnpdf/blob/4.1.6/nnpdf_data/nnpdf_data/commondataparser.py)

### 真实短回放

从现有证据或解包的精简 4.7b 输入，运行分组、独立校验和原成员 1 的 TSR 回读。Pandoc 应在已激活环境的 PATH。使用任意新的输出目录，入口创建临时本地 profile 并验证所用 CommonData、FK 和中心网格身份。

```bash
bash examples/native-grouping/short-run.sh "$EVIDENCE_47B" "$PDF_ROOT" "$NEW_OUTPUT"
```

### 显式 Dask

在同一工作树和环境，可对相同 78 点的全点卡验证一条受控路径。安装版 `reportengine 0.32` 调用旧名 `Client.register_worker_plugin`，现有 distributed 提供 `register_plugin`。示例仅在该进程的原生 executor 使用兼容客户端，通过上下文关闭客户端、worker 和 scheduler。

```bash
# 本例从带 cuts 的 target 卡去掉 cuts 后仍选择完全相同的 78 个点。
sed -e 's/^use_cuts: internal$/use_cuts: nocuts/' -e '/^filter_defaults:/d' "$RUN/target.yml" > "$RUN/target-all.yml"
validphys "$RUN/target-all.yml" --no-net -o "$RUN/serial-all" -x physics_agent.tools.native_grouping
python "$ex/dask-report.py" "$RUN/target-all.yml" "$RUN/dask-all"
cmp "$RUN/serial-all/tables/grouped_experimental_covariance.csv" "$RUN/dask-all/tables/grouped_experimental_covariance.csv"
```

一个显式 loopback scheduler、一个 client、一个计算线程且一名 worker。测试保留串行与 Dask 的输出和实际启动耗时。原内部 cuts 对象在已装 distributed 的 worker 反序列化后触发递归错误，保留该失败。仅加 `--parallel` 会走 `Client(threads_per_worker=1)`，自动 worker 数与内存未受控，因此本轮没有调用。构建 conda 包、上传合作组服务器和加速结论也没有得到执行验证。[NNPDF 并行教程](https://docs.nnpdf.science/tutorials/reportengine_parallel.html) · [Dask Client](https://distributed.dask.org/en/stable/api.html#distributed.Client.register_plugin)
