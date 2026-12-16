# 选择恢复入口

先记录失败阶段、旧目录及第一条可定位错误。按实际运行记录决定可以复用的上游，并为新的尝试指定新目录。

| 恢复目标 | 当前入口与边界 |
| --- | --- |
| fit-study 的阶段接续 | [`physics-agent fit resume RUN`](fit-study.md) 核对输入和已完成产物，原候选的新尝试沿用种子。科学筛除按缺额增补候选 |
| 冻结 benchmark 的阶段接续 | `physics-agent status RUN` 后用 `physics-agent resume RUN --repository-root REPO --offline`。检查锁和真实进程、合同及输入哈希、资产和解压文件、科学运行环境和代码签名、各阶段 checkpoint 和产物哈希。已有接受证据时重建报告，受影响阶段及其下游重算。保留旧目录及复用的证据依赖。[控制器说明](resumable-workflow.md) |
| 原生阶段失败后的重放 | [NativeFit](pdf-fitting.md#python-entry-point) 校验原始 runcard、独占锁、前置阶段记录、退出码及声明产物。它会拒绝覆盖已有的失败记录、日志或目的文件。先确认该阶段的完整输入，再在新目录运行相同阶段。重复准备需理论/FK、CommonData、t₀ 和卡。训练需原生 setup 落盘的 `md5`、cuts/矩阵和声明的种子、约束。演化需声明的精确 exportgrid 集合与匹配 EKO。postfit 需已演化成员文件及训练元数据。比较需完整 fit、同名网格及模板的理论资产。若移用已有阶段产物，记录并核对每项输入和哈希。通用 NativeFit 没有自动跨目录导入成功 checkpoint 的命令。 |
| 已保存权重 · 重建预测或重新导出 | 用相同卡、归一化、种子、模型构造和额外输入重建。例如极化 TSR [成员回放](#极化-tsr-的适用入口)，以及 4.7a 的 photon-aware [analyse.py](../examples/qed-fitting/analyse.py)。可生成预测／导出，再在新路径运行匹配的后续验证。 |
| 旧权重初始化一次新训练 | 4.1.6 `n3fit` 已暴露 `load`（单权重文件）或 `load_weights_from_fit`（从 fit 取对应 replica 的权重）。两者互斥，应确认架构和必要额外输入兼容，记录源权重哈希和新任务的配置、优化器及种子。4.8 只核对安装版源码，未启动初始化训练。 |
| 恢复完整训练状态 | 尚无本仓库的实测恢复入口。完整状态需保存并验证 optimizer slots、当前 epoch、学习率和约束调度、早停最佳值与计数，以及随机状态和数据拆分。当需要恢复这些量时，应先有对应的原生 checkpoint 和同 epoch 数值接续证据。 |

## 极化 TSR 的适用入口

该入口绑定 4.7b 原始 runcard、NNPDF 4.1.6 关键源码指纹及理论 41100010 的 QCD 路线。使用 `POLARIZED_EVOL_CMP`、TSR、六输出的原生 dense 单成员网络，匹配原始精度、基底、同一个非极化分母及原训练 seed，无额外光子输入。其它运行先对照模型接口和输入，再验证实际目标和预测。

```bash
# 准备已验证环境、当前工作树的 PYTHONPATH 和本地 NNPDF/LHAPDF 资产。
python examples/polarized-fitting/replay-member.py "$EVIDENCE_47B" "$NEW_MEMBER_OUTPUT" --replica 1
```

`replay-member.py` 路由到 4.7b 的现有 `restore.py`。原生 4.1.6 单成员拆分使用种子 0，所以先用同组权重重建原始导出和 stock TSR 向量，再从 runcard 和原 ID 推导、核对实际训练种子及捕获的 T3/T8。脚本用该原始种子重导出并重算 arclength 和 integrability。产生的 JSON 记录 `derived_from`、原始和校正导出的 SHA256、权重、两组 TSR 目标、元数据及逐点预测。原始训练停止、评分和约束记录随归档保留。4.8 实测了成员 1 的全部 78 个 FK 点。其它三个训练成员的原始恢复保留在 4.7b 证据中。[原生模型生成器](https://github.com/NNPDF/nnpdf/blob/4.1.6/n3fit/src/n3fit/model_gen.py) · [TSR 层](https://github.com/NNPDF/nnpdf/blob/4.1.6/n3fit/src/n3fit/layers/msr_normalization.py)

4.7a QED 的权重回放需要**同一原训练成员**的固定光子输入、源 PDF 映射、前后向 EKO 的基底和尺度以及含光子的动量归一化。FiatLux 的 `xγ`、原生缓存中的 `γ` 及网络的 `xγ` 必须按原接口转换。检查已捕获和已恢复的光子输入，并用匹配 FK 核对保存预测。[QED 恢复说明](pdf-qed-fitting.md#scale-and-density-conventions)
