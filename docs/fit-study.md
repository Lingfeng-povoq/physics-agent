# 从研究配置启动真实拟合

`physics-agent fit` 通过 [NativeFit](pdf-fitting.md) 调用 NNPDF 4.1.6。当前已实测 Linux CPU、非极化 QCD、真实数据、单个实验误差组、内部 cuts、实验 t₀ 拟合与采样矩阵、保存伪数据和权重、EKO、原生 MC postfit。示例为 HERA 318 GeV 的两种束电荷。历史 4.0.3、Theory 200 和 APFEL 由[全球案例档案入口](../examples/nn40-local50/)提供已有结果复核。

## 运行一个研究

在仓库根目录、已激活的[科学环境](environment.md)内执行。`NNPDF_PROFILE_PATH` 指向本地原生配置，`LHAPDF_DATA_PATH` 包含基线集合。预先缓存 Theory 40000001 对应的 FK 和 EKO、完整 `NNPDF40_nlo_as_01180`。可先用 `vp-get theoryID 40000001` 等本地 NNPDF 资源工具准备。运行时使用本地输入。示例卡固定 NLO、αs=0.118、两组实验数据、三类种子和 3500 轮上限。

```bash
python -m pip install -e . --no-deps
physics-agent fit plan examples/fit-iteration-dis/pilot.json
physics-agent fit run examples/fit-iteration-dis/pilot.json --output runs/one
physics-agent status runs/one
```

`plan` 检查配置结构、数值范围和卡摘要。`run` 在新目录冻结配置及原始 YAML，冷加载全部 t₀ 成员，检查原生命令选项、理论、FK、EKO 卡和输入摘要。准备后复算点轴、实验中心、完整拟合协方差、伪数据及训练掩码。准备失败时训练次数为零。控制器只接受已支持的采样与点轴语义。

多副本演示可在第 3 个候选后暂停，再恢复。

```bash
physics-agent fit run examples/fit-iteration-dis/fit.json --output runs/first --pause-after 3
physics-agent fit resume runs/first
python examples/fit-iteration-dis/run_study.py runs/two --round1 runs/first
```

最后一行复用已核验的首轮，调用 `vp-nextfitruncard` 生成新卡，在隔离的 results 目录中完成第二轮、恢复权重及[共同评价](pdf-fit-iteration.md)。从头执行两轮时，单独运行最后一行并省略 `--round1 runs/first`。相同命令重入会核对已完成的拟合，保留每次诊断。比较结果在 `comparison/编号/output/comparison.json`。稳定性判据与逐点插值诊断分开列出。

## 修改科学任务

复制[试跑配置](../examples/fit-iteration-dis/pilot.json)和原生 YAML。`runcard` 相对 JSON 解析。修改 YAML 后用 `sha256sum` 更新 `sha256`。指定新的集合名和研究目的，核对理论 ID、阶数、αs 及 t₀。更改科学条件应另开运行目录。不同后端、closure、理论协方差、QED 或极化任务按[执行路线](references/execution.md)选择专门入口。

| 配置 | 含义 |
| --- | --- |
| `pool.initial / minimum / maximum` | 首批候选数、最低接受数、最多训练的不同候选数。原生 postfit 保留全部通过者。指定固定池时令 initial 等于 maximum |
| `veto` | 三个原生阈值显式传入全池筛选与最终 postfit。保留收敛和可积性掩码 |
| `resources.workers` | 最多并发的训练进程数。每个 n3fit 固定单核，各用独立目录。其余阶段串行 |
| `worker_rss_mib` | 工作进程树的 RSS 采样预算。串行阶段可用全部，训练时各槽均分。采样无法提供内核级硬限额 |
| `stage_seconds / training_retries` | 每次原生调用的时间上限、每个候选除首次外允许的训练次数。技术失败后由 `fit resume` 使用新尝试目录 |

运行中创建 `RUN/PAUSE` 可让正在训练的批次收尾后暂停。控制器和原生子进程持有同一文件锁。恢复时重读输入指纹、已完成阶段、产物摘要和成员链接。训练中止时保留原 ID、原种子从头重试，已保存权重可用于投影及复算。缺失退出证据的完整产物进入人工核对，退出码 137 本身无法证明内存耗尽。

## 筛选、交付和证据

每批结束后按固定候选池重放原生 `determine_vetoes`。逐个对齐伪数据及掩码，按原生字典序记录全部候选。若缺少 k 个，最多再训练 k 个，再次重算全池。达到上限仍有缺口时保留 `exhausted`，不发布集合。满足条件后演化全池，由原生 `postfit --at-least-nrep` 统一筛选。核对每项掩码、阈值、候选目录和网格链接。

- `workflow.json` 给出状态、实际路径、候选列表、缺额、累计 CPU 秒数和内存采样峰值。`events.jsonl` 记录状态变更。计费按唯一工作进程回执统计，缺失值单列。迭代与事后独立诊断的开销另计。
- `attempts/阶段/编号/` 保留命令、日志、产物摘要、种子、工作进程和退出结果。`pretrain.npz` 保存实验点、完整矩阵和预期抽样。`screen.json` 记录每轮筛选。
- `set_directory` 是已解引用的独立 LHAPDF 目录。`readback.json` 保存成员映射、网格有限性检查、32 个 `xf` 探针及中心和均值之差。16% 与 84% 分位只取误差成员。单成员试跑省略分位数。
- `completed` 仅表示规定的执行、筛选和回读通过。物理解释、外推可靠性和独立审查另行报告。单个候选仅检验执行链路。

`fit` 返回码为 0（完成或按计划暂停）、1（执行失败）、2（配置或目录错误）、3（候选不足）、130（控制器中断）。通用 `resume` 仍服务原有 benchmark。
