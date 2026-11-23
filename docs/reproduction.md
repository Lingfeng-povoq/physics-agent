# 首次科学复现记录

执行日期：2026-11-23。项目版本：0.2.0.dev0。Linux x86_64 / Python 3.12.14 / NNPDF 4.1.6 / LHAPDF 6.5.6。这里记录真实计算；软件环境和数据完整性记录由每次运行的 manifest 与 JSON 证据保存。

## A. 有定量验收的论文基准

文献：[An open-source machine learning framework for global analyses of parton distributions](https://arxiv.org/abs/2109.02671v1)，图 3.2 给出 runcard，图 3.3 给出数值表与 replica χ² 分布。[图 3.3 原图](https://arxiv.org/html/2109.02671v1/vpreport.png)是本任务的数值参考。

问题：在论文给定理论设置下，公开 NNPDF3.1 NNLO PDF 对 ATLAS 8 TeV W+jet 的 16 点数据给出怎样的 χ²？配置为 `configs/atlas-wplus-jet.json`。

| 量 | 论文公布值 | 本次实际计算 | 预设绝对容差 | 验收 |
| --- | ---: | ---: | ---: | --- |
| 中心 χ² | 21.33 | 21.3304396012914 | 0.005 | 通过 |
| 数据点数 | 16 | 16 | 0 | 通过 |
| χ² / 数据点 | 1.333 | 1.3331524750807124 | 0.0005 | 通过 |
| replica χ² 均值 | 21.40 | 21.39802801869156 | 0.005 | 通过 |
| replica χ² 标准差 | 1.117 | 1.1169983178224383 | 0.0005 | 通过 |

容差对应论文显示的小数舍入精度，在验收配置中预先定义。`reference_validation.status = passed`。

### 输入与统计约定

- PDF：`NNPDF31_nnlo_as_0118`，中心成员 0 和 100 个 replicas。
- 原论文数据名：`ATLAS_WP_JET_8TEV_PT`；当前 NNPDF 名称：`ATLAS_WJ_8TEV_WP-PT`，显式选择 `variant: legacy`。
- 原始实验参考：[arXiv:1711.03296](https://arxiv.org/abs/1711.03296)，NNPDF 数据元信息引用 HEPData `ins1635273` version 2。
- `theoryid: 200`、`cfac: [QCD]`、保留全部 16 点。原始实验协方差，`use_t0: false`，没有另加 PDF 或理论协方差。
- 中心理论预测来自 PDF 成员 0；对于强子过程，不把它替换为逐个 replica 卷积结果的平均。
- replica 标准差遵循原生 validphys 的 population 标准差，`ddof=0`。

χ² 采用实验协方差的二次型。原生 validphys 使用 Cholesky 路径；本项目还以协方差特征分解独立计算中心及全部 replica 的同一二次型。最大绝对差分别为 `9.59e-14` 和 `1.28e-13`。这验证该输入下的计算一致性，不意味着独立验证了上游 QCD 理论。

生成的原生 runcard 另外通过 `validphys --no-net` CLI 执行，导出的五个统计量与本执行器**数值完全相同**。

### 两项必须保留的兼容处理

1. 上游用 `compound/` 目录的存在判断 legacy FK 与新表格式。只提取目标文件而丢失原始空目录会造成误分派和错误的 C-factor 文件搜索。资产准备器现在保留上游目录语义，并有测试覆盖。
2. 现代 validphys 卷积要求显式 cuts mask。为了保持论文 `nocuts` 的全部数据选择，适配器用一个 `True` 规则替换默认规则，随后断言保留索引严格为 `0..15`。空规则列表会回落到默认 cuts，因此不能作为等价替换。逻辑输入仍记录 `nocuts`，实际转换与掩码都写入产物。

早期失败运行保留日志，修复后建立新目录；未更改论文数值、协方差定义或 cuts 来获得通过。

**结论范围：成功复现指定数据与理论分析的五项公布数值，没有重新拟合 PDF，也没有复现整篇论文的所有分析。**

## B. NNPDF4.0 与 NNPDF3.1 的部分分析复现

文献：[The Path to Proton Structure at One-Percent Accuracy](https://arxiv.org/abs/2109.02653v4)，§5.2.1、图 5.2–5.3。目标是执行相同类别的 PDF 中心值与不确定度比较。配置为 `configs/nnpdf40-vs31.json`。

使用 `NNPDF40_nnlo_as_01180` 与 `NNPDF31_nnlo_as_0118` 的公开 100-replica ensembles，NNLO、Q = 100 GeV，味道为 u、ubar、d、dbar、s、sbar、c、g。x 从 1e-4 到 0.9 的 121 点对数网格，加上精确的 0.001、0.01、0.1 检查点，合计 124 点。

真实输出包含 1,984 行 PDF 表、归一化比较图、相对误差图、成员元数据和哈希。计算量为 `x*f(x,Q)`；中心值使用成员 0，标准差和 15.87/84.13 百分位带均由原生 validphys 提供。在 3 个成员、7 个 x 位置和全部 8 个味道上直接调用 LHAPDF `xfxQ` 对照，最大差为 0。这是适配接口检查，底层仍使用同一 LHAPDF 库。

另行生成的原生 PDF runcard 也通过 `validphys --no-net` CLI 执行。原生采样网格端点约定与本项目添加检查点后的网格不同；该检查证明 runcard 可运行，不是两张图的逐像素比较。

**结论范围：计算及数值接口检查通过，文献定量验收为 `not_assessed`。** 公开压缩 ensemble 与论文作图 ensemble 不保证完全相同，且未提供原图的逐点参考数据。没有重新训练 NNPDF4.0，不能宣称已完全复现其百分之一精度结论。图中使用固定展示范围，完整数据保留在 CSV。

## 资产与证据

| 资产 | 本次压缩包大小 | SHA256 |
| --- | ---: | --- |
| NNPDF4.0 NNLO | 54,901,149 bytes | `6adff9ed17b71c0476b77342bf0295b300e7fa76332b6993ef678228a7d41eae` |
| NNPDF3.1 NNLO | 43,193,739 bytes | `17035bb64f103f8eb362b9c5ac49281e2fabe0418d0256236b7cb9d6ab9e82af` |
| theory 200 | 2,811,965,233 bytes | `4b8acfb9fc2b8c73934bb04fc052c893e19a3f18ea69861d5c80a25c974f106b` |

任务配置包含下载 URL、预期哈希、解压路径和预算。每次运行保存资产收据、PDF 成员哈希、数据族 YAML 与理论卡哈希、上游关键源码哈希、项目源码哈希、版本及任务快照。当前没有将历史拟合环境或所有依赖二进制封装为容器。

最终验收运行标识：

- `atlas-wplus-jet-paper-benchmark-4eb38e5d60`
- `nnpdf40-vs31-pdf-comparison-2be1f2e89a`

12 项轻量测试通过；两个真实科学流程与两次原生 CLI 执行另行完成。执行状态、数值检查和文献验收分别记录。对新任务必须建立其自己的科学验收条件，不能沿用本例通过状态。
