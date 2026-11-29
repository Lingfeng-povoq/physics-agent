# 科学运行环境

## 已执行的环境

2026-11-23 在 Linux x86_64 上执行：Python 3.12.14、NNPDF 4.1.6、LHAPDF 6.5.6、reportengine 0.32、NumPy 2.5.5、SciPy 1.18.1。完整 Python 包快照见 `requirements-nnpdf.lock.txt`。它记录实际执行版本，不是跨平台二进制锁文件；没有为全部平台解析 wheel 或编译器 ABI，也未锁定包下载哈希。

本次使用 Python venv，从官方 PyPI 安装 NNPDF 和依赖，再从 [LHAPDF 官方源码](https://www.lhapdf.org/install.html)编译 6.5.6。仅执行 CPU 分析，没有训练 GPU 模型。NNPDF 依赖包含 TensorFlow 等组件，安装体积明显大于本项目代码。

4.8 复用既有 WSL venv，以本工作树 `src` 绑定项目代码。包的版本和实际模块路径、独立 Pandoc、上游源码及隔离适配的指纹在 4.8 证据的 `discovery/`。此轮没有重建 `environment.yml` 或执行 conda-build。通过[原生发现入口](native-execution.md)核查现成环境及具体资产。

## 本地安装入口

Linux / WSL 下可使用仓库的 `environment.yml` 建立 Python + LHAPDF 环境，再安装 Python 包快照：

```bash
conda env create -f environment.yml
conda activate pdf-agent
python -m pip install -r requirements-nnpdf.lock.txt
python -m pip install -e .
physics-agent doctor
```

最初的会话环境使用源码编译路线。随后用户提供的本地验收报告确认：仓库基线 `1cb70689cb70427e00754c8471a413ec7b33ba45` 的 `environment.yml` 已用 Micromamba 在 WSL2 / Ubuntu 24.04.4、Python 3.12.16 的新环境中安装成功，完整 benchmark 通过 104/104。该结果来自用户交付的部署报告，不是本会话直接操作其 WSL 得到。已经完成该验收的环境可以继续用于后续工作，无需为此前已解决的安装中断重复部署。

LHAPDF 原生库及 Python 绑定必须安装在当前 Python 能找到的环境中。不要用过时或来源不同的同名 PyPI 包替代原生 LHAPDF。更新本项目的工作流代码可在已激活环境中执行 `python -m pip install -e . --no-deps`，保留原科学依赖。

若用官方源码编译：先建立 Python 3.12 虚拟环境，安装包快照和 Python 开发头文件、C++ 编译工具；在 LHAPDF 源码目录运行 `./configure --prefix=<环境路径> --disable-static`、`make` 和 `make install`，再安装本项目。根据安装路径设置 `PATH`、`LD_LIBRARY_PATH` 和必要的 `PYTHONPATH`。本次宿主的 Python 前缀经过重定位，因此额外修正了 LHAPDF 生成的 `wrappers/python/build.py` 中 `/install/` 前缀的定位；这属于宿主路径修复，没有修改物理代码，正常本地 Python 安装通常不需要。

官方 LHAPDF 6.5.6 源码压缩包地址为 `https://lhapdf.hepforge.org/downloads/?f=LHAPDF-6.5.6.tar.gz`，本次 SHA256：

```text
6b8b7e38dc26a977a24f5a321215b7054c14a4469d04134d70cb93a860eeeea7
```

## 数据与运行资源

`prepare` 下载任务明确列出的资产并检查 SHA256。PDF 比较下载约 98 MB；ATLAS 基准另需 2.81 GB 的完整 theory 200 压缩包，选择性解压约 31 MB 的相关表并保留原始目录。安装环境、下载包和解压缓存还需要额外空间，建议为这两个试验预留至少 10 GB 可用磁盘。已缓存资产可复用。

任务配置限制数值 worker 为 2 个线程、600 秒。下载另有每次请求的读取超时、压缩包大小及解压大小限制；600 秒不包含下载或安装。已准备输入后，首次成功 ATLAS 数值流程在本环境约 7 秒完成；安装和首次下载比这个小型分析耗时得多，不代表全局拟合的资源需求。

`run` 使用本地 loader（`net=False`），避免计算阶段隐式下载未登记资产。运行目录中的 `nnprofile.yaml` 指向实际缓存；不要把带本机绝对路径的 profile 直接当成另一台机器的配置。

## 用原生 validphys 独立运行

每次任务生成 `native-runcard.yaml`。在相同环境中，将 `NNPDF_PROFILE_PATH` 设置为该运行的 `nnprofile.yaml`，并把缓存中的 `pdfsets` 目录与 LHAPDF 安装的 `share/LHAPDF` 目录放入 `LHAPDF_DATA_PATH`，然后运行：

```bash
validphys <运行目录>/native-runcard.yaml --no-net -o <新的原生输出目录>
```

ATLAS runcard 使用明确的全点切选规则，中心 χ² 与 replicas 统计可以独立核对。PDF 比较 runcard 使用同一物理设置；原生默认对数网格端点约定与本执行器添加精确 x 检查点的采样略有不同，因此不把两份图的每个采样位置视为完全相同。

## 分析复现与历史拟合环境

本项目验证的是现代 NNPDF 4.1.6 对指定公开资产的分析结果。若重新训练原始 NNPDF4.0，应从[官方复现指南](https://docs.nnpdf.science/tutorials/reproduce.html)的冻结环境、runcards、数据与理论资产出发；不能把本环境自动视为原始拟合环境。训练种子、replica 数、超参数搜索、训练/验证切分、演化、后处理和拟合诊断都需要额外登记。
