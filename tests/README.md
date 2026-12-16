# 验证

完整测试运行 `python -m pytest -q`。下文 44 项描述早期执行与恢复测试。原有 12 项覆盖不合法的物理参数、未实现后端、参考值验收、全点 cuts 适配、理论资产目录语义、内容篡改、归档路径、哈希冲突、缺失输入与子进程超时状态。

14 项控制器测试覆盖：冻结任务/验收器改变时提前失败、全部阶段的完成路径、原生进程退出但证据缺失、验收文件缺失/绑定错误/数值失败/参考失败/缺失指标/无效 JSON、报告失败、超时、用户中断及离线准备分派。超时与中断测试实际启动进程和忽略 SIGTERM 的子进程，检查停止整个受管理的进程组。

新增 18 项接续测试覆盖：原生/报告失败后的恢复、来源证据不被改写、环境/计算代码/资产路径变更的失效传播、项目版本号排除、三个阶段的产物损坏或缺失、四个强制执行起点、顶层状态滞后时读取独立 checkpoint、已有 grade 的结构验证、活动来源锁与子进程、PID 被复用的区分。见 `test_resume.py` 和 [接续实测](../docs/resumable-workflow-validation.md)。

控制器测试对昂贵计算使用明确标记的合成替身；它们验证错误处理，不能证明物理结果。普通测试不下载大资产。真实 W+jet 完整工作流另外执行，调用真实 NNPDF、原生 validphys 和冻结的独立 checker；还执行了环境缺失、离线缓存缺失两个真实失败案例。结果见 [工作流实测](../docs/benchmark-workflow-validation.md)。此前两个分析的物理约定和结果见 [复现记录](../docs/reproduction.md)。

## 全球拟合复核

`tests/test_replica_replay.py` 和 `tests/test_nn40_replay.py` 覆盖合成矩阵、中心缺失、列置换、候选顺序、错误来源、损坏网格、重复成本和失败输出。普通测试无需下载档案。设置下列环境变量后额外运行真实案例与内存故障对照。两份 ZIP 只读，输出写到测试临时目录。

```bash
python -m pip install '.[test,replay]'
PDF_AGENT_NN40_ARCHIVES=/path/to/your/archives python -m pytest -q -rs \
  tests/test_replica_replay.py tests/test_nn40_replay.py
```

详见[案例与输入](../examples/nn40-local50/)。两次独立输出目录中的科学文件必须逐字节相同，带时间戳的清单按输入修订和产物摘要核对。
