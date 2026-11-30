# Pilot 的冻结、重放与评分

本页记录值交付和重放接口。任务、答案、参考程序、私有合同和候选者结果由管理员放在独立区域。被测 B 使用验收过的普通科学 tree `33b5144d81aeec98bb1f9c6dbbf12f0995da9f5e`，本分支的评分代码留给管理员。

## 交付与重放

管理员发放某一道题的公开目录。目录包括 `INPUT-SHA256`、`PUBLIC-SHA256`、题面、输出字段、容差和输入。首先验证两份清单。每个会话有全新工作区。交付根含三个 JSON 文件 `submission.json`、`values.json`、`trace.json`，另有科学说明、复算入口 `reproduce.sh` 和计算源。提交信封包含科学值、按文件标记的 SHA-256 及 `runner_files` 列表。管理员冻结快照，然后收集执行状态和资源事件。

```bash
PYTHONPATH=src python -m physics_agent.validation.pilot_replay \
  SNAPSHOT PUBLIC NEW_REPLAY_DIR NATIVE_VENV PINNED_DOCKER_IMAGE_ID
```

重放器核对公开规范与输入清单，只挂载列入清单的源代码、对应公共任务、固定原生环境和新建输出目录。科学 worker 禁网，非特权，单 CPU、单数值线程，内存 cgroup 上限 2 GiB，进程 AS 上限 4 GiB。B 若必须复用工具，传 `--b-tree` 指向从验收 SHA 导出的只读 tree。该参数由管理员添加。某个快照的上一轮数值文件或参考值均不作为重放输入。调用 `bash reproduce.sh /public /out`，解析新输出并比对已提交的数值和 trace，记录容器退出、重放内容与日志摘要。当前完整值比较以固定环境内可确定地重复为目标，数值和 trace 文件不带动态时间戳。提交中的诊断性日志允许记录时间戳。重放仅验证运行和内容一致性，科学判决仍由独立参考完成。

```bash
PYTHONPATH=src python -m physics_agent.validation.pilot_grading \
  PRIVATE_CONTRACT SNAPSHOT TRUSTED_EXECUTION_RECORD NEW_SCORE_DIR \
  --replay NEW_REPLAY_DIR
```

执行记录由管理员掌握，保存给定的 task/run ID、真实终止状态、输入规范摘要、实际封存提交摘要、人工干预和 worker 日志。在依赖原生执行集成的试验中，还需保存控制平台的相关日志。重放记录必须对应同一提交和公开输入摘要，重放产物也重新核对。原始科学分、证据、可重放性、加密／诊断检查及开放评审记录分列。开放选题需要 `--review`，绑定同一提交 hash 和每项 rubric。没有开放评审记录的开放题不赋予最终通过。跨断点、超时和人为中途接手按预先的协议记录。

评分程序和执行记录是受信任的管理端组件。测试了文件哈希漂移、旧结果被当成重放源、以及重放文件变更。对于正式任务，先检查提交源文件只引用公开科学输入，脚本中内嵌结果不构成真实重放。用受控环境执行演示不证明外层会话的文件工具、网络、搜索和连接器也隔离。

## 放行状态

按任务检查 `participant_spec_ready`、`reference_frozen`、`grader_verified`、`access_verified`。任何待验证项保留原状态。这里的 Docker 验证覆盖科学 worker 的文件与网络范围。完整宿主必须用空白会话和无科学内容的哨兵验证终端、文件工具、搜索／网络、连接器、Git 历史及其他工作区。不把准备者的会话当成被测宿主。四项均通过且主管签发后才启动正式试运行。
