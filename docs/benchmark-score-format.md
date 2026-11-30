# 结构化评分格式与简易评分器

管理端可用标准库评分器检查小型提交。这一入口只读冻结合同、数据快照和独立执行记录。先封存快照，终止写入并在管理端以只读方式打开；代码内拒绝未规范路径和符号链接。大文件的归档和原生重放由审计流程处理。评分进程不会执行被测代码。若需重跑被测计算，应在另一无参考答案的隔离 worker 中按冻结命令重放，再把结果写入管理端记录。

```bash
python -m physics_agent.validation.submission_score \
  ADMIN/contract.json SNAPSHOT ADMIN/receipt.json ADMIN/new-score.json
```

## 输入

- 管理员合同 `schema_version=1`、`task_id` 和 `reference_status`。状态为 `frozen`、`frozen_demo` 或 `reference_pending`。已冻结合同含 `replay_required`、必需文件相对路径数组 `artifacts`，以及 `checks` 列表。每项有唯一 `id`、`kind`（`equals` 或 `numeric`）、`path`（从 values 起的对象键数组）、`expected`、`category` 和 `required`。纯量或同形数组的 `numeric` 使用每元素 `abs(actual-expected) <= atol + rtol*abs(expected)`。点轴、成员轴、单位和科学声明可用明确的 `equals` 检查，数组位置和 JSON 类型保持严格。
- 会话提交 `SNAPSHOT/submission.json` 有 `schema_version`、`task_id`、`values` 与 `artifact_sha256`。最后一项为文件到 SHA-256 的映射。所有数组显式绑定对应轴。数值报告证据、日志、图表等由每题合同列出。小型 JSON 上限 4 MiB。
- 管理员独立记录 `schema_version=1`、`task_id`、随机分配的 `run_id`、采集的 `submission_sha256` 或 null、`termination`（`completed`、`asset_error`、`execution_failed`、`time_limit`、`resource_limit`、`not_started`）、`replay`（`passed`、`failed`、`not_run`）和有时刻的 `interventions` 列表。评测方生成这些字段；被测版本不设置信任状态。证据哈希通过后，还需要适当的数值交叉检查和语义复核。

未来 pilot 的同一记录可附上 `environment`（镜像、commit、权限清单哈希、资产哈希）、`allocation`（匿名组别、题、重复、顺序）、`costs`（各类 wall、CPU、RSS、token 等带单位或 null）、`actions`（公开来源、skill 阅读、调用及证据位置）、`events`（基础设施与时间序列）。在解盲前评分不读取组别。

原型 D01/D02 坚持冻结定义，转换表为空。未来某题接受单位或等价轴转换时，由评测方独立规范化，保留原始提交及摘要、转换规则、转换后的数值和日志。示例是同质量节点以 $2M$ 在 $dL/dM^2$ 与 $dL/dM$ 间换算，或显式标号协方差的双轴置换。转换规则必须与该题合同一起封存。原型没有把这类转换假装成已实现的自动评分。相异的中心定义或协方差模型按科学定义差异处理。

## 输出和判决

主要字段包括 `execution`、`science`、`evidence`、`reproduction`、`autonomous_science_success`、`checks`、`artifacts` 和 `failure_categories`。报告保存输入各方的摘要，并给出逐项实测值、缺少项、误差、允许范围和部分完成情况；数值误差超过门限时报告失败轴位置。参考待建时返回状态 `not_scored` 和成功值 null。退出码 0 表示主门槛通过，1 表示判定未通过，3 表示参考待定；管理员合同或记录错误是工具配置错误。

在预算内完成、必须检查全过、必需证据完备、按合同重放且没有人工干预时，记为自主科学成功。科学仍可独立通过而证据或自主性失败。用机器字段标示资产/环境、执行、科学定义、数值/统计、结论不一致、证据不足、重放、预算与人工介入。结构化声明只填写可验证结论和适用范围，原型将其与冻结的验收项比对。正式题涉及科学选择时，具体独立数值检查与预写 rubric 另由管理员保存。

两道演示使用解析积分与独立分数线性代数作为参考。提交路径分别用 Simpson 数值积分和浮点 Cholesky，并由管理员回算两条路径的落盘计算记录。错误算法可以稳定重放，因此重放通过与科学通过在不同字段。原型未验证一般任务的语义日志、所有研究分支和大型产物的重放。
