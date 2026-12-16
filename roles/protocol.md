# 宿主如何代派与收回研究任务

宿主掌握授权、身份、可见范围、计算预算和真实运行状态。PDF Agent 负责核对声明、冻结文件和记录决定。协议不要求特定平台，不执行任务包中提供的脚本。发送任务前先确认当前研究允许委派。

## 建立任务

用[案例命令](cases.md)准备数值任务，或运行 `physics-agent review issue task.json --study runs/reviews --input source.txt`。`--input` 可重复，每个文件使用唯一的简单文件名。下面是一份文献任务。具体科学问题可以修改，角色长期定义由 `physics-agent roles literature` 提供。

```json
{
  "id": "table-definition",
  "parent_id": "global-study",
  "coordinator": "lead",
  "role": "literature",
  "question": "Which covariance defines the published comparison?",
  "required": ["read_sources"],
  "deliverable": "Cite the paper version, table, section and exact convention.",
  "stop": "One source check. Report missing material without guessing.",
  "minimum": "scientific",
  "allow_general": false,
  "max_attempts": 2
}
```

一个研究目录内，同 ID、任务内容、输入及主结果复用现有记录。内容变化须另取 ID。文件名仅使用 ASCII 字母、数字、点、连字符和下划线，以字母或数字开头。每次 `reserve` 消耗一个派工名额，包括未能启动的尝试。科研预算、时间上限和资金上限由宿主执行。

- `RUN/packet/request.json` 包含长期角色、具体问题、工具要求、停止条件、输入散列和 `request_sha256`。任务包中另有 `inputs/`。只交付该包的只读副本和本次 `attempt`，输出写到包外。
- `RUN/reference.json` 留给协调者。自定义数值任务通过 `--reference` 提交非空嵌套对象。整数要求完全一致，浮点数按 `rtol=2e-7`、`atol=1e-8` 比较，键集合须相同。只在该容差适用时使用。无数值参考的任务由协调者提供有来源的独立判读。
- `RUN/workflow.json` 保存任务、实际尝试、意见、事件摘要和决定。`physics-agent status RUN` 会复查任务包、主结果和记录摘要。工作区内采用本地文件锁与原子写入。摘要用于发现意外改动，身份和访问控制须由宿主保障。

## 委派

把宿主实际具备的能力写入 `host.json`。只列当前可调用、获准使用的角色和能力。下例是共享目录下的文献审查。

```json
{
  "mode": "delegate",
  "roles": ["literature"],
  "capabilities": ["read_sources"],
  "read_only": true,
  "visibility": "shared",
  "isolation_evidence": null
}
```

`physics-agent review probe RUN host.json` 只做能力匹配。若已允许通用执行者回退，宿主可声明 `roles=["general"]`，所有所需能力仍需满足。宿主按下表提交 `physics-agent review record RUN event.json`。每条事件都包含唯一的 `event_id`、当前 `request_sha256` 和 `action`。除 `reserve` 外均需附上 `attempt`，值为对应 `reserve` 的 `event_id`。

| action | 额外字段 | 实际含义 |
| --- | --- | --- |
| `reserve` | `host` 对象 | 先落盘。仅当 `changed=true` 且 `status=reserved` 时派工一次 |
| `started` | `actor`、`run_ref` | 宿主确认实际启动，保留真实身份和可核验的运行引用 |
| `unavailable` | `reason` | 预留后未能启动。预检不合格则由 `reserve` 直接记录不可用 |
| `cancel` | `reason` | 请求取消，等待宿主确认 |
| `stopped` 或 `failed` | `reason`、`costs` | 已确认停止或运行失败，额度内可重新预留 |
| `submit` | `response`、`answer_access`、`costs` | 封存意见，答案可见性取 `visible`、`unknown` 或 `excluded` |
| `check` | `by`，无数值参考时另加 `assessment` | 只有协调者可对照证据 |
| `decide` | `by`、`disposition`、`reason` | 协调者可采纳 `adopt`、保留 `hold` 或要求修订 `revise` |

`costs` 包含 `seconds` 和 `tokens`，缺测填 `null`。相同事件重投返回 `changed=false`，旧 ID 换内容会报错。预留后失联，先凭原请求在宿主查实实际启动与存活状态。已启动时重连原任务，不明时保留当前状态，避免重复开销。已提交的结果需完成核对并裁决，修订意见使用新任务 ID，关联原任务。

## 交回意见

`response` 包含 `request_sha256`、`attempt`、`method`、`finding`、`limitations`、`tools`（工具名到版本）和 `evidence`（非空对象）。实际执行者、费用与可见性由宿主单独填报。统计及演化两个内置案例可用 `physics-agent review solve PACKET --attempt try1` 直接生成计算回执。外部科研审查者还需核查定义并说明自己的判断。其他角色由宿主提供相应的执行者与工具。

文献等定性任务的 `assessment` 包含 `outcome`（`supported`、`disputed` 或 `unassessed`）、`source` 和 `verification`。协调者须实际查阅证据并说明如何核对。数值任务固定调用程序校验，不能以人工同意覆盖差异。

| 最低要求 | 满足条件 |
| --- | --- |
| `self` | 自检即可。执行者与协调者相同时最多计为自检 |
| `technical` | 另一数值进程复算，或更高审查等级 |
| `scientific` | 宿主确认另一位科研审查者完成独立判断。共享或未知可见性记开放审查 |
| `blind` | 科研审查另有宿主隔离凭据，`visibility=isolated` 且 `answer_access=excluded`。须隔离先前答案、对话、主分析、可泄露答案的目录和历史评分，先封存再揭盲 |

`mode` 分为 `self`、`process` 和 `delegate`。单独启动数值进程只能使用 `process`。宿主对声明负责。`review prepare` 默认最低要求为 `self`，需独立审查时明确传 `--minimum scientific` 或 `--minimum blind`。要求未达到或证据不一致时保留回执，禁止采纳。即使满足要求也必须另行裁决，决定只对该项问题有效。

命令返回码 0 表示请求已处理，1 表示能力不足、运行失败或核对未达要求，2 表示输入或状态冲突。实际是否启动、是否达到复核要求和是否采纳，分别读取 `attempts`、`review_satisfied` 与 `decision`。完整的事件顺序和失败注入见[协议测试](../tests/test_handoff.py)。
