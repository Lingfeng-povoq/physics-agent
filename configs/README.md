# PDF 研究配置

`study.example.json` 只是外层研究任务的字段草案，不具备执行语义或正式 schema。
其中 `physics.domain` 已确定为 `parton_distributions`；其余 `null` 和空列表表示待指定，不构成默认物理设定。

- `pdfs` 分开记录来源类别、接口格式、资产引用、版本/哈希和成员及误差约定；第一项仅为待填写的条目。
- `physics` 记录任务涉及的物理约定、x 网格、Q（GeV）、味道与理论设置引用。
- `data` 与 `theory` 引用所需的数据、cuts、协方差和计算资产。
- `execution` 选择能力匹配的后端，并引用固定版本的原生 runcard。
- `validation` 与 `outputs` 规定验收条件和产物。

NNPDF 的 validphys/n3fit 输入仍使用其原生 YAML runcard。此 JSON 不可直接传给它们，也未实现自动转换或执行。

首次实现任务时，应收紧字段类型与必填规则，验证来源和后端兼容性。内部资产的真实路径在本地解析；密钥及私有 PDF、数据和运行产物不写入共享任务示例。
