# PulseSpec 实验完整性复核

## 结论为 WARN

独立只读复核使用 GPT-5.6 Luna，推理强度 xhigh。原指定的 GPT-5.5 不在可用列表。审查范围为 [4fac67b](https://github.com/LUOseu/spec-omni/tree/4fac67bbe2c520e29b8e71d4eddba652e642d1b0) 及[当时的执行记录](EXPERIMENT_TRACKER_20261227_211705.md)。复核人员重建了离线汇总，未重新运行加速器实验。

| 检查 | 结果 | 依据和边界 |
|---|---|---|
| A 参照来源 | WARN | `src/pulsespec/lut.py:25-34` 和 `src/pulsespec/audit_lut.py:100-145` 使用解析分布。原始文件如 `docs/audits/hf/17.json:28-52` 缺少独立的来源分类。语音串行解码仅作软件参照。 |
| B 指标分母 | PASS | `src/pulsespec/law.py:33-72`、`src/pulsespec/audit_lut.py:145-172`。计数和支持集可核对，各引擎草稿计数口径分开。 |
| C 文件和数值 | PASS | `scripts/auditor_report.py:63-124` 和 `scripts/check_registry.py:49-83`。172 份记录、5 组实测反例和 2 组人工反例可复算。M1a 和 M3b 当时仍在进行。 |
| D 指标覆盖 | WARN | `src/pulsespec/audio_bench.py:473-495` 计算了分组结果、吞吐和区间。审查版本的 `scripts/auditor_report.py:546-561` 只展示部分指标。 |
| E 范围 | WARN | `docs/AUDIT_REPORT.md:121-177,188-247,263-306,389-425`。流式测试固定文本，开发集只有两条录音，部分记录没有权重摘要。 |
| F 类型 | 已分类 | QA 使用数据集标签，查表和槽位表为构造目标，串行解码为同模型参照，HTTP 时间来自真实部署。未进行人工听评。 |

## 复核后的跟进

保留原始判定。补充[按文件的来源清单](../docs/audits/provenance.json)、[权重摘要](../docs/audits/checkpoints.json)和开发集的聚类区间、每秒正确数、分组时延。事后计算的权重摘要单独标注。新运行的检查和新增记录需要另行复核。

C1 只支持报告列出的合同、样本量和模型。C2 只支持指定精度、设备和输入上的观测结果。不能据此推断说话人相似度、普遍无损或生产环境的加速比。
