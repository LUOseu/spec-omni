# PulseSpec Auditor 执行记录 · 2026-12-27

[原计划](EXPERIMENT_PLAN_20261227_174922.md) · [初始记录](EXPERIMENT_TRACKER_20261227_174922.md) · [实测报告](../docs/AUDIT_REPORT.md) · [可复算数据](../docs/audits/summary.json)

| 编号 | 任务 | 状态 | 记录 |
|---|---|---|---|
| M0 | 安装、自检、负对照和 CI | DONE | Python 3.10、3.12、3.13，纯标准库核心。5 项实测回归和 2 项人工控制见[回归库](../registry/known-regressions/) |
| M1 | 多引擎路径检验 | DONE | Transformers 5.11.0、vLLM 0.11.0、SGLang 1.0.1、llama.cpp b13368。每组 3 个种子、各 4096 条路径。另有 [48 张 HF 处理器直方图](../docs/audits/hf-contracts/) |
| M1a | 新版 vLLM 复测 | DONE | 0.36.0 的[六组路径](../docs/audits/vllm-current/)均通过两种粒度的检验。另有 [4 组双槽位诱导](../docs/audits/ssm/vllm-ngram.json)，24 轮含 2 轮部分接受。两次失败的预热见[说明](../docs/LUT.md#eight-token-control) |
| M2 | Qwen3.5 状态与 CodePredictor | DONE | [槽位表](../docs/audits/ssm/)与[分段图](../docs/audits/segmented/)。串行控制匹配，每张设备 BF16 的 56 次完整请求验证在首次分歧时中止。FP32 对照的 56 次均匹配。均限制为 12 帧 |
| M3a | Qwen3-Omni 入图、复用和开发集 | DONE | 7 道开发题在原生和完整路径下回答与停止原因一致。单卡加主机卸载，24 次启动共 168 个请求。[缓存](../docs/audits/processor-after/)验证另用 vLLM-Omni 0.34.0 真实 CPU 处理器 |
| M3b | 16 条独立录音的 50 道问答和 MMAU mini 全量 | IN_PROGRESS | 输入及摘要已验证。首次扩展服务在启动阶段检测到另一进程，未计入性能数据。只在空闲设备上继续 |
| M4 | 真实流式语音 | DONE | [SGLang-Omni 0.3.0](../docs/audits/omni-speech/)四次部署 1280 个预热后请求，另有 [faster-qwen3-tts](../docs/audits/fast-stream/) 单实例串行服务 80 个请求。受共卡干扰的初测只用于重复性诊断 |

所有下游测量均按具体设备和版本报告。媒体键对照未进行下游 KV 读写验证。固定输入音频按字节比较，不据此判断听感或说话人相似度。未把 Bandit 升级为推荐策略。
