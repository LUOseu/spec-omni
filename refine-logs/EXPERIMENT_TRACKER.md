# PulseSpec Auditor 执行记录 · 2026-12-27

[原音频工作执行记录](EXPERIMENT_TRACKER_20261227_151600.md) · [本轮计划](EXPERIMENT_PLAN_20261227_174922.md)

| 编号 | 任务 | 状态 | 记录 |
|---|---|---|---|
| M0 | 安装、自检、负对照、CI | DONE | Python 3.12 无依赖 wheel，独立 CPU 回环，见 tests/test_audit_*.py |
| M1 | 多引擎完整路径检验 | IN_PROGRESS | 旧版 vLLM 计数单独复算，本轮新实验使用独立记录 |
| M2 | Qwen3.5 槽位表与 CodePredictor | IN_PROGRESS | 槽位表 CPU 重载通过，残差验证待运行 |
| M3 | 音频服务 | PENDING | 需空闲 GPU 与模型 |
| M4 | 语音流 | PENDING | HTTP 与 WS 回环只验证协议 |
