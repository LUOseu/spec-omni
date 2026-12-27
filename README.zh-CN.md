# PulseSpec · 投机解码与多模态推理无损审计

[English](README.md) · [审计指南](docs/AUDITOR.md) · [引擎实测](docs/AUDIT_REPORT.md) · [离线交互报告](docs/auditor.html) · [CI 接入](docs/CI.md) · [回归库](registry/known-regressions/)

PulseSpec 用配对轨迹和已知分布，检查推理加速是否悄悄改变采样结果、漏写循环状态或生成不同的语音码本。

[![Qwen3-TTS 实测。96 帧中有 51 帧分叉，首处位于第 2 帧、码本 9。](docs/codebook-drift.svg)](docs/AUDIT_REPORT.md)

[这次 Qwen3-TTS 贪婪回放](results/tts-06-bf16.json)给每种方法相同的帧输入。CUDA Graph 对照与原实现逐帧一致，Jacobi 验证器在 96 帧中改变了 51 帧。图中数字是每帧首个出错的码本索引，圆点代表一致。样本来自 8 条提示，每条 12 帧。

## 三行跑出第一份报告

在本仓库根目录使用 Python 3.10 或更高版本。核心包只用标准库，无需 GPU、模型权重或 API 密钥。

```bash
python -m pip install .
pulsespec self-test
pulsespec audit-lut --input results/v02/lut-http.json
```

自检应返回 `PASS`，并指出第 2 帧、码本 9 的 **38 → 1974**。最后一条命令复算 4,096 条归档的 vLLM 生成路径。运行 `pulsespec audit-ssm --fault drop-last` 可看到门禁拒绝漏写状态的反例，进程返回 1。仓库名为 `spec-omni`，发行包名为 `pulsespec-audit`，命令为 `pulsespec`。

## 选一个和改动对应的检查

| 想检查什么 | 命令 | 输入与覆盖范围 |
|---|---|---|
| 确定性解码结果 | [`compare`](docs/AUDITOR.md#paired-traces) | 任意引擎的两份 JSONL，按请求 ID 对齐，比较长度、词元、停止原因和可选的严格时限 |
| 投机采样分布 | [`audit-lut`](docs/AUDITOR.md#sampling) | 导入已知分布的完整路径计数，或连接部署了 ABCD 查表模型的 Completions 服务 |
| 混合 SSM 状态 | [`audit-ssm`](docs/AUDITOR.md#recurrent-state) | 部分提交、修正、回滚、结束标记和重建。可导出小型 Qwen3.5 模型 |
| 语音漂移与播放体验 | [`audit-tts`](docs/AUDITOR.md#speech) | 帧 × 码本轨迹、HTTP 或 WebSocket 原始 PCM 流、离线到达记录。报告首包分位、实时因子、卡顿和并发吞吐 |
| 音频缓存键冲突 | [`audit-cache`](docs/AUDITOR.md#media-cache-keys) | 对比同一批录音在两种策略下实际生成的键，检查同预算复用与跨预算隔离 |
| 把检查接入 CI | [`pulsespec-action`](docs/CI.md) | 在 GitHub Actions 中运行轻量门禁，失败时保留 JSON 报告 |

**默认的 LUT 和槽位表只检查本地模拟。** 远端是否真的执行了投机验证，要另查引擎计数。统计检验未拒绝目标分布，只对这组模型、参数与样本量有意义。PCM 字节无法反推出码本位置。

## 检查自己的引擎

每个已完成请求写一行。文本用一维整数数组，语音用每帧等宽的二维数组。两份文件里的请求 ID 必须一一对应。索引从 0 开始。

```json
{"id":"turn-17","tokens":[[21,52,13],[22,78,2]],"stop":"eos","ms":44.2}
```

```bash
pulsespec audit-tts src/pulsespec/fixtures/upstream.jsonl src/pulsespec/fixtures/jacobi.jsonl
```

这条反例会返回 1。退出码 0 表示所选检查通过，1 表示分叉、超时、拒绝原分布或证据不足，2 表示输入无效或请求失败。即使词元相同，超时也会让门禁失败。输出不一致时不报告配对加速比。

## 实测、插件与复现

在仓库根目录运行 `python -S scripts/reproduce_audit.py`，一次核对采样、状态、语音、缓存和历史记录。要采集新结果，参阅[实测配置指南](docs/REPRODUCTION.md)。

- [引擎体检报告](docs/AUDIT_REPORT.md)和[原始记录](docs/audits/)包含路径统计、语音分叉、真实流式回放与音频压缩对照。[回归库](registry/known-regressions/)分别标明实测问题和人工注入故障。
- [音频输入压缩](docs/SGLANG.md)在 KV 分配前缩短 Qwen3-Omni 音频跨度。独立安装 [SGLang 插件](plugins/sglang/)或 [vLLM-Omni 实验插件](plugins/vllm-omni/)。[MMAU 千题实测](docs/AUDIT_REPORT.md#mmau-test-mini-on-a-single-gpu)中，TETRIS 前置信号首轮保留 50% 时，44 题从对变错，36 题从错变对。
- [Qwen3-TTS 分段图](docs/SPEECH.md)保留为单流参考实现。[归档的 5.03×](docs/V02_RESULTS.md)来自 24 个预热后的顺序请求，输出均匹配，未包含首轮捕获和并发服务。
- [混合解码器](src/pulsespec/hybrid.py)和 [GDN 算子](docs/RESULTS.md#isolated-gdn-verify-and-commit)可用于状态诊断。[Ora 与策略实验](experiments/)保留完整历史记录与负结果。

[复现协议](docs/METHODS.md) · [历史报告](docs/pulsespec.html) · [贡献指南](CONTRIBUTING.md) · [Apache 2.0](LICENSE)
