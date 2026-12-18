# PulseSpec

[English](README.md) · [实测表](docs/RESULTS.md) · [实验协议](docs/METHODS.md) · [离线交互报告](docs/report.html)

推理加速以后，怎么检查输出有没有变？PulseSpec 能比较两份解码记录，定位第一个分叉的 token 或语音码本，也提供 Qwen3-TTS 加速示例、混合缓存回滚和跨设备精度探针。核心命令行工具只需 Python 3.10 以上版本。

## 先看实测

| 问题 | 观察到的结果 |
|---|---|
| 语音加速后，听到的波形还相同吗？ | 在 RTX 3090 上用 Qwen3-TTS 0.6B 做 8 条中英文提示 × 3 个随机种子的采样，24 对波形哈希全部一致。预热后从文本处理到波形输出的总耗时从 94.54 秒降到 35.65 秒，约 **2.65×**。延长预热后，同样 24 对实测 **2.41×**，均正常结束且波形哈希一致。不含首次加载和捕获。 |
| 并行验证收敛就够了吗？ | 0.6B BF16 的 96 帧都收敛，仍有 **51 帧**和逐步解码不同。在独立生成的 FP32 上下文中为 0/96。实际加速路径保留逐码本因果顺序，用 CUDA Graph 减少调度开销。 |
| 最后一个残差码本重要吗？ | 对 0.6B BF16 逐帧重放，固定其他码本，仅把 cb15 换成上一帧的值，369 次有效替换中有 **6 次**改变了下一步首选。批量整段重算是 7 次。 |
| 回退 KV 长度能恢复 Ora 状态吗？ | Ora 9B 在 A6000 上做 15 次部分提交后再输入纠正 token。相对逐步解码，全词表总变差距离中位数从仅裁 KV 的 0.23036 降到重放的 0.00862。另一组整块验证中，15 个动作候选首选有 1 个和串行不同。 |
| 硬件差异能缩小到单个算子吗？ | 在本次昇腾 910B3 软件栈上，Ora 动作编码器和 CPU 有 10/480 个 ID 不同。把 GELU 换成显式 erf 公式后为 **0/480**。该环境的原生多头注意力回退到了 CPU。 |

[查看数据和分母](docs/RESULTS.md)。样本有限，不能据此推断任意输入的分布等价性。Ora 用的是合成动作历史，未执行机器人闭环，也未评估任务成功率。交互报告直接用浏览器打开，右上角可切换中文。

## 一分钟复现分叉

在源码目录下执行以下命令。无需显卡和模型。

```bash
python -m pip install .
pulsespec demo
python scripts/evidence.py --check
python scripts/export_traces.py results/tts-06-bf16.json /tmp/pulse
pulsespec compare /tmp/pulse/upstream.jsonl /tmp/pulse/graph.jsonl
pulsespec compare /tmp/pulse/upstream.jsonl /tmp/pulse/jacobi.jsonl
```

最后一条会按预期返回 1。例子中第 0 条提示的第 2 帧在码本 9 首次分叉，参考 ID 为 38，候选 ID 为 1974。所有索引从 0 开始。

要检查自己的引擎，参考 [JSONL 示例](examples/reference.jsonl)。每个请求一行，两侧用相同的 `id`，`tokens` 写整数数组或等宽的帧 × 码本数组，`stop` 写停止原因。可选的 `ms` 要么两边全部提供，要么都不提供。使用 `--deadline-ms` 可以检查每个请求的截止时间。分叉时不输出加速比。采样分布可用 `pulsespec law` 对独立完整路径计数做拟合优度检验，见[示例](examples/paths.json)。

## 在自己的机器上运行

- 语音模型需要匹配的 CUDA PyTorch 和 torchaudio，建议安装 SoX。执行 `python -m pip install '.[tts]'`，再用 `python examples/custom_voice.py --model /path/to/CustomVoice --out demo.wav` 生成示例。图捕获需要一次预热，请在同一个上下文中依次处理多个请求。不要跨线程共用已打补丁的实例。
- 混合模型请另建环境，使用 Transformers 5.11.0。`Trial` 将卷积、注意力 KV 和循环状态一起处理。已接受的草稿输入和需要再处理的纠正 token 分开返回。详见[集成示例](README.md#integrate-a-hybrid-decoder)和[测试](tests/test_hybrid.py)。
- 昇腾可先单独运行 `python scripts/gelu_probe.py --device npu`。这个探针无需任何权重。版本信息、对照和限制见[算子复现说明](docs/upstream/torch-npu-gelu.md)。

[完整命令](docs/METHODS.md) · [原始数据](results/) · [贡献指南](CONTRIBUTING.md) · [Apache 2.0](LICENSE)
