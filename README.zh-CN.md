# PulseSpec 0.2

[English](README.md) · [交互报告](docs/pulsespec.html) · [实验解读](docs/NOTES.zh-CN.md) · [全部实测数据](docs/V02_RESULTS.md) · [0.1 归档](docs/RESULTS.md)

Qwen3-TTS 加速插件、真实推理引擎采样审计，以及面向 Qwen3.5 和 Ora 的混合状态回滚。核心审计命令只需 Python 3.10 以上版本。

## 在 3090 上，75.52 秒音频用 18.25 秒生成

同一台 RTX 3090，Qwen3-TTS 0.6B CustomVoice，BF16。8 条中英文提示各跑 3 个随机种子，三条路径轮换执行。逐一比对码本、波形、停止 token 和最终 CUDA 随机数状态。

| 路径 | 总耗时 | 实时因子 RTF ↓ | 快于播放 | 输出一致 |
|---|---:|---:|---:|---:|
| 官方 qwen-tts 0.1.1 | 91.86 秒 | 1.216 | 0/24 | 参考 |
| 仅捕获残差预测器 | 35.88 秒 | 0.475 | 24/24 | 24/24 |
| **分段捕获外层 Talker 和残差预测器** | **18.25 秒** | **0.242** | **24/24** | **24/24** |

同批输入预热后约 **5.03×** 加速。计时从文本处理到波形输出，包含采样，不含模型加载和初次捕获。RTF 为合成耗时除以音频时长。它反映整体生成速度，无法保证首包延迟或并发性能。[原始记录](results/v02/tts-routes.json)

外层 Talker 占残差加速后约六成时间。我们把注意力之间的固定计算录进 CUDA Graph，让注意力仍然读取实际长度的 KV。另一次 12 对采样参数测试中，固定缓存路径 0/12 匹配，分段路径 12/12 匹配。1.7B 在 A6000 上用分段图达到 **4.67×**，24/24 对输出匹配，其中一对达到长度上限。另测 8 种语言设置与两条长输入，20/20 对全部匹配。该扩展测试首条分段图请求含图捕获耗时 4.47 秒。

## 动作投机的负结果

A6000 上的 Ora 9B + DFlash2 使用全部 82 条三路相机留出观测。32-token 推理测试中，前缀重放平均每轮提交 8.75 个 token，与串行逐项一致 60/82，仅裁 KV 为 8/82。动作专用草稿 492 个提案全部被拒。串行解码配合 4K 输出头保持 82/82 一致，但从预处理后的视觉输入到 FSQ 解码仍需中位 524.86 ms。全部观测自然路由都选择推理，动作分支为受控测试，无真机闭环。

## 直接使用插件

准备匹配的 CUDA PyTorch、torchaudio 和 SoX，使用独立 Python 环境。

```bash
python -m pip install -e '.[tts]'
python examples/custom_voice.py --model /path/to/CustomVoice --language Chinese \
  --speaker Vivian --text "窗外下雨了，别忘了带伞。" --out demo.wav \
  --sub-temperature 0.7 --sub-top-k 20 --sub-top-p 0.85
```

已有 Qwen3TTSModel 实例时，先调用 `engine.model.eval()`，再给顺序执行的请求加一层上下文。

```python
from pulsespec.talker import accelerate

with accelerate(engine) as stats:
    waves, rate = engine.generate_custom_voice(
        text="窗外下雨了，别忘了带伞。", language="Chinese", speaker="Vivian",
        do_sample=True, subtalker_dosample=True, subtalker_temperature=0.7,
        subtalker_top_k=20, subtalker_top_p=0.85,
    )
```

同一实例限单线程、单流、无填充的单请求。第一次捕获需要数秒。采样超参不同会按完整参数组合缓存，默认最多四组。生产部署建议固定小范围预设，并在目标设备上先核验输出。详见[采样与计时说明](docs/SPEECH.md)。

## 一分钟审计

```bash
python -m pip install .
pulsespec rtf results/v02/tts-routes.json --candidate segmented
pulsespec demo
python scripts/evidence.py --check
python scripts/release.py --check
python scripts/export_traces.py results/tts-06-bf16.json /tmp/pulse
pulsespec compare /tmp/pulse/upstream.jsonl /tmp/pulse/jacobi.jsonl
```

最后一条会按预期返回 1。第一条提示第 2 帧在码本 9 分叉，参考 ID 为 38，候选 ID 为 1974。索引从 0 开始。自有引擎可按 [JSONL 示例](examples/reference.jsonl) 导出，再用 `compare` 对齐请求。分叉时不输出加速比。

## 真实引擎和全模态实验

- [查表模型](docs/LUT.md)能导出仅 4 个词元的 Llama，通过已知的两步联合分布检查采样。覆盖 HF assisted generation、vLLM n-gram 和本地兼容 OpenAI 的 HTTP 服务。未检出偏移不能证明所有输入上的分布等价。
- [Ora 实验](docs/ORA.md)提供同核串行与整块对照、官方 DFlash2 权重加载、三路真实观测张量回放与 4K 动作头。官方提案词表不含动作 ID，动作专用草稿是实验性扩展。未执行真机控制。
- [昇腾 GELU](docs/upstream/torch-npu-gelu.md)可用 `python scripts/gelu_probe.py --device npu` 单独核验。第二个 notebook 仍为同一软件版本，不代表新版 CANN 的表现。

[原始数据](results/v02/) · [贡献指南](CONTRIBUTING.md) · [Apache 2.0](LICENSE)
