# Spec-Omni · 多模态推理优化

[English](README.md) · [音频 Token 交互演示](docs/audio_tokens.html) · [RL 策略演示](docs/bandit_demo.html) · [SGLang 复现指南](docs/SGLANG.md) · [语音加速报告](docs/pulsespec.html) · [实验解读](docs/NOTES.zh-CN.md)

**同一段会议录音被连续追问时，怎样让用户更快听到正确的回答？** Spec-Omni 把这个问题分成两个可以独立验证的环节。

- **听懂录音。** 在 SGLang 中压缩 Qwen3-Omni 的音频表示，用相同的问题比较答错了哪些细节、首字延迟和每秒正确回答数。压缩前后还要检查缓存能否正确复用。
- **读出回答。** 通过分段 CUDA Graph 加速 Qwen3-TTS，并逐条检查生成结果。假如语音内容变了，报告会单独记录差异，停止计算配对加速比。

两个环节目前分别评测。Python 包与命令行沿用 `pulsespec`。

| 技术方向 | 实测结果 | 验证范围 |
|---|---|---|
| Qwen3-Omni 音频理解 | 一段 110.925 秒录音从 1,442 个音频 Token 压到 721 个，三次分块读取均与参考张量一致 | [真实音频编码器与 SGLang 嵌入缓存，CPU](docs/audio_cache.json) |
| Qwen3-TTS 语音生成 | 预热后单请求 5.03× 加速，24/24 组输出一致 | [RTX 3090 整句合成](docs/V02_RESULTS.md) |
| Gated DeltaNet 混合状态回滚 | 相对完整快照，3090 和 A6000 上中位加速分别为 1.88× 和 2.18× | [Triton 算子微基准](docs/RESULTS.md#isolated-gdn-verify-and-commit) |

## 都压到 185 个位置，还能听懂同一个细节吗？

第二段录音长 56.925 秒。第 1882 题问故事中的人物是靠什么认出对方的。完整输入有 740 个音频位置，模型选对了。在只保留 185 个位置时，等距采样和 Triage 改成了错误选项，相邻合并仍选对。

| 两段录音，共 7 题 | 保留 100% | 保留 75% | 保留 50% | 保留 25% |
|---|---:|---:|---:|---:|
| 等距采样 | 5 | 5 | 5 | 3 |
| 相邻合并 | 5 | 5 | 5 | 5 |
| Triage 一级筛选 | 5 | 5 | 5 | 4 |

表中是答对的题数。只看题面也能答对 4 题。这里用真实 Qwen3-Omni 在 CPU 上比较首个位置的选项分数，样本很小，只作为回归检查。[逐题结果和测量边界](docs/SGLANG.md) · [下载交互演示](docs/audio_tokens.html?raw=1)

[SGLang 补丁](patches/sglang-1.0.1.patch)在调度前缩短占位符，在编码后按录音独立压缩特征。训练脚本可以利用三档预算下的问答结果学习预算选择。在第一段录音上，保留 50% 时，按 BF16、无前缀共享估算，逻辑 KV 容量少约 67.6 MiB。双卡服务的首字延迟和吞吐仍待实测。

另有一份[独立的 SGLang 修复补丁和回归测试](docs/upstream/sglang-omni-audio.md)。原版在拼接不同宽度的音频特征时会报错，两个排列顺序均可复现。修复后两段真实录音可一次送入音频塔。

<a href="docs/audio_tokens.html"><img src="docs/audio_tokens.zh.png" width="720" alt="在第二段录音中保留 25% 音频位置时的逐题变化"></a>

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/test_omni_evidence.py
python scripts/view_audio_tokens.py docs/audio_tokens.json --out /tmp/omni.html --qa docs/audio_qa50.json docs/audio_qa25_75.json
```

[实验与部署指南](docs/SGLANG.md) · [数据划分](docs/AUDIO_DATA.md) · [自适应预算](docs/AUDIO_BUDGET.md) · [服务压测](docs/AUDIO_BENCH.md)

## 一段音频值得保留多少 Token？

[交互式策略梯度实验](docs/bandit_demo.html)允许调整模拟信息密度，观察三档动作概率和置信度回退。训练器复用同一问题在 50%、75%、100% 预算下的配对回答，优化 Token 成本，并约束完整输入答对、压缩后答错的问题比例。支持枚举动作的精确梯度和 REINFORCE 采样，部署时按录音稳定选择，方便复用前缀。

演示使用 **1,200 个合成场景**。在这次合成校准中，监督学习比两种策略梯度方法更省 Token。真实音频问答上的表现仍待验证。另提供 [SGLang 分组采样与奖励审计](docs/AUDIO_ROLLOUTS.md)，可独立测试多候选生成吞吐。两条路径都冻结主模型。

```bash
python -m pip install -e '.[audio]'
python scripts/bandit_demo.py --out .scratch/rl-demo
```

[训练目标与复现](docs/AUDIO_RL.md) · [策略梯度实现](scripts/train_bandit.py) · [采样与可验证奖励](scripts/audio_rollouts.py)

以下是 PulseSpec 0.2 的语音与投机解码实验，需与 SGLang 使用独立环境。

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
