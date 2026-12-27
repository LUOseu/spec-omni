# Spec-Omni · Qwen3-Omni 音频压缩实验

[离线交互演示](audio_tokens.html) · [原始选择位置](audio_tokens.json) · [缓存检查](audio_cache.json) · [训练](AUDIO_BUDGET.md) · [压测](AUDIO_BENCH.md) · [数据集](AUDIO_DATA.md)

## 目前能复现什么

从 [AudioMarathon](https://huggingface.co/datasets/AudioMarathon/AudioMarathon) 的逐篇元数据重建两段录音，用 Qwen3-Omni-30B-A3B-Instruct 的真实音频编码器提取 2,048 维特征。模型版本为 `26291f793822fb6be9555850f06dfe95f2d7e695`，以严格模式加载音频塔 525 个张量。原始 BF16 权重转为 CPU FP32 运行。下表每一格均验证了等距采样、按相邻相似度合并和 Triage 第一级打分三种方法。

| 录音 | 秒数 | 原始 Token | 保留 75% | 保留 50% | 保留 25% |
|---|---:|---:|---:|---:|---:|
| 174410 | 110.925 | 1,442 | 1,082 | 721 | 361 |
| 175487 | 56.925 | 740 | 555 | 370 | 185 |

四档预算包含 100% 原路径。24 组结果均通过数量、顺序、边界及有限值检查。第一段录音在 50% 预算下，等距采样与 Triage 的位置交集是 362 个，第二段为 187 个。位置重叠无法说明问答质量。

另一次 CPU 检查使用第一段录音及首题文本，经过原始处理器、SGLang 的 mRoPE、补丁中的 Thinker 方法以及真实的分块嵌入缓存。音频塔由 Transformers 提供。Triage 将音频从 1,442 个位置缩至 721 个，完整输入从 1,469 个位置缩至 748 个。每次分两块提取，首次读取、复用、清空嵌入缓存后重算三次都与一次性压缩的张量逐值相同，三次共触发两次候选编码。这个缓存检查没有运行语言模型。下文另外运行了 CPU 选择题对照。双卡首字延迟、有效吞吐和学习策略的效果尚待测量。

### 把省下的 Token 换算成缓存容量

以[这份模型配置](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/main/config.json)的 Thinker 为例，BF16 KV 缓存每个位置需要 48 层 × 2 份 K/V × 4 个 KV 头 × 128 个值 × 2 字节，共 96 KiB。110.925 秒录音少 721 个位置，未共享的逻辑 KV 容量就少约 **67.6 MiB**。这是跨卡合计的理论值。共享前缀只应计算一次，页对齐、分配器和预留显存会影响实际占用。预分配的缓存池可能容纳更多请求，而 `nvidia-smi` 显示的用量仍不变。

### 同样的预算，会丢掉相同的细节吗？

用两篇公开录音的 7 道选择题做回归检查，保留率指进入语言模型的音频表示行数比例。全量输入答对 5 题。在每道题的下一位置上，全词表最高分均为合法选项字母。

| 输入 | 答对 | 相比全量换了选项 | 对变错 | 错变对 |
|---|---:|---:|---:|---:|
| 全量 | 5/7 | 0 | 0 | 0 |
| 等距采样 75% / 50% / 25% | 5 / 5 / 3 | 0 / 1 / 3 | 0 / 0 / 2 | 0 / 0 / 0 |
| 相邻合并 75% / 50% / 25% | 5 / 5 / 5 | 2 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| Triage 一级筛选 75% / 50% / 25% | 5 / 5 / 4 | 0 / 0 / 3 | 0 / 0 / 1 | 0 / 0 / 0 |
| 只看题面 | 4/7 | 3 | 2 | 1 |
| 对调两段录音 | 4/7 | 3 | 2 | 1 |

**第 1882 题**问故事中的人物凭什么认出眼前的人并非旧友。完整音频的首选是 B，符合题目给出的答案。保留 25% 时，三种方法都交给语言模型 185 个位置，等距采样和 Triage 选 D，相邻合并仍选 B。合并使用所有输入计算片段均值，另外两种方法丢弃未选中的位置。这个例子提示保留表示的方式会影响具体答案。

**第 1881 题**问事发城市。原始音频和三种方法的所有预算均选 A，去掉录音或用另一篇录音都选 D。另有题目不用音频也能选对，只看总分容易忽略这种差别。

[50% 及对照的原始 logits](audio_qa50.json) · [25% 和 75% 的原始 logits](audio_qa25_75.json) · [探测脚本](../scripts/probe_omni_qa.py) · [校验逻辑](../src/pulsespec/audio_evidence.py)

两次运行中，完整音频和只看题面的所有选项分数逐项相同。每篇首题单独计算与共享前缀计算的首选项相同，四个选项的 logits 最大绝对差约为 0.0001564。所有结果都是开发样例，不能据此断言合并普遍优于筛选。

## 引擎改动

[SGLang v1.0.1 补丁](../patches/sglang-1.0.1.patch)仅增加两个调用点。具体逻辑在 [sglang_audio.py](../src/pulsespec/sglang_audio.py)。没有设置 `PULSESPEC_AUDIO_CONFIG` 时直接走原有代码。

1. **TokenizerManager** 在处理器生成完整音频占位符之后、调度之前验证原始长度。根据固定比例或仅使用录音特征的预测器计算 K，复制单条请求的数据结构，保留音频边界符，重建连续的三路 mRoPE、闭区间偏移和填充 Token。原始输入特征和掩码保持不变。
2. **缓存身份** 使用 SGLang 原生媒体哈希，把选择方法、规则版本、先验与策略摘要、原长和保留数一起纳入元数据。相同录音可以跨问题复用。不同预算的前缀不能互相截断或拼接。
3. **Thinker** 对每段录音独立运行原始音频塔，选择 K 行后按时间顺序返回。逐段编码减少 BF16 批次形状变化导致的重算分叉，同时可能损失编码吞吐。压测中的 `full` 对照采用相同编码方式，`native` 保留未经修改的引擎。语言模型仍由 SGLang 负责连续批处理。
4. **范围** 使用 Python 服务入口、CPU 媒体传输、单条音频和文本输入、文本输出。压缩模式拒绝混合媒体、预计算嵌入及不支持的位置布局。切换方法时重启独立服务。暂不动态切换已缓存的预算，先测同一录音重复提问的实际收益。

## 复现步骤

使用独立 Linux x86_64 环境、Python 3.11 和匹配的 CUDA 驱动。下列命令在仓库根目录执行。`MODEL` 指向本地完整的 [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/tree/26291f793822fb6be9555850f06dfe95f2d7e695) 目录。避免将 SGLang 和旧版 TTS 安装到同一个环境。

```bash
uv venv --python 3.11 .venv-omni
source .venv-omni/bin/activate
uv pip install -e '.[test,sglang,audio-data]'
python scripts/sglang_audio.py check
python scripts/sglang_audio.py patch
export MODEL=/path/to/Qwen3-Omni-30B-A3B-Instruct
export PRIOR="$PWD/.scratch/qwen3_omni_30b.npy"
python scripts/sglang_audio.py prior --out "$PRIOR"
python scripts/prepare_audio.py race --limit 2 --out .scratch/data/race.jsonl
```

补丁工具校验两个上游 Python 文件的 SHA-256，仅接受固定发行版的原始文件或已验证的补丁版本。使用 `python scripts/sglang_audio.py revert` 可以撤销。源码 checkout 可以通过 `--root /path/to/sglang/python` 指定。先验来自 [Triage 发布的 Qwen3 权重](https://github.com/kyoungjunpark/triage/tree/6c5e02ea84478dc825c897f81c846356389d182d/priors)，下载脚本核对摘要，无需执行外部仓库代码。

### 无 GPU 检查

```bash
export OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_sglang_audio.py
CUDA_VISIBLE_DEVICES="" python scripts/probe_omni_audio.py --model "$MODEL" \
  --manifest .scratch/data/race.jsonl --prior "$PRIOR" --out .scratch/probe.json
python scripts/view_audio_tokens.py .scratch/probe.json --out .scratch/positions.html
CUDA_VISIBLE_DEVICES="" python scripts/check_sglang_audio.py --model "$MODEL" \
  --manifest .scratch/data/race.jsonl --prior "$PRIOR" --out .scratch/cache.json
```

没有模型文件时也可以运行 `python -m pytest -q tests/test_omni_evidence.py`。它核对仓库自带的音频记录、Triage 索引、选项分数和 HTML 内容。不同硬件或软件版本产生的浮点特征可能改变部分选中位置。

## 真实问题能否答对

在 GPU 被占用、无法运行双卡服务时，可以先在 CPU 上做小样本选择题诊断。它使用真实 Qwen3-Omni-30B-A3B-Instruct 音频塔和 Thinker 的 48 层语言模型。通过 `safetensors` 映射本地分片，逐层把 BF16 权重转成 FP32，避免将整个模型一次性转为 FP32。每层计算时只保留这一层的 FP32 解码权重，原始文件映射和中间激活仍会占内存。实测主机有 251 GiB 内存，不建议直接在普通笔记本上跑完整检查。

### 实验设计

- 题目与选项由同一份 manifest 生成。原始音频、无音频、互换录音和三种压缩算法均使用相同题面。无音频控制移除整个音频输入，互换录音保留一个合法的音频输入。两个控制用于检查题面线索，单次答对不代表因果关系。
- 共享前缀包含同一段录音的表示。每个问题只能看到共同前缀和自己的历史，不能读取其他问题。位置编号从前缀结束处分别延续。测试用小型 Transformers 模型把每个分支与独立前向逐项比较。真实权重另外独立运行每段录音第一题，核对首选项。
- 使用模型原生模板，在下一位置读取合法字母 Token 的 logits，取最大项。记录全词表 top-1、四个选项的分数和受限选择。没有自由生成、停止判定或测量在线延迟。这些记录不能与 HTTP 压测或 RL 的采样轨迹混用。
- 两次运行重复检查完整输入和只看题面的结果。展示工具仅在两次运行的输入摘要、环境、参考答案与公共对照完全一致时合并结果。压缩前后原本答对但改错的题数与改对的题数单独统计。
- 这两段录音用于开发与回归。七个问题来自两篇材料，不能视为七段独立录音，更不能据此选择最优预算、校准策略或报告总体准确率。

### 复现命令

按上文准备模型、先验和两篇录音的清单。在 CPU 上一次完成所有档位，或按以下两次运行复现归档。每个输出路径都需要是新文件。

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python scripts/probe_omni_qa.py --model "$MODEL" \
  --manifest .scratch/data/race.jsonl --prior "$PRIOR" --ratios 0.5 \
  --wrong-audio --check-serial --out .scratch/qa50.json
CUDA_VISIBLE_DEVICES="" python scripts/probe_omni_qa.py --model "$MODEL" \
  --manifest .scratch/data/race.jsonl --prior "$PRIOR" --ratios 0.25 0.75 \
  --out .scratch/qa25_75.json
python scripts/view_audio_tokens.py .scratch/probe.json --out .scratch/answers.html \
  --qa .scratch/qa50.json .scratch/qa25_75.json
```

## 双卡实验顺序

先检查两个空闲的 A6000，执行 `scripts/sweep_audio.py` 时用实际物理卡号替换示例。该工具默认输出实验计划，添加 `--execute` 才启动服务，每一格检查显存、进程和利用率。它只管理自己创建的子进程。各次运行使用新目录。

```bash
python scripts/sweep_audio.py --preset smoke --model "$MODEL" --gpus 0,1 \
  --manifest .scratch/data/race.jsonl --out .scratch/smoke --execute
```

先检查 `parity.json`，要求原始路径与 100% 对照在单请求下返回的文本与停止原因一致。失败时保留两个原始文件，定位第一条差异。通过后依照[数据准备指南](AUDIO_DATA.md)生成训练集，按[批量实验指南](AUDIO_BENCH.md)采集 100%、50%、75% 的训练标签。使用[训练脚本](AUDIO_BUDGET.md)冻结主模型，按录音划分训练和校准集，分别保存时长对照与完整特征策略。最后在独立录音上复测。

| 研究问题 | 控制变量与主要指标 |
|---|---|
| 等预算选哪些位置 | 对比 uniform、merge 和 Triage 的 25%、50%、75%，单独报告 RACE 重建集、MMAU 各类别准确率及 LibriSpeech WER |
| 学习预算是否有用 | 同一选择器对比固定、仅时长和完整特征策略。在相近总保留数下比较准确率与正确答案数/秒 |
| 重复提问是否受益 | 分别运行连续提问与跨录音交错提问。区分首次和追问，记录 KV 命中与未命中的 P95 TTFT |
| GPU 时间耗在哪里 | 在独立性能分析运行中统计编码、选择、语言模型预填充、解码和 NCCL 通信，再以关闭性能分析的端到端结果为准 |

研究目标为音频 Token 减少 40% 以上，QA 准确率下降不超过 2 个百分点，P95 TTFT 降低 20% 以上，正确回答数/秒提高 20% 以上。分别报告每个目标和按录音分组的置信区间，保留不达标的负结果。不得将音频 Token 比例换算成整体 KV 显存或端到端加速比。

### 性能归因与回退

单独跑一次固定方法服务，通过 `--trace` 获取请求级预算。单独启动时，先用 `CUDA_VISIBLE_DEVICES` 选择已分配的两张卡。手动入口没有 sweep 的空卡检查。

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/sglang_audio.py serve --model "$MODEL" \
  --method triage --ratio 0.5 --prior "$PRIOR" --trace .scratch/profile.trace.jsonl
```

在另一终端执行 `python -m sglang.profiler --output-dir .scratch/profiles --num-steps 5`，并在服务接收分析请求后从第三个终端运行 [bench_audio.py](AUDIO_BENCH.md)。查看 `pulsespec.audio_encoder` 和 `pulsespec.audio_select` 区间，结合 GPU kernel、队列指标和 NCCL 时间定位瓶颈。需要 Nsight 时间线时，在独立试验中用 `nsys profile --trace=cuda,nvtx,osrt --sample=none -o .scratch/omni` 包裹服务启动命令。

`--disable-radix` 只关闭 KV 前缀复用。再指定 `--disable-embedding-cache` 可同时关闭音频嵌入缓存。原始对照使用 `--method native`，不传预算、先验或追踪文件。最终清理可直接撤销补丁，原始模型文件不会被写入。

### 策略梯度与分组采样

在监督学习和 RL 之间只切换策略文件。两者都使用 `--method adaptive --policy FILE`，当选择器为 Triage 时同时传入 `--prior "$PRIOR"`。服务端读取策略格式，按各自的决策规则选定预算。对 RL 策略，追踪文件记录三档动作概率、置信度阈值与实际保留比例。评测端复算部署动作并拒绝不匹配的记录。

[RL 训练](AUDIO_RL.md)使用三档固定预算下的完整 QA 反馈。[分组采样](AUDIO_ROLLOUTS.md)在同一预算下为同一问题生成多个回答，独立检查奖励与组内优势。这两种日志不可混用。部署时保持同一录音的预算稳定，关闭随机选档。
