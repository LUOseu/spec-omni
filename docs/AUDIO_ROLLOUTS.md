# SGLang 音频问答分组采样

在同一段录音、同一道选择题和同一压缩预算下，并发采样四个回答。比较预算时，同时看**每秒有效回答数**及**每秒含组内奖励差异的样本数**。即使服务生成得快，如果每组都全对或全错，组内中心化后的优势仍然为零。

工具只收集和审计 rollout。它不计算策略梯度、不更新 Qwen3-Omni 权重，也没有执行 GRPO 训练。训练音频预算策略的 `train_bandit.py` 使用另外采集的三档确定性问答记录。两种数据不能混用。

## 运行

按 [SGLang 环境说明](SGLANG.md) 安装独立插件，先通过原始服务和 100% 对照的检查。准备 [YODAS 训练清单](AUDIO_DATA.md)，只传入选择题。以下示例在已分配且空闲的两张 GPU 上启动一台服务器。手动入口没有 sweep 的空卡检查。

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/sglang_audio.py serve --model "$MODEL" \
  --method full --trace .scratch/full-rollout.trace.jsonl
```

在同机另一终端运行客户端。默认端口为 30000。

```bash
python scripts/audio_rollouts.py --manifest .scratch/data/train.jsonl \
  --method full --trace .scratch/full-rollout.trace.jsonl \
  --group-size 4 --temperature 0.8 --seed 17 --max-tokens 16 \
  --out .scratch/full-rollout.jsonl

python scripts/audio_rollouts.py --check .scratch/full-rollout.jsonl
```

第二条命令离线复核输出。采样会生成逐回答 JSONL 和同名 `.summary.json`。输出文件包含模型回答、参考标签与输入摘要，分享前请检查内容。HTTP、流式解析或追踪校验失败时命令报错，残缺记录仅用于排查。

对照实验需重启服务，在服务端和客户端同时改成例如 `--method triage --ratio 0.5`，并指定新的追踪和输出文件。服务端还需传入 `--prior "$PRIOR"`。两边必须使用同一份本地追踪，逐请求核对 `rid`、策略、固定预算、保留数及缓存命名空间。也支持 `uniform` 和 `merge`。保持清单顺序、组大小、随机种子、模型、硬件与缓存配置一致。

## 奖励、耗时和随机种子

- 每个请求通过 [Chat Completions 协议](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/entrypoints/openai/protocol.py#L1396) 单独发送 `n=1`、`top_k=-1`、`top_p=1` 及 `seed`。种子等于起始值加上从零开始的全局样本序号。SGLang 1.0.1 将它转为 `sampling_seed`。[采样池](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/sampling/sampling_params_pool.py#L287-L302)在非贪心、非投机路径上直接使用显式种子。投机解码还要求 `--enable-deterministic-inference`，此处未启用投机。不同种子可能生成相同回答，设定种子也不保证跨批次、跨硬件逐位复现。
- `valid` 要求自然停止且返回单个合法选项，沿用[问答评测](AUDIO_BENCH.md)的规范化规则。合法且选对得 1 分，其他情况得 0 分。原始选项匹配和长度触顶分别记录。组均值包含全部回答。
- 全组合规且奖励有差异时，`active` 为真，每条优势等于自身奖励减组均值。组内有无效样本或奖励相同时整组优势置零。这是保守的诊断规则，用于观察哪些组能提供相对排序信息。
- 组内并发、组间串行。`slowest_group_ms` 是各组从读取音频到最后一个流结束的最大耗时。`valid_rollouts_per_s` 与 `active_rollouts_per_s` 分别统计有效回答和活跃组中的全部回答，分母为首组准备至末组完成的墙钟耗时，含中间落盘。缓存数来自 API 的提示 Token 统计，可能包括文本。缺失时汇总为 null。
- 用 `python -m pytest -q tests/test_audio_rollouts.py` 验证本地 HTTP 模拟、种子传递、触顶和奖励审计。这些测试不提供 GPU 吞吐证据。
