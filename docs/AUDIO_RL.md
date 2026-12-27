# 用上下文赌博机选择音频 Token 预算

[推理接入](SGLANG.md) · [监督基线](AUDIO_BUDGET.md) · [训练源码](../experiments/bandit/train_bandit.py) · [梯度检查](../tests/test_audio_bandit.py)

这里的强化学习只负责**一段音频保留多少个 Token**。Qwen3-Omni、音频编码器和位置选择算法都冻结。每次请求只做一次决策，因此采用单步上下文赌博机（contextual bandit）。训练在离线收集的完整反馈表上进行。它没有训练语言模型、引入人类偏好或进行多轮交互。

## 决策与约束

同一道题在固定选择器上运行 50%、75%、100% 三档，记录每档回答是否正确。上下文来自调度前可取得的八个音频统计量，包括帧数、能量和时序变化。问题与答案只用于评测和构造奖励。部署时，同一录音在相同预处理和配置下得到相同预算，支持跨问题复用音频前缀。

令 $N_i$ 为第 $i$ 条请求的有效编码器输出长度，$a$ 为保留比例。优先读取同题三档一致的 `trace.source_tokens`。没有追踪数据时，根据特征中的对数帧数还原整数帧数 $T$，按 Qwen3-Omni 的卷积窗口计算 $N_i=13\lfloor T/100\rfloor + \lceil(T\bmod 100)/8\rceil$。无法唯一还原时要求提供原始追踪。

- **成本** $c_{ia}=\lceil aN_i\rceil/\bar{N}$，其中 $\bar{N}$ 为训练集的平均原始长度。这使平均成本等于总保留数除以总原始数，长录音节省的 Token 计入更多收益。
- **回退事件** $d_{ia}=1$ 当且仅当原始模型答对、选择该预算后答错。原先答错后来答对的样本不会抵消其他题的退化。
- **目标** 在平均退化率不超过 $\epsilon$ 的约束下减少总成本。默认 $\epsilon=0.02$，分母为所有问题数。退化率与净准确率变化分别报告。

策略网络输入八维特征，隐层含 16 个 tanh 单元，输出三档动作的 softmax 概率。优化以下损失，$H$ 为策略熵。

$$
L(\theta,\lambda)=
\frac{1}{Q}\sum_i \left[
  \sum_a \pi_\theta(a|x_i)(c_{ia}+\lambda d_{ia})
  -\beta H(\pi_\theta(\cdot|x_i))
\right]-\lambda\epsilon
$$

每步用 AdamW 更新策略参数，同时按 $\lambda\leftarrow\max(0,\lambda+\eta(\hat{d}-\epsilon))$ 更新约束乘子。乘子初值为 1，默认步长为 1，熵系数为 0.02。超过退化预算时，下一步对答错的惩罚加重。

| 模式 | 策略更新 | 乘子更新 |
|---|---|---|
| `exact` | 对三档离线反馈求期望并直接求导，作为低方差基线 | 使用策略下的期望退化率 |
| `reinforce` | 每个上下文按当前策略采样一个动作，从表中取对应奖励，使用 REINFORCE 估计梯度 | 使用本轮采样动作的退化率 |

REINFORCE 的奖励为 $r=-c-\lambda d$。基线 $b_i=\sum_a\pi(a|x_i)r_{ia}$ 在求导时被分离，与当次采样动作无关。单步策略梯度来自 $-(r_{ia}-b_i)\log\pi(a|x_i)$，另加与精确模式相同的负熵项。两种模式都需要完整的三档反馈，不能直接使用只有一档反馈的线上日志。测试枚举两个上下文的九种联合动作，将概率加权的 REINFORCE 梯度和直接求导结果分别与独立解析梯度核对。

## 复现

本地装有 PyTorch 时可先运行 `python experiments/bandit/bandit_demo.py --out .scratch/bandit-demo`，打开生成的 `index.html`。滑块改变合成录音的模拟信息密度，页面展示策略网络产生的动作概率以及校准后选择。这里的 1,200 个场景由规则生成，仅用于解释训练过程。

先在已按 [SGLang 指南](SGLANG.md) 准备的双卡环境中生成 [YODAS 训练清单](AUDIO_DATA.md)，再采集三档问答。下列示例假定 GPU 0、1 为空闲且已分配，并且 `MODEL` 和 `PRIOR` 均已设置。产物目录需要是新目录。

```bash
python scripts/prepare_audio.py yodas --out .scratch/data/yodas.jsonl
python scripts/sweep_audio.py --preset train --gpus 0,1 --model "$MODEL" \
  --selector triage --prior "$PRIOR" --manifest .scratch/data/yodas.jsonl \
  --out .scratch/train --execute
```

训练只需要 CPU 和 PyTorch。每个估计器都训练三个策略（随机种子 17、23、42），同时训练一组[监督风险模型](AUDIO_BUDGET.md)作为对照。

```bash
for estimator in exact reinforce; do
  python experiments/bandit/train_bandit.py .scratch/train/full.jsonl .scratch/train/r50.jsonl \
    .scratch/train/r75.jsonl --method triage --estimator "$estimator" \
    --epochs 80 --max-loss 0.02 --dual-lr 1 --entropy-bonus 0.02 \
    --out ".scratch/actor-$estimator.json" --report ".scratch/calibration-$estimator.json"
done
python -m pytest -q tests/test_audio_bandit.py
```

运行时用 `--method adaptive --policy` 加载 JSON 策略。对三组 softmax 概率求平均后选最大项，平分时选择较小预算。最高概率低于校准阈值就保留全部 Token。推理不采样。下面用新的、从未参与训练和校准的音频清单进行正式对照。

```bash
python scripts/sweep_audio.py --preset eval --gpus 0,1 --model "$MODEL" \
  --manifest .scratch/data/eval.jsonl --prior "$PRIOR" --methods triage adaptive \
  --policy .scratch/actor-reinforce.json --ratios 0.5 0.75 --concurrency 1 4 \
  --orders grouped interleaved --cache on --out .scratch/eval-reinforce --execute
```

换用 `actor-exact.json` 和 [train_budget.py](../experiments/bandit/train_budget.py) 生成的监督策略时，保持工作负载、选择器、权重与主机设置一致，每次另选输出目录。

## 怎样解读报告

共用监督基线的按录音 80/20 划分，同一录音的所有问题在同一侧。只用训练集计算归一化参数。校准集按最大概率从高到低开放压缩，同分样本同时处理。保留满足约束且总 Token 最少的阈值。若压缩无收益或不满足约束，阈值 1.01 会让所有请求选择全量。

- `training` 按随机种子记录训练过程中策略的期望保留率、期望退化率、熵与约束乘子。采样估计器也用完整表计算这组诊断指标。
- `uncalibrated` 给出原始贪心决策，`bandit` 给出加阈值后的决策。检查 `overrides_to_full`、`constraint_met` 和 `full_cost_only`，避免把保留全部 Token 误读成成功压缩。
- `controls` 在相同校准集上评价三档固定预算及监督风险模型。`extra_tokens_saved_vs_control` 以满足约束的最低成本对照为基准，零或负数表示此次没有进一步节省。

校准集已用于阈值选择，只能诊断策略。最终需在独立录音上报告准确率、实际保留率、首字延迟和每秒正确回答数。Token 预算没有直接测量编码器耗时、调度开销或缓存命中。合成测试只验证数学、代码与复现性。
