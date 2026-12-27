"""Offline teaching demo. Synthetic contexts and rewards only, no Omni answers."""

import argparse
import json
import math
import random
from pathlib import Path

import torch

from pulsespec.audio_budget import BanditPolicy

if __package__:
    from . import train_bandit
else:
    import train_bandit


def context(density, frames=12000):
    # This one-dimensional artificial environment makes the decision inspectable.
    return [math.log(frames), -0.3, 0.4, 1.4, 1 - density, 0.2 * density, 0.1, 0.8]


def examples():
    rng = random.Random(147)
    for i in range(1200):
        frames = rng.randrange(2000, 22001)
        density = rng.random()
        minimum = density + rng.uniform(-0.06, 0.06)
        full_correct = rng.random() < 0.9
        for r, cutoff in [(0.5, 0.4), (0.75, 0.74), (1.0, math.inf)]:
            yield {
                "id": f"synthetic-{i}",
                "audio_id": f"synthetic-{i}",
                "features": context(density, frames),
                "method": "uniform" if r < 1 else "full",
                "ratio": r,
                "correct": full_correct and minimum <= cutoff,
            }


def demo(folder):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "synthetic.jsonl"
    with path.open("x") as f:
        for record in examples():
            f.write(json.dumps(record) + "\n")
    summary = {}
    for estimator in ("reinforce", "exact"):
        data, report = train_bandit.train([path], "uniform", epochs=100, estimator=estimator)
        policy = BanditPolicy(data)
        report["synthetic"] = True
        report["preview"] = [policy.decide(context(i / 100)) for i in range(101)]
        summary[estimator] = report
        (folder / f"{estimator}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    # Keep the training fixtures separate from real service checkpoints.
    for report in summary.values():
        report.pop("calibration_audio_ids")
    payload = json.dumps(summary, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = folder / "index.html"
    html.write_text(PAGE.replace("___SUMMARY___", payload), encoding="utf-8")
    print(html)


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spec-Omni · RL 预算策略实验</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1100px;padding:24px;color:#153a37;background:#f4f6f1;font:16px/1.6 system-ui,sans-serif}
header,section,.row{display:flex;align-items:center;gap:14px;justify-content:space-between;flex-wrap:wrap}
header{border-bottom:1px solid #becdc6;padding-bottom:14px}strong{font-size:19px}small{color:#536965;font-size:14px}
mark{background:#ffdfaf;font-weight:650;color:#603900;border-radius:6px;padding:4px 11px}h1{font-size:clamp(28px,4vw,42px);line-height:1.3;margin:24px 0 8px}p{margin:4px 0 14px}
section{align-items:stretch;margin:18px 0}article{padding:21px;border:1px solid #d5ded9;background:white;border-radius:16px;flex:1 1 340px;min-width:0}
article.dark{background:#0e3234;color:white}h2{font-size:18px;margin:0 0 10px}select{font:inherit;padding:5px;border:1px solid #9faea6;border-radius:6px;background:white;color:#163834}
#action{font-size:42px;font-weight:700;color:#ffd18e;line-height:1.35}input{width:100%;margin:16px 0;accent-color:#ffc976}
.prob{display:grid;grid-template-columns:52px auto 62px;align-items:center;gap:10px;font-variant-numeric:tabular-nums;margin:6px 0}
.track{background:#285354;height:10px;border-radius:3px;overflow:hidden}.track div{height:100%;background:#79dbc6}
svg{display:block;width:100%;height:auto}.foot{color:#b7d7d1;margin-top:16px;font-size:14px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #e0e7e2;padding:8px}td:first-child,th:first-child{text-align:left}tbody tr:last-child{background:#e2f5ee}
@media(max-width:600px){body{padding:14px}article{padding:14px}table{font-size:13px}th,td{padding:6px 2px}}
</style>
<header><strong>Spec-Omni / RL</strong><mark>合成环境 · 不代表真实模型效果</mark></header>
<h1>给这段录音留多少 Token？</h1>
<p>策略每次选择一个保留比例。它要尽量节省 Token，同时控制原来答对、压缩后答错的问题占比。</p>
<div class="row"><label>梯度估计方式　<select id="mode"><option value="reinforce">REINFORCE 采样</option><option value="exact">枚举三档动作</option></select></label>
<small>1,200 个合成场景 · 3 个随机种子 · 100 轮训练</small></div>
<section>
<article class="dark"><div class="row"><h2>策略选择</h2><span id="action"></span></div>
<label for="density">模拟信息密度　<b id="value"></b></label><input id="density" type="range" min="0" max="100" value="50">
<div id="bars"></div><div class="foot" id="reason"></div></article>
<article><h2>训练过程</h2><div class="row"><small style="color:#087a6c">● 期望保留率</small><small style="color:#a24507">● 期望退化率</small></div>
<svg viewBox="0 0 420 196" id="plot" role="img" aria-label="训练期间的期望保留率和退化率"></svg>
<small>每 10 轮取三个种子的平均值。虚线表示 2% 的退化率约束，图中为训练期随机策略。</small></article>
</section>
<article><h2>同一份合成校准集上的决策</h2>
<table><thead><tr><th>方法</th><th>Token 保留率</th><th>退化率</th><th>满足约束</th></tr></thead><tbody id="results"></tbody></table>
<p><small>此表用 240 条合成样本校准阈值。训练与校准按模拟录音 ID 分组。表中的策略采用确定性决策，和训练图的随机策略口径不同。</small></p></article>
<p><small>模拟器让保留较少 Token 的动作更容易在高密度输入上出错。滑块改变两个模拟特征，展示固定长度下训练后的动作分布。实际训练需采集同一问题在三档预算下的真实答案。这里只更新预算网络，Qwen3-Omni 权重保持冻结。</small></p>
<script type="application/json" id="raw">___SUMMARY___</script><script>
const el=id=>document.getElementById(id), reports=JSON.parse(el("raw").textContent), pct=v=>(100*v).toFixed(1)+"%";
function policy(){
 const r=reports[el("mode").value],d=+el("density").value,[a,p]=r.preview[d];
 el("action").textContent=a*100+"%";el("value").textContent=d+" / 100";
 el("bars").innerHTML=p.map((v,i)=>'<div class="prob"><span>'+[50,75,100][i]+'%</span><div class="track"><div style="width:'+pct(v)+'"></div></div><span>'+pct(v)+'</span></div>').join("");
 el("reason").textContent=(Math.max(...p)<r.bandit.threshold?"置信度不足，回退到完整输入。":"按最高概率选择。")+" 校准阈值 "+pct(r.bandit.threshold)+"。";
}
function render(){
 const r=reports[el("mode").value],steps=r.training.filter(v=>v.seed===r.seeds[0]).map(v=>v.step),svg=el("plot");
 const X=s=>42+360*s/r.epochs,Y=v=>165-150*v;
 let graph=[0,.25,.5,.75,1].map(t=>'<path stroke="#dce8e2" d="M42 '+Y(t)+'H402"/><text font-size="12" y="'+(Y(t)+4)+'" x="2">'+100*t+'%</text>').join("");
 graph+='<path stroke="#a24507" stroke-dasharray="4 4" d="M42 '+Y(r.max_loss)+'H402"/>';
 for (let [field,color] of [["expected_keep_ratio","#087a6c"],["expected_regression","#c95b12"]]){
 const points=steps.map(s=>{const rows=r.training.filter(v=>v.step===s);return X(s)+","+Y(rows.reduce((a,v)=>a+v[field],0)/rows.length)}).join(" ");
 graph+='<polyline stroke="'+color+'" fill="none" stroke-width="2.8" points="'+points+'"/>'}
 svg.innerHTML=graph+[0,50,100].map(s=>'<text font-size="12" text-anchor="middle" x="'+X(s)+'" y="188">'+s+'</text>').join("");
 el("results").innerHTML=[...Object.values(r.controls),r.bandit].map((v,i)=>'<tr><td>'+["固定 50%","固定 75%","完整输入","监督学习","策略梯度"][i]+'</td><td>'+pct(v.actual_keep_ratio)+'</td><td>'+pct(v.lost_correct_fraction)+'</td><td>'+(v.constraint_met?"是":"否")+'</td></tr>').join("");policy();
}
el("mode").onchange=render;el("density").oninput=policy;render();
</script></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    torch.set_num_threads(1)
    demo(parser.parse_args().out)
