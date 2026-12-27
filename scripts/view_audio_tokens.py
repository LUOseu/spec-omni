"""Build a standalone bilingual viewer from measured audio encoder traces."""

import argparse
import json
import math
from pathlib import Path

from pulsespec.audio_budget import METHODS, keep_count, validate_features
from pulsespec.audio_evidence import BF16_KV_BYTES, CHECKPOINT, check_qa, combine_runs


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty string")
    return value


def _positive(value, *, integer=False):
    types = (int,) if integer else (int, float)
    if type(value) not in types or not math.isfinite(value) or value <= 0:
        raise ValueError("invalid positive measurement")
    return value


def _clip(row):
    n = _positive(row["source_tokens"], integer=True)
    energy = row["energy"]
    if (
        not isinstance(energy, list)
        or len(energy) != n
        or not all(type(v) in (float, int) and math.isfinite(v) for v in energy)
    ):
        raise ValueError("expected one finite log-Mel value per source token")
    selections, seen = [], set()
    for entry in row["selections"]:
        k = keep_count(n, entry["ratio"])
        key = entry["method"], entry["ratio"]
        if entry["method"] not in METHODS or key in seen:
            raise ValueError("unknown or duplicate selector setting")
        positions = entry["indices"]
        if (
            not isinstance(positions, list)
            or len(positions) != k
            or not all(type(i) is int and 0 <= i < n for i in positions)
            or any(a >= b for a, b in zip(positions, positions[1:], strict=False))
        ):
            raise ValueError("invalid retained indices or budget")
        selections.append(dict(method=key[0], ratio=key[1], indices=positions))
        seen.add(key)
    if not selections:
        raise ValueError("no measurements in clip")
    return dict(
        audio_id=_text(row["audio_id"]),
        seconds=_positive(row["seconds"]),
        source_tokens=n,
        frames=_positive(row["frames"], integer=True),
        features=validate_features(row["features"]),
        energy=energy,
        selections=selections,
    )


def render(data, answers=None):
    """Embed a strict allowlist of public trace fields. Never include media bytes."""
    try:
        clips = [_clip(row) for row in data["clips"]]
        public = dict(model=_text(data["model"]), backend=_text(data["backend"]), clips=clips)
        if public["model"] == CHECKPOINT:
            public["kvBytes"] = BF16_KV_BYTES
        if answers is not None:
            public["qa"] = check_qa(data, answers)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"invalid trace: {exc}") from exc
    if not clips or len({c["audio_id"] for c in clips}) != len(clips):
        raise ValueError("expected at least one clip with unique audio_id")
    payload = json.dumps(public, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return PAGE.replace("___TRACE___", payload.replace("<", "\\u003c"))


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spec-Omni · Audio tokens</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#142d2d;--note:#526866;--rule:#d8dfdb;--pine:#0b6256}
body{margin:0;background:#f4f6f1;color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{width:min(1120px,93%);margin:auto;padding:24px 0 42px}
h1{font-size:clamp(28px,4vw,48px);font-weight:680;letter-spacing:-.03em;line-height:1.15;margin:28px 0 10px}
header,.row,.legend,.stats,.choices{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.row{justify-content:space-between}
header{padding-bottom:18px;border-bottom:1px solid var(--rule)}
.brand{font-weight:720;letter-spacing:.04em}
.logo{margin-right:9px;vertical-align:middle}
b,strong,output{font-variant-numeric:tabular-nums}
p,small,summary,.label{color:var(--note);margin:0}
.label,small{font-size:13px;font-weight:520}
.label{display:block;margin-bottom:6px}
button,select{font:inherit;color:inherit;background:white;border:1px solid #c9d4cd;border-radius:8px;
  min-height:40px;padding:7px 12px;cursor:pointer;max-width:100%}
button{font-size:14px;font-weight:560}
button:disabled{opacity:.42;cursor:default}
button:not(:disabled):hover,select:hover{border-color:var(--pine)}
button[aria-pressed="true"]{background:var(--pine);color:white;border-color:var(--pine)}
:focus-visible{outline:3px solid #e6a543;outline-offset:3px}
#meta,#identity{overflow-wrap:anywhere;font:13px/1.6 ui-monospace,monospace}
#meta{margin-top:12px}
.filters{display:grid;grid-template-columns:1.1fr 1fr auto;gap:18px;margin:26px 0 20px}
.filters>*{min-width:0}
select{display:block;width:100%}
.choices{gap:6px}
article{border:1px solid var(--rule);background:#fff;border-radius:16px;overflow:hidden}
.stats{gap:0;align-items:stretch}
.stat{flex:1;padding:20px 24px}
.stat+.stat{border-left:1px solid #e7ece9}
.stat strong{display:block;font-size:clamp(22px,3vw,34px);line-height:1.35;letter-spacing:-.02em}
.accent{color:var(--pine)}
.plot{background:#102e30;padding:18px 22px 14px;color:#eaf9f4}
.legend{font-size:13px;gap:20px}
.legend span:before{content:"";display:inline-block;width:10px;height:10px;border-radius:2px;background:#67dec2;margin-right:7px}
.legend span+span:before{background:#ffc476}
.plot button{background:transparent;color:inherit;padding:0;min-height:32px;width:32px;border-color:#587675}
.plot button:not(:disabled):hover{background:#295350}
canvas{display:block;width:100%;height:230px;cursor:crosshair;touch-action:pan-y;margin:6px 0}
#readout{display:block;font:13px/1.6 ui-monospace,monospace;color:#ffe1b9;overflow-wrap:anywhere;min-height:24px}
#window{font-size:13px;color:#bdd6d3}
#pan{flex:1;min-width:60px;accent-color:#69dabc;margin:0}
.help{padding:18px 24px}
.help b{display:block;margin-bottom:4px}
.help #kv{font-size:13px;margin-top:8px;color:var(--pine)}
#qa{margin-top:16px;padding:20px 24px}
#qa h2{font-size:19px;line-height:1.3;margin:0}
#summary{display:block;margin:6px 0 0;color:var(--pine)}
.table{overflow:auto;margin:8px 0 12px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;text-align:left}
td,th{padding:9px 10px 9px 0;border-bottom:1px solid #e6ede8;white-space:nowrap}
th{font-size:13px;color:var(--note);font-weight:550}
td.ok{color:#0a6651}td.bad{color:#a03916}
td.chosen{font-weight:760}td:first-child{font-family:ui-monospace,monospace;font-size:13px}
@media(max-width:540px){#qa{padding:14px 12px}}
details{margin-top:18px;border-bottom:1px solid var(--rule);padding:0 2px 14px}
summary{cursor:pointer;font-size:14px}
#identity{margin:12px 0 4px}
footer{padding-top:16px}
@media(max-width:800px){.filters{grid-template-columns:1fr 1fr}.filters>div{grid-column:1/-1}
  .stat{padding:15px}.plot{padding:15px}.legend{gap:12px}}
@media(max-width:540px){main{width:94%;padding-top:14px}h1{margin-top:19px}
  .filters{grid-template-columns:100%;gap:12px;margin:18px 0}
  .stat{flex:0 0 50%;padding:12px 16px}.stat:nth-child(n+3){border-top:1px solid #e7ece9}
  .stat:nth-child(3){border-left:0}.plot{padding:14px 12px}.help{padding:15px}
  .choices button{padding:7px 10px}canvas{height:196px}#readout{font-size:12px;min-height:40px}}
</style>
<main>
<header>
<div class="brand"><svg class="logo" width="36" height="28" viewBox="0 0 36 28" aria-hidden="true">
<path stroke="#0b6256" stroke-width="4" stroke-linecap="round" d="M3 11v6M10 6v16M17 3v22M24 8v12M31 12v4"/></svg>Spec-Omni</div>
<button id="lang">English</button>
</header>
<h1 data-i="title"></h1>
<p data-i="lead"></p>
<p id="meta"></p>
<div class="filters">
<label><span class="label" data-i="clip"></span><select id="clip"></select></label>
<label><span class="label" data-i="method"></span><select id="method"></select></label>
<div><span class="label" data-i="budget"></span><div class="choices" id="ratios"></div></div>
</div>
<article>
<div class="stats">
<div class="stat"><span class="label" data-i="duration"></span><strong id="duration"></strong></div>
<div class="stat"><span class="label" data-i="source"></span><strong id="source"></strong></div>
<div class="stat"><span class="label" data-i="kept"></span><strong class="accent" id="kept"></strong></div>
<div class="stat"><span class="label" data-i="saved"></span><strong class="accent" id="saved"></strong></div>
</div>
<div class="plot">
<div class="row">
<div class="legend"><span data-i="energy"></span><span id="legend"></span></div>
<div class="choices"><button id="minus" aria-label="Zoom out">−</button>
<button id="plus" aria-label="Zoom in">+</button>
<button id="reset" style="width:auto;padding:0 10px" data-i="reset"></button></div>
</div>
<canvas id="chart" tabindex="0" role="img"></canvas>
<output id="readout"></output>
<div class="row" style="margin-top:10px"><output id="window"></output>
<input id="pan" type="range" min="0" step="1" value="0"></div>
</div>
<div class="help"><b id="rule"></b><p data-i="hint"></p><p id="kv" hidden></p></div>
</article>
<article id="qa" hidden>
<h2 data-i="qaTitle"></h2>
<output id="summary"></output>
<div class="table"><table><thead id="qhead"></thead><tbody id="qbody"></tbody></table></div>
<small data-i="qaScope"></small>
</article>
<details><summary data-i="details"></summary><p id="identity"></p><p id="features"></p></details>
<footer><small data-i="scope"></small></footer>
</main>
<script type="application/json" id="trace">___TRACE___</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const {model,backend,clips,qa,kvBytes}=JSON.parse($("trace").textContent);
const words={
kv:["节省的逻辑 KV 容量约为 ","Estimated logical KV savings of "],
kvNote:[" MiB。按 BF16、无前缀共享估算，实际显存池大小可能不变。",
" MiB at BF16 without prefix sharing. The allocated pool can stay the same size."],
qaTitle:["压缩后，哪些答案变了？","Which answers changed?"],
qaScope:["CPU FP32 小样本检查。比较下一位置各选项字母的分数，取最高分。每个问题独立计算，不代表自由生成、总体准确率或在线加速。",
"CPU FP32 diagnostic. Each question is scored independently by the highest next-token logit among the options. This does not measure free generation, population accuracy or serving speed."],
question:["题号","Question"],answer:["答案","Key"],full:["完整录音","Full audio"],
current:["当前预算","Selected"],textOnly:["只看题面","Text only"],swapped:["错配录音","Other recording"],
unmeasured:["这档预算没有问答记录。","No QA check for this budget."],
title:["音频 Token 分布","Audio token map"],
lead:["切换录音和压缩策略，查看哪些时间位置进入语言模型。",
"Explore which parts of each recording reach the language model under each selection rule."],
clip:["录音","Recording"], method:["选择策略","Selector"], budget:["目标保留率","Target retention"],
duration:["录音时长","Duration"], source:["原始 Token","Source tokens"], kept:["输出 Token","Output tokens"],
saved:["Token 减少比例","Token reduction"], energy:["平均 log-Mel","Mean log-Mel"],
selected:["保留位置","Kept positions"], center:["合并代表位置","Span representatives"],
reset:["全段","Fit"],details:["录音标识与输入特征","Recording ID and input features"],
hint:["用 + 和 − 缩放，拖动滑块浏览。悬停、轻触或按左右方向键查看原始 Token 编号。时间按录音时长等分估算。",
"Zoom with + and −, then pan with the slider. Hover, tap or press arrow keys to inspect source positions. Times assume equal token durations."],
scope:["时间线仅展示编码器特征和选择位置，不含原始音频。","The timeline shows encoder features and selection indices. No recordings are embedded."],
uniform:["等距采样","Uniform"],merge:["相邻合并","Temporal merge"],triage:["Triage 一级筛选","Triage Stage 1"],
uniformRule:["等距采样取每个时间区间的中点。","Uniform sampling picks the middle of each time bin."],
mergeRule:["相邻合并对连续片段取均值。橙色标记表示每个片段的中间位置，偶数长度时取靠左的一个。",
"Temporal merging averages contiguous spans. Each orange mark shows the lower midpoint of a span."],
triageRule:["按 Triage 线性分数选择高分 Token，再按时间顺序排列。",
"Triage selects the highest linear scores, then restores temporal order."],
all:["保留全部 Token，原始顺序不变。","All tokens pass through in source order."],
visible:["当前窗口内的输出 / 原始","Visible output / source"], yes:["已保留","kept"], no:["已跳过","skipped"],
through:["截至此处的输出 / 原始","Output / source so far"],inspect:["悬停或轻触查看各位置的保留状态","Hover or tap for token-level details"],
mid:["代表位置","representative"],member:["非代表位置","other span member"],pan:["时间窗口","Pan timeline"],
frames:["帧","frames"], features:["特征","features"], zoomIn:["放大","Zoom in"], zoomOut:["缩小","Zoom out"]
};
// Start with the recording that has the most questions, keeping manifest order in the menu.
const initial=qa?clips.reduce((a,b)=>qa[b.audio_id].length>qa[a.audio_id].length?b:a):clips[0];
let lang=Number(location.hash==="#en"), clip=initial, method="", ratio=qa ? .25 : .5, start=0, size=clip.source_tokens;
let current, mask, prefix, lo, hi, cursor=null;
const t=key=>words[key][lang], canvas=$("chart"), ctx=canvas.getContext("2d");
const compact=s=>s.length>22?s.slice(0,12)+"…"+s.slice(-6):s;
function language(){
 document.documentElement.lang=lang?"en":"zh-CN";
 document.querySelectorAll("[data-i]").forEach(el=>el.textContent=t(el.dataset.i));
 $("lang").textContent=lang?"简体中文":"English";
 $("meta").textContent=model+"  /  "+backend;
 $("clip").replaceChildren(...clips.map((c,i)=>new Option((i+1)+" · "+compact(c.audio_id)+" · "+c.seconds.toFixed(1)+" s",i)));
 $("clip").value=clips.indexOf(clip);
 $("plus").setAttribute("aria-label",t("zoomIn")); $("minus").setAttribute("aria-label",t("zoomOut"));
 $("pan").setAttribute("aria-label",t("pan")); canvas.setAttribute("aria-label",t("hint"));
 configure();
}
function configure(){
 const methods=[...new Set(clip.selections.map(s=>s.method))];
 if(!methods.includes(method))method=methods.includes("triage")?"triage":methods[0];
 $("method").replaceChildren(...methods.map(m=>new Option(t(m),m)));
 $("method").value=method;
 const variants=clip.selections.filter(s=>s.method===method).sort((a,b)=>a.ratio-b.ratio);
 current=variants.find(s=>s.ratio===ratio)||variants[0]; ratio=current.ratio;
 $("ratios").replaceChildren(...variants.map(s=>{
   const b=document.createElement("button"); b.textContent=(100*s.ratio)+"%";
   b.setAttribute("aria-pressed",s===current); b.onclick=()=>{ratio=s.ratio;configure()}; return b;
 }));
 const n=clip.source_tokens, k=current.indices.length;
 mask=new Uint8Array(n); for(const i of current.indices)mask[i]=1;
 prefix=new Int32Array(n+1); for(let i=0;i<n;i++)prefix[i+1]=prefix[i]+mask[i];
 lo=Infinity; hi=-Infinity; for(const v of clip.energy){lo=Math.min(lo,v); hi=Math.max(hi,v)}
 $("duration").textContent=clip.seconds.toFixed(3)+" s"; $("source").textContent=n; $("kept").textContent=k;
 $("saved").textContent=(100*(1-k/n)).toFixed(1)+"%";
 $("rule").textContent=t(k===n?"all":method+"Rule"); $("legend").textContent=t(method==="merge"?"center":"selected");
 $("identity").textContent=clip.audio_id;
 $("features").textContent=clip.frames+" "+t("frames")+" · "+t("features")+" ["+clip.features.map(x=>x.toFixed(3)).join(", ")+"]";
 if(kvBytes){
   $("kv").hidden=false;
   $("kv").textContent=t("kv")+((n-k)*kvBytes/1048576).toFixed(1)+t("kvNote");
 }
 if(qa)showAnswers();
 draw();
}
function showAnswers(){
 const questions=qa[clip.audio_id],key=ratio===1?"full":method+"_"+Math.round(100*ratio);
 const measured=Object.hasOwn(questions[0].answers,key);
 const fields=["question","answer","full","current","textOnly"];
 if(Object.hasOwn(questions[0].answers,"wrong_audio"))fields.push("swapped");
 $("qa").hidden=false;
 const header=document.createElement("tr");
 for(const field of fields){const cell=document.createElement("th");cell.textContent=t(field);header.append(cell)}
 $("qhead").replaceChildren(header);$("qbody").replaceChildren();
 let correct=0,lost=0,gained=0,base=0,changed=0;
 for(const {id,reference:ref,answers:a} of questions){
   const row=document.createElement("tr");
   const values=[id.split("-").pop(),ref,a.full,a[key],a.text_only,a.wrong_audio];
   fields.forEach((field,i)=>{
     const v=values[i],cell=document.createElement("td");
     cell.textContent=v??"—";
     if(i>1 && v){cell.textContent+=v===ref?" ✓":" ×";cell.className=v===ref?"ok":"bad"}
     if(field==="current")cell.classList.add("chosen");
     row.append(cell);
   });
   $("qbody").append(row);
   base+=a.full===ref;correct+=a[key]===ref;changed+=a.full!==a[key];
   lost+=a.full===ref && a[key]!==ref;gained+=a.full!==ref && a[key]===ref;
 }
 $("summary").textContent=!measured?t("unmeasured"):lang?
   "Correct answers "+base+" → "+correct+" of "+questions.length+" · "+changed+" changed · "+lost+" lost · "+gained+" recovered":
   "这段录音共 "+questions.length+" 题，答对 "+base+" → "+correct+" 题。选项改变 "+changed+" 题，由对变错 "+lost+" 题，由错变对 "+gained+" 题。";
}
function draw(){
 const n=clip.source_tokens, w=canvas.clientWidth, h=canvas.clientHeight, dpr=window.devicePixelRatio||1;
 if(!w||!h)return;
 canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr); ctx.scale(dpr,dpr);
 const baseline=h-76, rail=h-58, x=i=>(i-start+.5)*w/size;
 const y=i=>baseline-(baseline-12)*(hi===lo ? .5 : (clip.energy[i]-lo)/(hi-lo));
 const time=index=>(index*clip.seconds/n).toFixed(2)+" s";
 ctx.font="12px system-ui"; const ticks=w<480?3:6;
 for(let j=0;j<=ticks;j++){
   const p=j*w/ticks; ctx.fillStyle="#2b4747";ctx.fillRect(p,0,1,h-26);
   ctx.fillStyle="#aec9c6";ctx.textAlign=j===0?"left":j===ticks?"right":"center";
   ctx.fillText(time(start+j*size/ticks),p,h-5);
 }
 const path=new Path2D(); path.moveTo(0,y(start));
 for(let i=start;i<start+size;i++)path.lineTo(x(i),y(i)); path.lineTo(w,y(start+size-1));
 ctx.strokeStyle="#67dec2";ctx.lineWidth=1.6;ctx.stroke(path);
 path.lineTo(w,baseline); path.lineTo(0,baseline); path.closePath();
 const grad=ctx.createLinearGradient(0,0,0,baseline);
 grad.addColorStop(0,"#56d8bd80");grad.addColorStop(1,"#56d8bd09");ctx.fillStyle=grad;ctx.fill(path);
 // Draw the retained fraction in each pixel bin when the chart is denser than the screen.
 const cols=Math.min(size,w), step=w/cols;
 for(let j=0;j<cols;j++){
   const a=start+Math.floor(j*size/cols), b=start+Math.floor((j+1)*size/cols);
   const v=(prefix[b]-prefix[a])/(b-a);
   ctx.fillStyle="#355356";ctx.fillRect(j*step,rail,Math.max(1,step-1),23);
   ctx.fillStyle="#ffc476";ctx.fillRect(j*step,rail+23*(1-v),Math.max(1,step-1),23*v);
 }
 if(cursor!==null && cursor>=start && cursor<start+size){
   const f=mask[cursor];ctx.fillStyle="#fff";ctx.fillRect(x(cursor),0,1,rail+24);
   const status=method==="merge"?(f?"mid":"member"):(f?"yes":"no");
   $("readout").textContent="#"+cursor+" · ≈ "+time(cursor+.5)+" · log-Mel "+clip.energy[cursor].toFixed(3)+" · "+t(status)
     +" · "+t("through")+" "+prefix[cursor+1]+" / "+(cursor+1);
 } else $("readout").textContent="#"+start+"–"+(start+size-1)+" · "+t("inspect");
 $("window").textContent=t("visible")+"  "+(prefix[start+size]-prefix[start])+" / "+size;
 $("pan").max=n-size; $("pan").value=start; $("pan").disabled=size===n;
 $("minus").disabled=$("reset").disabled=size===n; $("plus").disabled=size<=1;
}
function zoom(count){
 const n=clip.source_tokens;
 const center=cursor===null?start+size/2:cursor+.5;
 size=Math.max(1,Math.min(n,count));start=Math.max(0,Math.min(n-size,Math.floor(center-size/2)));draw();
}
$("lang").onclick=()=>{lang=1-lang; language()};
$("clip").onchange=()=>{clip=clips[+$("clip").value];start=0;size=clip.source_tokens;cursor=null;configure()};
$("method").onchange=()=>{method=$("method").value;configure()};
$("plus").onclick=()=>zoom(Math.ceil(size/2));
$("minus").onclick=()=>zoom(size*2);
$("reset").onclick=()=>zoom(clip.source_tokens);
$("pan").oninput=()=>{start=+$("pan").value;cursor=null;draw()};
canvas.onpointerdown=canvas.onpointermove=e=>{
 const rect=canvas.getBoundingClientRect();
 cursor=start+Math.max(0,Math.min(size-1,Math.floor((e.clientX-rect.left)*size/rect.width)));draw();
};
canvas.onkeydown=e=>{
 if(!["ArrowLeft","ArrowRight"].includes(e.key))return;
 e.preventDefault();cursor=cursor===null?start:Math.max(0,Math.min(clip.source_tokens-1,cursor+(e.key==="ArrowLeft"?-1:1)));
 start=Math.max(cursor-size+1,Math.min(start,cursor));draw();
};
window.addEventListener("resize",draw);language();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--qa", type=Path, nargs="+", help="include matching CPU multiple-choice results"
    )
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve() or (
        args.qa and args.out.resolve() in {p.resolve() for p in args.qa}
    ):
        parser.error("input and output must be distinct")
    try:
        answers = (
            combine_runs([json.loads(p.read_text(encoding="utf-8")) for p in args.qa])
            if args.qa
            else None
        )
        html = render(json.loads(args.input.read_text(encoding="utf-8")), answers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(html, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
