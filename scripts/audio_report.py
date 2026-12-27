"""Render a self-contained, searchable comparison of two validated audio benchmark runs."""

import argparse
from html import escape
from pathlib import Path

from pulsespec.audio_bench import compare_runs, read_run

HEAD = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">
<title>Spec-Omni · 音频推理对照</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:36px 5vw 68px;max-width:1380px;color:#142938;background:#f4f6f7;
font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
small,p,.muted,label{color:#4d6270}
small{display:block;font-size:13px}
h1,h2,p{margin:0}h1{font-size:clamp(25px,4.2vw,40px);margin:5px 0}
h2{font-size:19px;margin:26px 0 12px}
h3{font-size:16px;margin:0 0 4px}
.brand{font:bold 12px ui-monospace,monospace;letter-spacing:2px;color:#006359}
a{color:inherit}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
article,.box{background:#fff;border:1px solid #d5dfe6;border-radius:12px}
article{padding:16px}.box{overflow:auto}
strong{font-size:21px}.a{color:#345da0}.b{color:#007667}
.bar{margin:6px 0;height:5px;background:#edf0f4;border-radius:4px}
.bar i{display:block;height:100%;background:currentColor;border-radius:4px}
table{width:100%;text-align:left;border-spacing:0;font-size:14px}
th,td{padding:11px 15px;border-bottom:1px solid #e6eaed;vertical-align:top}
th{white-space:nowrap;background:#f8fafb;font-weight:600}
tr:last-child td{border-bottom:0}tbody tr:hover{background:#f2fbfa}
.alert{color:#a53621}.ok{color:#006359}.answer{min-width:145px;max-width:340px}
td,p,small{overflow-wrap:anywhere}td:first-child{min-width:140px;max-width:230px}
.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:12px}
input,select{font:inherit;border:1px solid #aec1cd;border-radius:7px;background:white;
padding:6px 9px;width:100%;color:#142938}label{max-width:100%}output{align-self:end;margin:0 0 8px auto}
footer{margin-top:20px;font-size:13px;color:#4d6270}footer p{margin:3px 0}
@media(max-width:600px){body{padding:22px 12px}.grid{grid-template-columns:1fr 1fr}
article{padding:10px}strong{font-size:17px}table{font-size:13px}th,td{padding:8px}}
</style></head><body>
<div class="brand">SPEC-OMNI / AUDIO BENCHMARK</div>
<h1>音频推理对照</h1>
"""

END = """
</tbody></table></div>
<footer>
<p>首字延迟从客户端发起请求计至第一个非空文本增量。缓存数包含可复用的文本前缀。</p>
<p>每行的音频 Token 优先采用服务端追踪记录中的保留数与原始数。无追踪时只显示 API 报告的音频 Token。缺失值以 — 表示。</p>
<p>质量差值按候选减去基线计算。95% 区间按录音分组重采样 1,000 次。首问和追问按提交顺序区分。</p>
</footer>
<script>
const byId=id=>document.getElementById(id);
const rows=Array.from(document.querySelectorAll('#examples tr'));
function update(){
 const term=byId('query').value.trim().toLowerCase();
 const phase=byId('phase').value;
 const quality=byId('quality').value;
 let count=0;
 for(const row of rows){
   row.hidden=!row.textContent.toLowerCase().includes(term)||
      (phase && row.dataset.phase!==phase)||(quality && row.dataset.quality!==quality);
   if(!row.hidden) count++;
 }
 byId('count').textContent=count+' / '+rows.length+' 条';
}
for(const id of ['query','phase','quality']) byId(id).addEventListener('input',update);
update();
</script></body></html>
"""

FILTERS = """
<h2>逐条回答</h2>
<div class="toolbar">
<label>筛选<input id="query" type="search" placeholder="录音、题号、类别、回答"></label>
<label>提问顺序<select id="phase"><option value="">全部</option><option value="first">首问</option>
<option value="followup">追问</option></select></label>
<label>质量变化<select id="quality"><option value="">全部</option>
<option value="regression">退步</option><option value="recovery">改善</option>
<option value="same">得分不变</option></select></label>
<output id="count" aria-live="polite"></output></div>
<div class="box"><table><thead><tr><th>录音 / 题号</th><th>标准答案</th>
<th class="a">基线</th><th class="b">候选</th></tr></thead><tbody id="examples">
"""


def label(summary):
    ratio = summary["ratio"]
    return escape(summary["method"]) + (f" · {ratio:.0%}" if ratio is not None else "")


def metric(title, a, b, fmt):
    cells = []
    scale = max(a or 0, b or 0) or 1
    for css, number in (("a", a), ("b", b)):
        value = format(number, fmt) if number is not None else "—"
        width = (number or 0) * 100 / scale
        cells.append(
            f'<strong class="{css}">{value}</strong>'
            f'<div class="bar {css}"><i style="width:{width:.2f}%"></i></div>'
        )
    return "<article><h3>" + title + "</h3>" + "".join(cells) + "</article>"


def quality(row):
    return int(row["correct"]) if row["task"] == "qa" else -row["edits"]


def answer(row):
    trace = row.get("trace")
    audio = (
        f"{trace['kept_tokens']:,} / {trace['source_tokens']:,}"
        if trace
        else integer(row["audio_tokens"])
    )
    status = (
        ("正确" if row["correct"] else "错误")
        if row["task"] == "qa"
        else (f"编辑 {row['edits']} / {row['words']} 词")
    )
    cap = " · 达到长度上限" if row["finish_reason"] == "length" else ""
    return (
        f'<td class="answer">{escape(row["response"])}<small>{status}{cap}</small>'
        f"<small>首字 {row['ttft_ms']:.1f} ms · 缓存 {integer(row['cached_tokens'])}</small>"
        f"<small>音频 Token {audio}</small></td>"
    )


def integer(value):
    return "—" if value is None else f"{value:,}"


def example(a, b):
    delta = quality(b) - quality(a)
    change, tag = (
        ("regression", '<b class="alert">退步</b>')
        if delta < 0
        else ("recovery", '<b class="ok">改善</b>')
        if delta > 0
        else ("same", "")
    )
    phase = "首问" if a["phase"] == "first" else "追问"
    return (
        f'<tr data-phase="{escape(a["phase"])}" data-quality="{change}">'
        f"<td>{escape(a['audio_id'])}<small>{escape(a['id'])}</small>"
        f"<small>{escape(a['category'])} · {phase} {tag}</small></td>"
        f'<td class="answer">{escape(a["answer"])}</td>{answer(a)}{answer(b)}</tr>'
    )


def render(baseline, candidate):
    comparison = compare_runs(baseline, candidate)
    left, right = read_run(baseline), read_run(candidate)
    a, b = comparison["baseline"], comparison["candidate"]
    rows = sorted(left.values(), key=lambda row: row["manifest_index"])
    recordings = len({row["audio_id"] for row in rows})
    pieces = [
        HEAD,
        f"<p>{escape(a['model'])} · {recordings} 段录音 · {len(rows)} 个请求 · "
        f"并发 {int(a['concurrency'])} · {escape(a['order'])}</p>",
        f'<h2><span class="a">基线 {label(a)}</span>　<span class="b">候选 {label(b)}</span></h2>',
        '<div class="grid">',
        metric("P95 首字延迟 · ms", a["ttft"]["p95_ms"], b["ttft"]["p95_ms"], ",.1f"),
        metric("请求数 / 秒", a["requests_per_s"], b["requests_per_s"], ".2f"),
    ]
    if a["qa"]:
        pieces.extend(
            [
                metric("问答准确率", a["accuracy"], b["accuracy"], ".2%"),
                metric("答对题数 / 秒", a["correct_per_s"], b["correct_per_s"], ".2f"),
            ]
        )
    if a["asr"]:
        pieces.append(metric("转写词错率", a["wer"], b["wer"], ".2%"))
    pieces.append("</div><h2>配对结果</h2>")
    for task, name in (("accuracy", "准确率"), ("wer", "词错率")):
        delta, ci = comparison[task + "_delta"], comparison[task + "_delta_ci95"]
        if delta is not None:
            bounds = f"{ci[0] * 100:+.2f} 至 {ci[1] * 100:+.2f}" if ci else "—"
            pieces.append(f"<p>{name}变化 {delta * 100:+.2f} 个百分点，95% 区间 {bounds}</p>")
    pieces.append(
        '<div class="box"><table><thead><tr><th>路径</th><th>首问 P95 · ms</th>'
        "<th>追问 P95 · ms</th><th>音频 Token</th><th>已缓存 / 提示 Token</th>"
        "<th>输出 Token</th><th>触顶</th></tr></thead><tbody>"
    )
    for summary in (a, b):
        usage = summary["usage"]
        cells = [label(summary)]
        for phase in ("first", "followup"):
            group = summary["by_phase"].get(phase)
            cells.append(f"{group['ttft']['p95_ms']:.1f}" if group else "—")
        cells.extend(
            [
                integer(usage.get("kept_tokens", usage["audio_tokens"])),
                f"{integer(usage['cached_tokens'])} / {integer(usage['prompt_tokens'])}",
                integer(usage["completion_tokens"]),
                integer(summary["capped"]),
            ]
        )
        pieces.append("<tr><td>" + "</td><td>".join(cells) + "</td></tr>")
    pieces.extend(["</tbody></table></div>", FILTERS])
    pieces.extend(example(row, right[row["id"]]) for row in rows)
    pieces.append(END)
    return "\n".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        document = render(args.baseline, args.candidate)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(document)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
