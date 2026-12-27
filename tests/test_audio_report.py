import importlib.util
import json
from pathlib import Path

import pytest

from pulsespec.audio_bench import score

spec = importlib.util.spec_from_file_location(
    "audio_report", Path(__file__).resolve().parents[1] / "scripts" / "audio_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def sample(path, method, model="Qwen"):
    rows = []
    for i, (task, answer) in enumerate([("qa", "A"), ("qa", "B"), ("asr", "Good morning")]):
        ratio = 1.0 if method == "full" else 0.5
        rid = f"{method}-{i}"
        trace = dict(
            selector=method,
            method=method,
            namespace="test",
            budget_ms=0.1,
            ratio=ratio,
            source_tokens=20,
            kept_tokens=int(20 * ratio),
            features=None,
            rid=rid,
        )
        response = answer if i or method == "full" else "</td><script>alert(1)</script>"
        rows.append(
            dict(
                run_id=method,
                rid=rid,
                run_size=3,
                id=f"row-{i}",
                audio_id=f"clip-{i // 2}",
                manifest_index=i,
                ordinal=i,
                model=model,
                method=method,
                ratio=ratio,
                trace=trace,
                task=task,
                category='a"<img>',
                answer=answer,
                response=response,
                finish_reason="stop",
                audio_sha256="ff" * 32,
                prompt_sha256="ee" * 32,
                phase="followup" if i == 1 else "first",
                order="grouped",
                concurrency=1,
                temperature=0,
                max_tokens=16,
                ttft_ms=10.0,
                e2e_ms=20.0,
                start_ms=i * 25.0,
                usage=None,
                cached_tokens=None,
                audio_tokens=None,
                completion_tokens=None,
                prompt_tokens=None,
                **score(task, answer, response),
            )
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_offline_report(tmp_path):
    a = sample(tmp_path / "full.jsonl", "full")
    b = sample(tmp_path / "merge.jsonl", "merge")
    html = report.render(a, b)
    assert 'data-quality="regression"' in html
    assert "准确率变化 -50.00" in html and "词错率变化 +0.00" in html
    assert "缓存 —" in html and "音频 Token 10 / 20" in html
    assert "2 段录音" in html and "3 个请求" in html
    assert html.count("<script>") == 1 and "<img>" not in html and "&lt;script&gt;" in html
    with pytest.raises(ValueError, match="model"):
        report.render(a, sample(tmp_path / "other.jsonl", "merge", "other"))
