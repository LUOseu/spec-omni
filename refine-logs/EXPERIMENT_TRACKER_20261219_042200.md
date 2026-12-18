# PulseSpec 0.2 execution tracker

| ID | Stage | Scope | State | Evidence |
|---|---|---|---|---|
| T1 | RTF and profile | 3090 and A6000 | DONE | results/v02/profile-*.json, results/tts-06-wave*.json |
| T2 | Parameter changes | Five presets, six passes, two prompts | DONE | results/v02/tts-presets.json |
| T3 | Waveform comparisons | BF16, 0.6B and 1.7B, original prompts and transfer set | DONE | results/v02/tts-*.json |
| T4 | Third-party controls | 3090 pilot and four-way A6000 control | DONE | results/v02/tts-a6-*.json, results/v02/tts-competitor.json |
| L1 | Known-law testing | HF 4.57.3 and 5.11.0, vLLM 0.11.0 and 0.22.1, HTTP | DONE | results/v02/lut*.json |
| N1 | Ascend | Second notebook, same version | DONE | results/v02/gelu-replica.json |
| O1 | Attribution | Crossed implementation × shape | DONE | results/v02/ora-attr.json |
| O2 | Native drafter | Upstream CPU path and functional smoke | DONE | results/v02/dflash-oracle.json, results/v02/ora-cpu.json |
| O3 | Held-out generation | 8 pilot, 82 full, 8 long probes | DONE | results/v02/ora-{live,82,long}.json |
| O4 | Prefill | Default and per-length warm-up | DONE | results/v02/ora-{prefill,warm}.json |
| R1 | Release | Audit and checksums | DONE | results/v02/SHA256SUMS |

The 3090 became unreachable during an optional compatibility-stack follow-up.
The independent A6000 sweep reran upstream, the plugin, faster-qwen3-tts and
the dependency control on one device. The initial vLLM context-length failure
is a separate pilot. The 0.1 milestones are in the dated tracker snapshots.
