# Audio inputs for Spec-Omni

Run from the checkout after `python -m pip install -e .`. The two-article
smoke test needs Python and network access. The script downloads the RACE index,
the pinned file inventory, and each selected article's questions and audio.
It verifies the index checksum and the SHA-256 of every WAV against the Hub's
file metadata.

```bash
python scripts/prepare_audio.py race --limit 2 --out .scratch/data/race.jsonl
```

This produces seven questions across two recordings. Pass the JSONL file to the
[benchmark client](AUDIO_BENCH.md). Keep the adjacent `audio/` directory when
moving the manifest. Each manifest has a `.meta.json` sidecar with the precise
source revision, requested limit, counts and manifest digest. Store these
sidecars with experiment records. Keep media out of version control.

## The RACE split is reconstructed

The [AudioMarathon RACE files](https://huggingface.co/datasets/AudioMarathon/AudioMarathon/tree/68dd695283723a78d850895466b9a380f630b561/race_audio)
and the published JSON index disagree at the pinned revision. Counting the index
alone would produce an unusable evaluation.

| Inventory check | Count |
|---|---:|
| Questions in the published index | 820 |
| Distinct WAV paths referenced by the index | 237 |
| Referenced paths present in the file inventory | 99 |
| Referenced paths present after skipping the first 100 sorted index paths | 0 |
| WAVs under the actual test tree | 613 |
| WAVs with per-article metadata | 610 |
| Candidate articles after both exclusions | 424 |

Use the label **race-rebuilt**. The script reads individual article metadata,
excludes *all* paths from the published index, and excludes the first 100
sorted WAV paths in the actual tree. These rules conservatively cover both
interpretations of the [Triage fit notes](https://github.com/kyoungjunpark/triage/blob/main/priors/clips/NOTES.md)
and [Qwen3 prior manifest](https://github.com/kyoungjunpark/triage/blob/main/priors/clips/qwen3_omni_30b.json).
The latter lacks enumerated RACE fit IDs. These exclusions cannot establish
independence from an unknown earlier dataset snapshot.

The tree lists 1,500 individual question files for those 424 candidates,
including 411 articles with multiple questions. Report actual validated
counts from the sidecar after preparation. Scores for this subset should
stay separate from published RACE benchmark scores. The first two articles
are for integration testing only. Avoid tuning on evaluation questions.

## Preparing the other datasets

Install the optional readers in the data preparation environment. These
commands use public parquet files, with no dataset-specific executable code.

```bash
python -m pip install 'pyarrow>=16' 'huggingface-hub>=0.24' 'soundfile>=0.12' 'numpy>=1.24' 'scipy>=1.10'
python scripts/prepare_audio.py race --out .scratch/data/race-rebuilt.jsonl
python scripts/prepare_audio.py mmau --out .scratch/data/mmau.jsonl
python scripts/prepare_audio.py librispeech --out .scratch/data/test-other.jsonl
python scripts/prepare_audio.py yodas --limit 1200 --out .scratch/data/train.jsonl
```

| Command | Source and usage |
|---|---|
| `mmau` | [MMAU-test-mini](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini) contains 1,000 multiple-choice items. Retain the supplied 2, 4, 5 or 8 options, even if some option texts repeat. Group by sound, speech and music. |
| `librispeech` | [LibriSpeech test-other](https://huggingface.co/datasets/openslr/librispeech_asr) supplies English transcripts for WER. This avoids the test-clean examples used in prior fitting. |
| `yodas` | [YODAS2-MCQA](https://huggingface.co/datasets/yophis/yodas2-mcqa) supplies the first 1,200 rows of the two-minute training split by default. Numeric choices and answers are converted to letters. Use only for [policy calibration](AUDIO_BUDGET.md). |

`--limit` counts whole articles for RACE, and consecutive source rows for
parquet datasets. Limits select deterministic prefixes. Parquet downloads use
the local HF cache and fetch complete shards when needed. Allow about 1.21 GB
for the MMAU shard, 333 MB for LibriSpeech and 4.7 GB for the first four YODAS
shards covering 1,200 rows, plus space for the generated WAV files. The full
RACE run transfers hundreds of files. Run it from a stable network.

## Manifest conventions

Each line contains `id`, `audio_id`, `audio`, `task`, `category`, `question`
and `answer`. QA rows also include `choices` without option labels. The
answer is an uppercase letter for QA or the reference transcript for ASR.
Audio paths are relative to the manifest. All WAVs are mono 16 kHz PCM16.
The stored WAV's full SHA-256 is its `audio_id`, so repeated questions share
the same recording. For the parquet sources the conversion averages channels,
resamples as necessary and clips rounded samples to the signed 16-bit range.

Grouping by content prevents an identical exported WAV from appearing in two
training partitions. Different excerpts of the same original video may have
different hashes. YODAS does not expose a source-video ID in these rows.
The benchmark and training steps add model-specific features separately.

## Can I reuse a manifest made on another system?

Freeze one export before running comparisons. On the [MMAU mini shard](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini/tree/ccd9696c0111ea7060827598f310558df0b71b0a),
we verified the same 1,213,407,227 source bytes on both hosts. The SHA-256
was `54b76f440db843546f9ad49a1518cc22371f63a266f034ba6bd4343b7b6fde86`.
All 1,000 questions, answer letters and groups of repeated recordings
matched. The exported WAV hashes differed for 41 of 904 recordings,
affecting 46 questions. Across 207,702,234 mono samples, 9,923 differed by
one signed PCM16 unit. This is enough to change a content-based cache key.

The [digest and sample comparison](audits/mmau-inputs.json) records the first
change and the maximum absolute difference for each affected recording.
We checked equality by file digest and decoded the mismatched pairs. Both
hosts used SciPy 1.17.1, PyArrow 27.0.0 and libsndfile 1.2.2. macOS arm64
used NumPy 2.2.6 and SoundFile 0.14.0. Linux x86-64 used NumPy 2.4.6 and
SoundFile 0.13.1. The comparison cannot isolate which dependency or CPU
path caused the change. The serving experiment uses the Linux export for
every arm. Its manifest SHA-256 is
`6dce458195af28798694d2f0386e7e0e9335f7b5bed0f548f46d0c9655453d93`.

```bash
python scripts/compare_audio_inputs.py data/first/mmau.jsonl data/second/mmau.jsonl \
  --out runs/pcm-inputs.json
```

Different recording digests return 1, including WAV header changes.
The comparator checks grouping, duration, question identity and file
checksums before reporting PCM deltas. Invalid pairs return 2.
