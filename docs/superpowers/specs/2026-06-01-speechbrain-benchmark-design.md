# SpeechBrain Benchmark Design

Compare Resemblyzer (GE2E) against three SpeechBrain speaker-embedding models —
ECAPA-TDNN, X-vector, ResNet — using live mic audio. Each model gets an isolated
run on the same shared recording and produces its own markdown report covering
latency, RAM, CPU, and speaker identification results.

---

## 1. Goals

- Run all four encoders on identical audio (same mic recording, same 1-second chunks)
- Measure per-model: model load time, RAM delta, per-chunk latency (mean/p50/p95/p99/max), CPU%
- Re-use existing `SpeakerStore` to produce a speaker timeline per model
- Write four independent markdown reports to `reports/`

---

## 2. Models

| Model | SpeechBrain ID | Embedding dim | Approx. size |
|---|---|---|---|
| Resemblyzer GE2E | n/a (existing) | 256 | ~17 MB |
| ECAPA-TDNN | `speechbrain/spkrec-ecapa-voxceleb` | 192 | ~23 MB |
| X-vector | `speechbrain/spkrec-xvect-voxceleb` | 512 | ~12 MB |
| ResNet | `speechbrain/spkrec-resnet-voxceleb` | 256 | ~80–100 MB |

---

## 3. Architecture

```
benchmark.py  (CLI entry point)
  │
  ├── records N seconds of mic audio → list[np.ndarray] of 1-second chunks
  │      (16 kHz, mono, float32 — same spec as main.py)
  │
  ├── EncoderBase  (ABC in encoder_base.py)
  │     ├── ResemblyzerEncoder   (encoders/resemblyzer_enc.py)
  │     ├── EcapaEncoder         (encoders/ecapa_enc.py)
  │     ├── XVectorEncoder       (encoders/xvector_enc.py)
  │     └── ResNetEncoder        (encoders/resnet_enc.py)
  │
  ├── BenchmarkRunner  (benchmark_runner.py)
  │     for each encoder (sequentially):
  │       1. measure baseline RAM
  │       2. load() + measure load time + RAM delta
  │       3. one warm-up embed() call (discarded)
  │       4. embed() all N chunks — time each, sample CPU%
  │       5. feed embeddings through a fresh SpeakerStore → speaker timeline
  │       6. write reports/<model>-report.md
  │
  └── reports/
        resemblyzer-report.md
        ecapa-report.md
        xvector-report.md
        resnet-report.md
```

---

## 4. Components

### `EncoderBase` (ABC)

```python
class EncoderBase(ABC):
    name: str          # display name, used in report filename
    embed_dim: int     # embedding dimensionality

    def load(self) -> None: ...       # instantiate model; measured for load time + RAM
    def embed(self, chunk: np.ndarray) -> np.ndarray: ...  # 1-second float32 → embedding
```

### Four encoder implementations

Each lives in `encoders/<name>_enc.py` and wraps its respective library:

- **ResemblyzerEncoder** — wraps existing `VoiceEncoder().embed_utterance()`
- **EcapaEncoder** — `speechbrain.inference.speaker.EncoderClassifier` with `spkrec-ecapa-voxceleb`
- **XVectorEncoder** — same class with `spkrec-xvect-voxceleb`
- **ResNetEncoder** — same class with `spkrec-resnet-voxceleb`

SpeechBrain models are downloaded to `models/` on first run (cached thereafter).

### `BenchmarkRunner`

Owns the run loop. Accepts a list of `EncoderBase` instances and the shared chunk list.
For each encoder:

1. `psutil.Process().memory_info().rss` → baseline RAM
2. `time.perf_counter()` around `encoder.load()` → load time; RSS delta → model RAM
3. One warm-up `encoder.embed(chunks[0])` (not timed)
4. Loop over all chunks: `time.perf_counter()` per chunk + `psutil.cpu_percent(interval=None)` → latencies + CPU samples
5. Feed each embedding into a fresh `SpeakerStore(threshold=0.75)` → collect `(t, label, score, was_new)` per chunk
6. Build report dict → write markdown to `reports/<encoder.name>-report.md`

### `benchmark.py` (CLI)

```
python benchmark.py [--duration 30] [--chunk 1.0] [--threshold 0.75]
```

- Records `--duration` seconds at 16 kHz mono
- Prints "Recording..." with a countdown
- Passes chunk list to `BenchmarkRunner`
- Prints report paths when done

---

## 5. Report format (per model)

```markdown
# Resemblyzer GE2E — Benchmark Report

**Date:** 2026-06-01  **Duration:** 30s  **Chunks:** 30  **Embedding dim:** 256

## Model Load
| Metric | Value |
|---|---|
| Load time | 1.23 s |
| RAM delta (model) | 187 MB |

## Inference Latency (per 1-second chunk)
| Metric | Value |
|---|---|
| Mean | 112 ms |
| p50 | 108 ms |
| p95 | 145 ms |
| p99 | 201 ms |
| Max | 234 ms |

## CPU Usage During Inference
| Metric | Value |
|---|---|
| Mean | 42% |
| Peak | 98% |

## Speaker Timeline
| Time | Speaker | Similarity | New? |
|---|---|---|---|
| t=0s | Speaker A | — | yes |
| t=1s | Speaker A | 0.91 | no |
...

## Speakers Registered
3 speakers across 30 chunks.
```

---

## 6. Error handling

- SpeechBrain models download on first run; script prints `Downloading <model>...` and saves to `models/`
- If a model fails to load (network error, missing dep), that encoder is skipped with a warning; remaining encoders still run
- No mic available → exit immediately with a clear message
- `models/` and `reports/` directories are created if they don't exist

---

## 7. Testing

New file: `tests/test_encoders.py`

- Each encoder: `load()` succeeds (mocked model), `embed()` on a 1-second zeros chunk returns correct shape
- `BenchmarkRunner`: with a mock encoder, produces a report file containing expected section headers
- No real model downloads in tests — `load()` is no-op in mock, `embed()` returns a zeros vector of correct dim

Existing `tests/test_speaker_store.py` unchanged.

---

## 8. New files

| File | Purpose |
|---|---|
| `encoder_base.py` | `EncoderBase` ABC |
| `encoders/__init__.py` | package |
| `encoders/resemblyzer_enc.py` | Resemblyzer wrapper |
| `encoders/ecapa_enc.py` | ECAPA-TDNN wrapper |
| `encoders/xvector_enc.py` | X-vector wrapper |
| `encoders/resnet_enc.py` | ResNet wrapper |
| `benchmark_runner.py` | `BenchmarkRunner` |
| `benchmark.py` | CLI entry point |
| `tests/test_encoders.py` | encoder + runner tests |
| `reports/` | output directory (gitignored) |
| `models/` | SpeechBrain model cache (gitignored) |

---

## 9. Configuration knobs

| Flag | Default | Effect |
|---|---|---|
| `--duration` | 30 | Seconds of mic audio to record |
| `--chunk` | 1.0 | Chunk size in seconds |
| `--threshold` | 0.75 | SpeakerStore cosine threshold |
