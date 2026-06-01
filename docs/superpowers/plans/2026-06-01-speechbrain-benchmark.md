# SpeechBrain Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a mic-based benchmark harness that records audio once and runs it through 4 speaker-embedding encoders (Resemblyzer GE2E, ECAPA-TDNN, X-vector, ResNet), producing 4 independent markdown reports covering load time, RAM delta, per-chunk latency, CPU%, and speaker timeline.

**Architecture:** `EncoderBase` ABC defines `load()` and `embed()`. Four concrete wrappers (Resemblyzer + 3 SpeechBrain) implement it. `BenchmarkRunner` drives sequential isolated runs on a shared list of 1-second float32 chunks, collecting metrics via `psutil` and `time.perf_counter`, writing one report per encoder to `reports/`. `benchmark.py` is the CLI that records mic audio and drives the runner.

**Tech Stack:** Python 3.14, resemblyzer (already installed), speechbrain, torch, sounddevice, numpy, psutil

---

### Task 1: Install deps, scaffold package, update .gitignore

**Files:**
- Modify: `.gitignore`
- Create: `encoders/__init__.py`

- [ ] **Step 1: Install speechbrain and psutil**

```bash
source .venv/bin/activate && pip install speechbrain psutil
```

Expected: packages install without error. SpeechBrain pulls in torchaudio if absent.

- [ ] **Step 2: Verify imports**

```bash
source .venv/bin/activate && python -c "import speechbrain; import psutil; print('ok')"
```

Expected: prints `ok`

- [ ] **Step 3: Scaffold encoder package and output dirs**

```bash
mkdir -p encoders reports models
touch encoders/__init__.py
```

- [ ] **Step 4: Update .gitignore**

Add these two lines to `.gitignore`:

```
models/
reports/
```

- [ ] **Step 5: Commit**

```bash
git add .gitignore encoders/__init__.py
git commit -m "chore: install speechbrain+psutil, scaffold encoder pkg and output dirs"
```

---

### Task 2: EncoderBase ABC

**Files:**
- Create: `encoder_base.py`
- Create: `tests/test_encoders.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_encoders.py`:

```python
import numpy as np
import pytest
from encoder_base import EncoderBase


def test_encoder_base_is_abstract():
    with pytest.raises(TypeError):
        EncoderBase()
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_encoder_base_is_abstract -v
```

Expected: `ModuleNotFoundError` — `encoder_base` doesn't exist yet.

- [ ] **Step 3: Implement EncoderBase**

Create `encoder_base.py`:

```python
from abc import ABC, abstractmethod

import numpy as np


class EncoderBase(ABC):
    name: str
    embed_dim: int

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def embed(self, chunk: np.ndarray) -> np.ndarray: ...
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_encoder_base_is_abstract -v
```

Expected: `PASSED`

- [ ] **Step 5: Commit**

```bash
git add encoder_base.py tests/test_encoders.py
git commit -m "feat: add EncoderBase ABC"
```

---

### Task 3: ResemblyzerEncoder

**Files:**
- Create: `encoders/resemblyzer_enc.py`
- Modify: `tests/test_encoders.py`

- [ ] **Step 1: Add test**

Append to `tests/test_encoders.py`:

```python
from encoders.resemblyzer_enc import ResemblyzerEncoder


def test_resemblyzer_embed_shape():
    enc = ResemblyzerEncoder()
    enc.load()
    chunk = np.zeros(16000, dtype=np.float32)
    emb = enc.embed(chunk)
    assert emb.shape == (256,)
    assert emb.dtype == np.float32
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_resemblyzer_embed_shape -v
```

Expected: `ImportError` — file doesn't exist yet.

- [ ] **Step 3: Implement ResemblyzerEncoder**

Create `encoders/resemblyzer_enc.py`:

```python
import numpy as np
from resemblyzer import VoiceEncoder

from encoder_base import EncoderBase


class ResemblyzerEncoder(EncoderBase):
    name = "Resemblyzer GE2E"
    embed_dim = 256

    def load(self) -> None:
        self._encoder = VoiceEncoder()

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        return self._encoder.embed_utterance(chunk)
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_resemblyzer_embed_shape -v
```

Expected: `PASSED` (VoiceEncoder is already in the venv).

- [ ] **Step 5: Commit**

```bash
git add encoders/resemblyzer_enc.py tests/test_encoders.py
git commit -m "feat: add ResemblyzerEncoder"
```

---

### Task 4: EcapaEncoder

**Files:**
- Create: `encoders/ecapa_enc.py`
- Modify: `tests/test_encoders.py`

- [ ] **Step 1: Add test**

Append to `tests/test_encoders.py`:

```python
import torch
from unittest.mock import MagicMock, patch
from encoders.ecapa_enc import EcapaEncoder


def test_ecapa_embed_shape():
    enc = EcapaEncoder()
    mock_clf = MagicMock()
    mock_clf.encode_batch.return_value = torch.zeros(1, 192)
    with patch("encoders.ecapa_enc.EncoderClassifier.from_hparams", return_value=mock_clf):
        enc.load()
    emb = enc.embed(np.zeros(16000, dtype=np.float32))
    assert emb.shape == (192,)
    assert emb.dtype == np.float32
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_ecapa_embed_shape -v
```

Expected: `ImportError` — file doesn't exist yet.

- [ ] **Step 3: Implement EcapaEncoder**

Create `encoders/ecapa_enc.py`:

```python
import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

from encoder_base import EncoderBase


class EcapaEncoder(EncoderBase):
    name = "ECAPA-TDNN"
    embed_dim = 192

    def load(self) -> None:
        self._clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="models/ecapa",
        )

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        waveform = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0)
        emb = self._clf.encode_batch(waveform)
        return emb.squeeze().detach().numpy().astype(np.float32)
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_ecapa_embed_shape -v
```

Expected: `PASSED`

- [ ] **Step 5: Commit**

```bash
git add encoders/ecapa_enc.py tests/test_encoders.py
git commit -m "feat: add EcapaEncoder"
```

---

### Task 5: XVectorEncoder

**Files:**
- Create: `encoders/xvector_enc.py`
- Modify: `tests/test_encoders.py`

- [ ] **Step 1: Add test**

Append to `tests/test_encoders.py`:

```python
from encoders.xvector_enc import XVectorEncoder


def test_xvector_embed_shape():
    enc = XVectorEncoder()
    mock_clf = MagicMock()
    mock_clf.encode_batch.return_value = torch.zeros(1, 512)
    with patch("encoders.xvector_enc.EncoderClassifier.from_hparams", return_value=mock_clf):
        enc.load()
    emb = enc.embed(np.zeros(16000, dtype=np.float32))
    assert emb.shape == (512,)
    assert emb.dtype == np.float32
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_xvector_embed_shape -v
```

Expected: `ImportError` — file doesn't exist yet.

- [ ] **Step 3: Implement XVectorEncoder**

Create `encoders/xvector_enc.py`:

```python
import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

from encoder_base import EncoderBase


class XVectorEncoder(EncoderBase):
    name = "X-vector"
    embed_dim = 512

    def load(self) -> None:
        self._clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            savedir="models/xvector",
        )

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        waveform = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0)
        emb = self._clf.encode_batch(waveform)
        return emb.squeeze().detach().numpy().astype(np.float32)
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_xvector_embed_shape -v
```

Expected: `PASSED`

- [ ] **Step 5: Commit**

```bash
git add encoders/xvector_enc.py tests/test_encoders.py
git commit -m "feat: add XVectorEncoder"
```

---

### Task 6: ResNetEncoder

**Files:**
- Create: `encoders/resnet_enc.py`
- Modify: `tests/test_encoders.py`

- [ ] **Step 1: Add test**

Append to `tests/test_encoders.py`:

```python
from encoders.resnet_enc import ResNetEncoder


def test_resnet_embed_shape():
    enc = ResNetEncoder()
    mock_clf = MagicMock()
    mock_clf.encode_batch.return_value = torch.zeros(1, 256)
    with patch("encoders.resnet_enc.EncoderClassifier.from_hparams", return_value=mock_clf):
        enc.load()
    emb = enc.embed(np.zeros(16000, dtype=np.float32))
    assert emb.shape == (256,)
    assert emb.dtype == np.float32
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_resnet_embed_shape -v
```

Expected: `ImportError` — file doesn't exist yet.

- [ ] **Step 3: Implement ResNetEncoder**

Create `encoders/resnet_enc.py`:

```python
import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

from encoder_base import EncoderBase


class ResNetEncoder(EncoderBase):
    name = "ResNet"
    embed_dim = 256

    def load(self) -> None:
        self._clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-resnet-voxceleb",
            savedir="models/resnet",
        )

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        waveform = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0)
        emb = self._clf.encode_batch(waveform)
        return emb.squeeze().detach().numpy().astype(np.float32)
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_resnet_embed_shape -v
```

Expected: `PASSED`

- [ ] **Step 5: Commit**

```bash
git add encoders/resnet_enc.py tests/test_encoders.py
git commit -m "feat: add ResNetEncoder"
```

---

### Task 7: BenchmarkRunner

**Files:**
- Create: `benchmark_runner.py`
- Modify: `tests/test_encoders.py`

- [ ] **Step 1: Add test**

Append to `tests/test_encoders.py`:

```python
from benchmark_runner import BenchmarkRunner


class _MockEncoder(EncoderBase):
    name = "Mock"
    embed_dim = 4

    def load(self) -> None:
        pass

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)


def test_benchmark_runner_writes_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()

    chunks = [np.zeros(16000, dtype=np.float32)] * 3
    runner = BenchmarkRunner([_MockEncoder()], chunks, threshold=0.75)
    paths = runner.run_all()

    assert len(paths) == 1
    text = (tmp_path / paths[0]).read_text()
    assert "## Model Load" in text
    assert "## Inference Latency" in text
    assert "## CPU Usage" in text
    assert "## Speaker Timeline" in text
    assert "## Speakers Registered" in text
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_benchmark_runner_writes_report -v
```

Expected: `ImportError` — file doesn't exist yet.

- [ ] **Step 3: Implement BenchmarkRunner**

Create `benchmark_runner.py`:

```python
import time
from datetime import date
from pathlib import Path

import numpy as np
import psutil

from encoder_base import EncoderBase
from speaker_store import SpeakerStore


class BenchmarkRunner:
    def __init__(
        self,
        encoders: list[EncoderBase],
        chunks: list[np.ndarray],
        threshold: float = 0.75,
    ):
        self.encoders = encoders
        self.chunks = chunks
        self.threshold = threshold
        Path("reports").mkdir(exist_ok=True)

    def run_all(self) -> list[str]:
        return [self._run_one(enc) for enc in self.encoders]

    def _run_one(self, encoder: EncoderBase) -> str:
        print(f"\n[{encoder.name}] loading...", flush=True)
        proc = psutil.Process()
        baseline_rss = proc.memory_info().rss

        t0 = time.perf_counter()
        encoder.load()
        load_time = time.perf_counter() - t0
        model_ram = proc.memory_info().rss - baseline_rss

        encoder.embed(self.chunks[0])  # warm-up, not measured

        latencies: list[float] = []
        cpu_samples: list[float] = []
        timeline: list[tuple[int, str, float, bool]] = []
        store = SpeakerStore(threshold=self.threshold)

        proc.cpu_percent(interval=None)  # reset CPU counter

        print(f"[{encoder.name}] running {len(self.chunks)} chunks...", flush=True)
        for i, chunk in enumerate(self.chunks):
            t0 = time.perf_counter()
            emb = encoder.embed(chunk)
            latencies.append((time.perf_counter() - t0) * 1000)
            cpu_samples.append(proc.cpu_percent(interval=None))
            label, score, was_new = store.match_or_register(emb)
            timeline.append((i, label, score, was_new))

        path = self._write_report(encoder, load_time, model_ram, latencies, cpu_samples, timeline, store)
        print(f"[{encoder.name}] report → {path}", flush=True)
        return path

    def _write_report(
        self,
        encoder: EncoderBase,
        load_time: float,
        model_ram: int,
        latencies: list[float],
        cpu_samples: list[float],
        timeline: list[tuple[int, str, float, bool]],
        store: SpeakerStore,
    ) -> str:
        lat = np.array(latencies)
        cpu = np.array(cpu_samples)

        lines = [
            f"# {encoder.name} — Benchmark Report",
            "",
            f"**Date:** {date.today()}  **Chunks:** {len(latencies)}  **Embedding dim:** {encoder.embed_dim}",
            "",
            "## Model Load",
            "| Metric | Value |",
            "|---|---|",
            f"| Load time | {load_time:.2f} s |",
            f"| RAM delta (model) | {model_ram / 1024 ** 2:.0f} MB |",
            "",
            "## Inference Latency (per chunk)",
            "| Metric | Value |",
            "|---|---|",
            f"| Mean | {lat.mean():.1f} ms |",
            f"| p50 | {np.percentile(lat, 50):.1f} ms |",
            f"| p95 | {np.percentile(lat, 95):.1f} ms |",
            f"| p99 | {np.percentile(lat, 99):.1f} ms |",
            f"| Max | {lat.max():.1f} ms |",
            "",
            "## CPU Usage During Inference",
            "| Metric | Value |",
            "|---|---|",
            f"| Mean | {cpu.mean():.1f}% |",
            f"| Peak | {cpu.max():.1f}% |",
            "",
            "## Speaker Timeline",
            "| Time | Speaker | Similarity | New? |",
            "|---|---|---|---|",
        ]

        for i, label, score, was_new in timeline:
            sim = "—" if score == 0.0 else f"{score:.2f}"
            lines.append(f"| t={i}s | {label} | {sim} | {'yes' if was_new else 'no'} |")

        lines += [
            "",
            "## Speakers Registered",
            f"{len(store.speakers)} speakers across {len(latencies)} chunks.",
        ]

        slug = encoder.name.lower().replace(" ", "-")
        path = f"reports/{slug}-report.md"
        Path(path).write_text("\n".join(lines) + "\n")
        return path
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_benchmark_runner_writes_report -v
```

Expected: `PASSED`

- [ ] **Step 5: Commit**

```bash
git add benchmark_runner.py tests/test_encoders.py
git commit -m "feat: add BenchmarkRunner with per-encoder markdown reports"
```

---

### Task 8: benchmark.py CLI

**Files:**
- Create: `benchmark.py`
- Modify: `tests/test_encoders.py`

- [ ] **Step 1: Add test**

Append to `tests/test_encoders.py`:

```python
from benchmark import parse_args


def test_parse_args_defaults():
    args = parse_args([])
    assert args.duration == 30
    assert args.chunk == 1.0
    assert args.threshold == 0.75


def test_parse_args_custom():
    args = parse_args(["--duration", "10", "--chunk", "2.0", "--threshold", "0.8"])
    assert args.duration == 10
    assert args.chunk == 2.0
    assert args.threshold == 0.8
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_parse_args_defaults tests/test_encoders.py::test_parse_args_custom -v
```

Expected: `ImportError` — file doesn't exist yet.

- [ ] **Step 3: Implement benchmark.py**

Create `benchmark.py`:

```python
import argparse
import sys

import numpy as np
import sounddevice as sd

from benchmark_runner import BenchmarkRunner
from encoders.ecapa_enc import EcapaEncoder
from encoders.resemblyzer_enc import ResemblyzerEncoder
from encoders.resnet_enc import ResNetEncoder
from encoders.xvector_enc import XVectorEncoder

SAMPLE_RATE = 16000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Speaker encoder benchmark — records mic audio, runs 4 encoders, writes 4 reports")
    p.add_argument("--duration", type=float, default=30, help="Recording duration in seconds (default: 30)")
    p.add_argument("--chunk", type=float, default=1.0, help="Chunk size in seconds (default: 1.0)")
    p.add_argument("--threshold", type=float, default=0.75, help="SpeakerStore cosine threshold (default: 0.75)")
    return p.parse_args(argv)


def record(duration: float) -> np.ndarray:
    print(f"Recording {duration:.0f}s — speak now...", flush=True)
    frames = int(duration * SAMPLE_RATE)
    audio = sd.rec(frames, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    print("Recording done.", flush=True)
    return audio[:, 0]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    chunk_samples = int(args.chunk * SAMPLE_RATE)

    try:
        audio = record(args.duration)
    except Exception as exc:
        print(f"Recording failed: {exc}", file=sys.stderr)
        return 1

    n = len(audio) // chunk_samples
    if n == 0:
        print("Recording too short to produce any chunks.", file=sys.stderr)
        return 1

    chunks = [audio[i * chunk_samples:(i + 1) * chunk_samples] for i in range(n)]
    print(f"{n} chunks of {args.chunk}s each.", flush=True)

    encoders = [
        ResemblyzerEncoder(),
        EcapaEncoder(),
        XVectorEncoder(),
        ResNetEncoder(),
    ]

    runner = BenchmarkRunner(encoders, chunks, threshold=args.threshold)
    paths = runner.run_all()

    print("\nReports written:")
    for p in paths:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_parse_args_defaults tests/test_encoders.py::test_parse_args_custom -v
```

Expected: both `PASSED`

- [ ] **Step 5: Run the full test suite**

```bash
source .venv/bin/activate && pytest tests/ -v
```

Expected: all tests pass (existing `test_speaker_store.py` tests unchanged, new `test_encoders.py` tests all green).

- [ ] **Step 6: Commit**

```bash
git add benchmark.py tests/test_encoders.py
git commit -m "feat: add benchmark.py CLI — record mic, run 4 encoders, write reports"
```

---

### Task 9: Skip-on-load-failure safety

**Files:**
- Modify: `benchmark_runner.py`
- Modify: `tests/test_encoders.py`

The spec requires: if a model fails to load, skip it with a warning and continue with the rest.

- [ ] **Step 1: Add test**

Append to `tests/test_encoders.py`:

```python
def test_benchmark_runner_skips_failing_encoder(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()

    class _FailEncoder(EncoderBase):
        name = "Fail"
        embed_dim = 4

        def load(self) -> None:
            raise RuntimeError("download failed")

        def embed(self, chunk: np.ndarray) -> np.ndarray:
            return np.zeros(4, dtype=np.float32)

    chunks = [np.zeros(16000, dtype=np.float32)] * 2
    runner = BenchmarkRunner([_FailEncoder(), _MockEncoder()], chunks, threshold=0.75)
    paths = runner.run_all()

    assert len(paths) == 1  # only Mock succeeded
    captured = capsys.readouterr()
    assert "Fail" in captured.out
    assert "skipping" in captured.out.lower()
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_benchmark_runner_skips_failing_encoder -v
```

Expected: `FAILED` — currently a load error crashes `run_all`.

- [ ] **Step 3: Add skip logic to BenchmarkRunner.run_all**

In `benchmark_runner.py`, replace the `run_all` method:

```python
    def run_all(self) -> list[str]:
        paths = []
        for enc in self.encoders:
            try:
                paths.append(self._run_one(enc))
            except Exception as exc:
                print(f"[{enc.name}] load failed — skipping. ({exc})", flush=True)
        return paths
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
source .venv/bin/activate && pytest tests/test_encoders.py::test_benchmark_runner_skips_failing_encoder -v
```

Expected: `PASSED`

- [ ] **Step 5: Run full test suite**

```bash
source .venv/bin/activate && pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add benchmark_runner.py tests/test_encoders.py
git commit -m "feat: skip encoder on load failure, warn and continue"
```

---

### Task 10: Smoke-test the CLI end-to-end (manual)

No mic? Use a short `--duration` and speak a few words. This is a manual verification step.

- [ ] **Step 1: Run the benchmark with a short recording**

```bash
source .venv/bin/activate && python benchmark.py --duration 10
```

Expected output:
```
Recording 10s — speak now...
Recording done.
10 chunks of 1.0s each.

[Resemblyzer GE2E] loading...
[Resemblyzer GE2E] running 10 chunks...
[Resemblyzer GE2E] report → reports/resemblyzer-ge2e-report.md

[ECAPA-TDNN] loading...
Downloading spkrec-ecapa-voxceleb ...   ← first run only
[ECAPA-TDNN] running 10 chunks...
[ECAPA-TDNN] report → reports/ecapa-tdnn-report.md

[X-vector] loading...
[X-vector] running 10 chunks...
[X-vector] report → reports/x-vector-report.md

[ResNet] loading...
[ResNet] running 10 chunks...
[ResNet] report → reports/resnet-report.md

Reports written:
  reports/resemblyzer-ge2e-report.md
  reports/ecapa-tdnn-report.md
  reports/x-vector-report.md
  reports/resnet-report.md
```

- [ ] **Step 2: Spot-check one report**

```bash
cat reports/ecapa-tdnn-report.md
```

Expected: markdown file with all 5 sections (Model Load, Inference Latency, CPU Usage, Speaker Timeline, Speakers Registered) filled with real numbers.

- [ ] **Step 3: Confirm all four report files exist**

```bash
ls reports/
```

Expected: `ecapa-tdnn-report.md  resemblyzer-ge2e-report.md  resnet-report.md  x-vector-report.md`
