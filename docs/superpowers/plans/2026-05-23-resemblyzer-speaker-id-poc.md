# Resemblyzer Live Speaker-ID POC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python POC that listens to the mic in 1-sec chunks, embeds each with Resemblyzer, and labels it as an existing or newly-registered speaker via best-of-all cosine similarity.

**Architecture:** Two-file Python project. `speaker_store.py` holds pure, easily-tested logic: a `SpeakerStore` class wrapping a `dict[label, list[embedding]]` with a `match_or_register(emb) -> (label, score, was_new)` method using best-of-all cosine similarity against threshold 0.75. `main.py` wires `sounddevice` mic capture → `Resemblyzer.VoiceEncoder` embedding → `SpeakerStore` → console output, looping until Ctrl-C. The split keeps tests free of audio/ML deps.

**Tech Stack:** Python 3.10+, `resemblyzer`, `sounddevice`, `numpy`, `pytest`.

**Reference spec:** [docs/superpowers/specs/2026-05-23-resemblyzer-speaker-id-poc-design.md](../specs/2026-05-23-resemblyzer-speaker-id-poc-design.md)

---

### Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `speaker_store.py` (empty placeholder for now)
- Create: `main.py` (empty placeholder for now)
- Create: `tests/__init__.py` (empty)
- Create: `tests/test_speaker_store.py` (empty placeholder for now)

- [ ] **Step 1: Create `requirements.txt`**

```
resemblyzer==0.1.4
sounddevice==0.4.7
numpy>=1.26,<2.0
pytest>=8.0
```

(Note: `numpy<2.0` because Resemblyzer 0.1.4 has not been validated against NumPy 2.x at the time of this POC. If install fails, relax the constraint and retry.)

- [ ] **Step 2: Create `.gitignore`**

```
__pycache__/
*.pyc
.venv/
venv/
.pytest_cache/
*.egg-info/
.DS_Store
```

- [ ] **Step 3: Create placeholder files**

`speaker_store.py`:
```python
# SpeakerStore implementation goes here.
```

`main.py`:
```python
# Mic capture + embedding + matching loop goes here.
```

`tests/__init__.py`: (empty file — just `touch tests/__init__.py`)

`tests/test_speaker_store.py`:
```python
# Tests for SpeakerStore go here.
```

- [ ] **Step 4: Create a virtualenv and install deps**

Run:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Expected: pip resolves and installs all four packages. Resemblyzer will also pull in `librosa`, `torch`, `webrtcvad`, etc. — first install may take 1–2 minutes.

If the install fails on `numpy<2.0`, edit `requirements.txt` to `numpy` (no version pin) and retry.

- [ ] **Step 5: Verify the install works**

Run:
```bash
python -c "from resemblyzer import VoiceEncoder; import sounddevice, numpy; print('ok')"
```

Expected: prints `ok` on its own line. (You may see TensorFlow/Torch warnings on stderr — those are fine as long as `ok` prints.)

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .gitignore speaker_store.py main.py tests/
git commit -m "chore: scaffold POC project and install deps"
```

---

### Task 2: SpeakerStore — TDD (registration + matching)

**Files:**
- Modify: `speaker_store.py` (full implementation)
- Modify: `tests/test_speaker_store.py` (full test suite)

The store has one public method, `match_or_register(emb) -> (label, score, was_new)`, plus a `speakers` property exposing the internal dict for debugging. All other state is private. We TDD this end-to-end since it is the only piece with real logic.

- [ ] **Step 1: Write the failing test for first-chunk registration**

Replace `tests/test_speaker_store.py` with:

```python
import numpy as np
import pytest

from speaker_store import SpeakerStore


def _emb(seed: int, dim: int = 256) -> np.ndarray:
    """Deterministic L2-normalized fake embedding."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_first_chunk_registers_speaker_a():
    store = SpeakerStore(threshold=0.75)
    label, score, was_new = store.match_or_register(_emb(1))
    assert label == "Speaker A"
    assert was_new is True
    assert score == 0.0  # no prior speakers to compare to
    assert list(store.speakers.keys()) == ["Speaker A"]
    assert len(store.speakers["Speaker A"]) == 1
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_speaker_store.py -v`
Expected: FAIL with `ImportError: cannot import name 'SpeakerStore'` (or similar — the class doesn't exist yet).

- [ ] **Step 3: Implement just enough to pass**

Replace `speaker_store.py` with:

```python
import string

import numpy as np


class SpeakerStore:
    """In-memory speaker registry using best-of-all cosine similarity matching."""

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold
        self._speakers: dict[str, list[np.ndarray]] = {}

    @property
    def speakers(self) -> dict[str, list[np.ndarray]]:
        return self._speakers

    def match_or_register(self, emb: np.ndarray) -> tuple[str, float, bool]:
        if not self._speakers:
            label = self._next_label()
            self._speakers[label] = [emb]
            return label, 0.0, True
        raise NotImplementedError

    def _next_label(self) -> str:
        idx = len(self._speakers)
        if idx >= len(string.ascii_uppercase):
            raise RuntimeError("POC supports at most 26 speakers")
        return f"Speaker {string.ascii_uppercase[idx]}"
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_speaker_store.py -v`
Expected: PASS — `test_first_chunk_registers_speaker_a PASSED`.

- [ ] **Step 5: Write the failing test for matching an existing speaker**

Append to `tests/test_speaker_store.py`:

```python
def test_similar_embedding_matches_existing_speaker():
    store = SpeakerStore(threshold=0.75)
    e1 = _emb(1)
    store.match_or_register(e1)

    # A near-identical embedding (same seed, tiny noise) should match Speaker A.
    rng = np.random.default_rng(99)
    noise = rng.standard_normal(256).astype(np.float32) * 0.01
    e1_noisy = e1 + noise
    e1_noisy = e1_noisy / np.linalg.norm(e1_noisy)

    label, score, was_new = store.match_or_register(e1_noisy)
    assert label == "Speaker A"
    assert was_new is False
    assert score >= 0.75
    assert len(store.speakers["Speaker A"]) == 2  # new embedding appended
```

- [ ] **Step 6: Run the test to verify it fails**

Run: `pytest tests/test_speaker_store.py -v`
Expected: the new test FAILs with `NotImplementedError`.

- [ ] **Step 7: Implement matching**

Replace the body of `match_or_register` in `speaker_store.py` with the full implementation:

```python
    def match_or_register(self, emb: np.ndarray) -> tuple[str, float, bool]:
        if not self._speakers:
            label = self._next_label()
            self._speakers[label] = [emb]
            return label, 0.0, True

        best_label = None
        best_score = -1.0
        for label, embs in self._speakers.items():
            score = max(_cosine(emb, e) for e in embs)
            if score > best_score:
                best_score = score
                best_label = label

        if best_score >= self.threshold:
            self._speakers[best_label].append(emb)
            return best_label, float(best_score), False

        new_label = self._next_label()
        self._speakers[new_label] = [emb]
        return new_label, float(best_score), True
```

And add the cosine helper at module level (above the class):

```python
def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
```

- [ ] **Step 8: Run the tests to verify both pass**

Run: `pytest tests/test_speaker_store.py -v`
Expected: both tests PASS.

- [ ] **Step 9: Write the failing test for registering a second distinct speaker**

Append to `tests/test_speaker_store.py`:

```python
def test_dissimilar_embedding_registers_new_speaker():
    store = SpeakerStore(threshold=0.75)
    store.match_or_register(_emb(1))

    # A completely unrelated embedding (different seed) should NOT match.
    label, score, was_new = store.match_or_register(_emb(500))
    assert label == "Speaker B"
    assert was_new is True
    assert score < 0.75
    assert set(store.speakers.keys()) == {"Speaker A", "Speaker B"}


def test_labels_advance_alphabetically():
    store = SpeakerStore(threshold=0.75)
    labels = []
    # Five mutually-dissimilar random embeddings → A, B, C, D, E.
    for seed in [1, 500, 1000, 2000, 3000]:
        label, _, was_new = store.match_or_register(_emb(seed))
        assert was_new is True
        labels.append(label)
    assert labels == ["Speaker A", "Speaker B", "Speaker C", "Speaker D", "Speaker E"]
```

- [ ] **Step 10: Run the tests to verify both new ones pass**

Run: `pytest tests/test_speaker_store.py -v`
Expected: all four tests PASS.

(If the dissimilarity tests fail because two random unit vectors happen to have cosine ≥ 0.75 in 256 dims — extremely unlikely but possible — pick different seeds until they pass. In 256 dims, random unit vectors typically have |cosine| < 0.15.)

- [ ] **Step 11: Commit**

```bash
git add speaker_store.py tests/test_speaker_store.py
git commit -m "feat: implement SpeakerStore with best-of-all cosine matching"
```

---

### Task 3: Main Loop — Mic Capture, Embedding, Output

**Files:**
- Modify: `main.py` (full implementation)

This task wires the encoder, mic capture, store, and console output. There are no automated tests — Resemblyzer + a live mic do not lend themselves to unit testing at this scale. We verify by running the program in Task 4.

- [ ] **Step 1: Write the main loop**

Replace `main.py` with:

```python
import sys
import time

import numpy as np
import sounddevice as sd
from resemblyzer import VoiceEncoder

from speaker_store import SpeakerStore

THRESHOLD = 0.75
CHUNK_SECONDS = 1.0
SAMPLE_RATE = 16000


def record_chunk() -> np.ndarray:
    frames = int(CHUNK_SECONDS * SAMPLE_RATE)
    audio = sd.rec(frames, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return audio.flatten()


def main() -> int:
    print("Loading VoiceEncoder...", flush=True)
    encoder = VoiceEncoder()
    store = SpeakerStore(threshold=THRESHOLD)

    print(f"Listening (chunk={CHUNK_SECONDS}s, threshold={THRESHOLD}). Ctrl-C to stop.", flush=True)
    start = time.monotonic()
    chunks = 0

    try:
        while True:
            audio = record_chunk()
            emb = encoder.embed_utterance(audio)
            label, score, was_new = store.match_or_register(emb)
            t = int(time.monotonic() - start)
            chunks += 1
            if was_new:
                if chunks == 1:
                    print(f"[t={t}s] New speaker registered: {label} (first chunk)", flush=True)
                else:
                    print(f"[t={t}s] New speaker registered: {label} (sim_best={score:.2f})", flush=True)
            else:
                print(f"[t={t}s] {label} (sim={score:.2f})", flush=True)
    except KeyboardInterrupt:
        print(f"\nStopped. Registered {len(store.speakers)} speakers across {chunks} chunks.", flush=True)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Sanity-check the module imports cleanly**

Run:
```bash
python -c "import main; print('ok')"
```

Expected: prints `ok`. (TF/Torch warnings on stderr are fine.) This catches syntax/import errors before we run the live program.

- [ ] **Step 3: Run the full test suite to make sure nothing regressed**

Run: `pytest -v`
Expected: all four `test_speaker_store.py` tests PASS. (No tests exist for `main.py` — that's expected.)

- [ ] **Step 4: Commit**

```bash
git add main.py
git commit -m "feat: add mic capture + encoder + output loop"
```

---

### Task 4: Manual Smoke Test

**Files:** none (manual verification)

This task is a checklist run by a human at the terminal. There is no code to write — only steps to follow and observations to record.

- [ ] **Step 1: Confirm mic permissions**

On macOS, the first time `sounddevice` requests the mic, the OS will prompt for permission. Open System Settings → Privacy & Security → Microphone and make sure your terminal app (Terminal, iTerm2, VS Code, etc.) is enabled.

- [ ] **Step 2: Run the program**

```bash
source .venv/bin/activate
python main.py
```

Expected: see `Loading VoiceEncoder...` then `Listening (chunk=1.0s, threshold=0.75). Ctrl-C to stop.`

- [ ] **Step 3: Speak yourself for ~5 seconds**

Expected output pattern (similarity values will vary):
```
[t=1s] New speaker registered: Speaker A (first chunk)
[t=2s] Speaker A (sim=0.86)
[t=3s] Speaker A (sim=0.84)
[t=4s] Speaker A (sim=0.88)
[t=5s] Speaker A (sim=0.85)
```

If Speaker B (or C, D…) gets registered while only you are speaking, the threshold may be too strict for your voice — consider lowering `THRESHOLD` in `main.py` to 0.70 and re-running.

- [ ] **Step 4: Have a second person speak for ~5 seconds**

Expected: chunk 6 (or whenever they start) registers as Speaker B, and subsequent chunks of their voice match Speaker B.

- [ ] **Step 5: First person speaks again**

Expected: matches Speaker A again.

- [ ] **Step 6: Observe silence behavior**

Stop speaking and let the room go quiet for ~5 seconds.

Expected (per the no-VAD design decision): silent chunks will produce noisy embeddings and **may** register spurious speakers (Speaker C, D, …) or get matched to existing speakers somewhat arbitrarily. This is a known POC limitation; record what you see for the follow-up VAD work.

- [ ] **Step 7: Stop with Ctrl-C**

Expected: program prints `Stopped. Registered N speakers across M chunks.` and exits cleanly with code 0.

- [ ] **Step 8: Final commit (only if any tweaks were made)**

If you adjusted `THRESHOLD` or any other knob during testing, commit the change:

```bash
git add main.py
git commit -m "chore: tune threshold based on smoke test"
```

Otherwise skip this step.
