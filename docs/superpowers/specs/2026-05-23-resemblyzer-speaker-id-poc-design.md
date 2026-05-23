# Resemblyzer Live Speaker-ID POC — Design

**Date:** 2026-05-23
**Status:** Draft

## Goal

A small Python POC that listens to the microphone in 1-second chunks, embeds each chunk with [Resemblyzer](https://github.com/resemble-ai/Resemblyzer), and assigns it to either an existing speaker or a newly registered one based on cosine similarity against previously stored embeddings. Output is a per-chunk console line.

## Non-goals

- No persistence — speakers exist only for the lifetime of the process.
- No voice-activity detection or silence handling — every chunk is embedded and matched, even silent ones (per user decision; acknowledged tradeoff is that silence/noise chunks may register as spurious speakers).
- No UI, no file input mode, no diarization replay.

## Stack

- `resemblyzer` — `VoiceEncoder` produces 256-dim utterance embeddings.
- `sounddevice` — microphone capture, 16 kHz mono float32 (matches Resemblyzer's expected input rate).
- `numpy` — cosine similarity math.

## Components

### 1. Mic capture
- Use `sounddevice.rec(frames=16000, samplerate=16000, channels=1, dtype='float32')` for each 1-second chunk.
- Block until the chunk is fully recorded (`sd.wait()`), then hand it to the embedder.
- Flatten to a 1-D `np.ndarray` of length 16000.

### 2. Embedder
- Instantiate `VoiceEncoder()` once at startup (loads the pretrained model into memory).
- Per chunk: `encoder.embed_utterance(chunk)` → 256-dim `np.ndarray`.

### 3. Speaker store
- In-memory: `speakers: dict[str, list[np.ndarray]]`.
- Keys are labels: `"Speaker A"`, `"Speaker B"`, … assigned in registration order.
- Values are lists of every embedding accepted as that speaker so far.

### 4. Matcher (best-of-all)
- For each known speaker, compute cosine similarity between the new embedding and **every** stored embedding for that speaker; the speaker's score is the **max** of those similarities.
- Pick the speaker with the highest score.
- If that score ≥ **THRESHOLD (0.75)**: append the new embedding to that speaker's list, label the chunk with that speaker.
- Else: register a new speaker (next letter in sequence), store the embedding as its first entry, label the chunk as that new speaker.
- Edge case: when the store is empty (first chunk), skip matching entirely and register Speaker A directly.

### 5. Output
- After each chunk, print one line:
  - Match: `[t=Ns] Speaker X (sim=0.82)` where `N` is seconds elapsed since program start (integer).
  - New speaker: `[t=Ns] New speaker registered: Speaker X (sim_best=0.41)` — include the best similarity to any existing speaker so the user can see why it didn't match (`N/A` for the first chunk).
- Run loop continues until `Ctrl-C`, then exits cleanly.

## Data flow

```
mic (1s @ 16kHz mono)
  → np.float32[16000]
  → encoder.embed_utterance → np.float32[256]
  → matcher (best-of-all cosine vs speakers dict, threshold 0.75)
  → either: append to matched speaker's list
            or register new speaker (A, B, C, …)
  → print result line
  → next chunk
```

## File layout

```
resemblizer/
├── main.py            # entire POC (~80 lines)
├── requirements.txt   # resemblyzer, sounddevice, numpy
└── docs/superpowers/specs/2026-05-23-resemblyzer-speaker-id-poc-design.md
```

Single-file POC — no module split needed at this scale.

## Configurable knobs (top of `main.py`)

- `THRESHOLD = 0.75` — cosine similarity cutoff for "same speaker."
- `CHUNK_SECONDS = 1.0` — chunk length.
- `SAMPLE_RATE = 16000` — Resemblyzer's native rate.

## Error handling

- Mic device unavailable: let `sounddevice` raise; print a friendly error and exit.
- `Ctrl-C`: catch `KeyboardInterrupt` at the top level, print a one-line summary (`Registered N speakers across M chunks`) and exit 0.
- No other failure modes need to be handled at POC scope.

## Testing

Manual smoke test only (no automated tests at POC scope):

1. Run `python main.py`.
2. Speak yourself for ~5 seconds — expect Speaker A to be registered on chunk 1 and matched on subsequent chunks with high similarity.
3. Have a second person speak — expect Speaker B to be registered.
4. First person speaks again — expect Speaker A to match again.
5. Silence — observe whether spurious speakers get registered (expected per the no-VAD decision).

## Open follow-ups (out of scope for this POC)

- Voice-activity detection / silence gate to suppress noise-driven new speakers.
- Persistence (pickle / JSON) for cross-session speaker memory.
- Centroid-based matching as a comparison to best-of-all.
- Bounded per-speaker embedding list (e.g. keep the last N) to prevent unbounded memory growth in long sessions.
