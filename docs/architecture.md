# Speaker Identification — Implementation

Describes the current code: [main.py](../main.py) and
[speaker_store.py](../speaker_store.py). Embedding lifecycle, memory layout,
decision logic, and time/space costs.

---

## 1. Pipeline

```
mic (continuous, never blocks)
  │
  │  sd.InputStream callback (background audio thread)
  │     └─ pushes each captured frame (np.float32 mono) onto audio_q
  ▼
audio_q : queue.Queue[np.ndarray]
  │
  ▼
main loop (foreground):
  1. audio_q.get()                        # block until at least one frame
  2. drain remaining frames via get_nowait
  3. buffer = concat(buffer, *frames)     # rolling float32 buffer
  4. if len(buffer) > 3s * 16000:         # backlog protection
        drop oldest samples
        log warning to stderr
  5. while len(buffer) >= 16000:          # one full second available
        slice  = buffer[:16000]
        buffer = buffer[16000:]
        emb    = encoder.embed_utterance(slice)        # 256-D float32
        label, score, was_new = store.match_or_register(emb)
        print log line
```

Threads:
- **Audio thread** — owned by `sd.InputStream`, runs the callback at
  [main.py:25-28](../main.py#L25-L28). Does no work besides enqueuing.
- **Main thread** — everything else: dequeueing, buffering, encoding, store
  updates, printing.

The only shared state between them is `audio_q`, which is thread-safe.

---

## 2. State

Two pieces of mutable state survive across the run.

### Audio buffer (in `main()`)
- `buffer: np.ndarray` of `float32`, rolling.
- Grows as frames arrive, shrinks by 16000 samples each time a 1-second slice
  is consumed.
- Hard-capped at `MAX_BUFFER_SECONDS * SAMPLE_RATE = 3 * 16000 = 48000` samples
  (192 KB) at [main.py:56-66](../main.py#L56-L66). Oldest samples are dropped
  if the encoder falls behind.

### Speaker store
```python
@dataclass
class Cluster:
    centroid: np.ndarray   # 256-D float32 running mean
    count: int             # number of embeddings merged into this centroid

class SpeakerStore:
    threshold:       float                    # default 0.75
    merge_threshold: float                    # default 0.95
    max_clusters:    int                      # default 8 (per speaker)
    _speakers:       dict[str, list[Cluster]] # "Speaker A" → [Cluster, ...]
```

Labels are assigned in order from the alphabet: `"Speaker A"`, `"Speaker B"`,
… up to `"Speaker Z"`. The 27th distinct speaker raises `RuntimeError` at
[speaker_store.py:75-76](../speaker_store.py#L75-L76).

---

## 3. Embedding lifecycle

Each 1-second slice produces exactly one 256-D float32 embedding via
`encoder.embed_utterance`. The embedding is passed to
[`match_or_register`](../speaker_store.py#L43-L77) which computes, in this
order:

**(a) Cold start.** If `_speakers` is empty, create `"Speaker A"` with a
single `Cluster(centroid=emb, count=1)`. Return `(label, 0.0, True)`. The
score `0.0` is a sentinel for "nothing to compare against."

**(b) Scan all centroids.** For every cluster of every speaker, compute
`cos(emb, cluster.centroid)`. Track the single highest score and which
`(speaker, cluster_index)` produced it.

**(c) Decide based on `best_score`:**

| Score band | Action | What's kept |
|---|---|---|
| `< threshold` (default 0.75) | Register a new speaker with one cluster | `Cluster(centroid=emb, count=1)` |
| `>= merge_threshold` (default 0.95) | Merge into the matched cluster | New centroid = `(c.centroid * c.count + emb) / (c.count + 1)`; `c.count += 1` |
| `threshold <= score < merge_threshold` AND `len(clusters) < max_clusters` | Add a new cluster on the matched speaker | `Cluster(centroid=emb, count=1)` |
| `threshold <= score < merge_threshold` AND `len(clusters) == max_clusters` | Skip (no state change) | Embedding is discarded |

Return value is always `(label, best_score, was_new)`. `was_new` is `True`
only when a new speaker is registered, not when a new cluster is added on an
existing speaker.

**Reference vs copy:** the input `emb` is stored **by reference** when seeding
a new cluster. Merging produces a freshly-allocated centroid array (numpy
broadcast arithmetic returns new arrays), and the previous centroid array is
released.

---

## 4. Memory layout and bounds

### Per object

| Object | Size |
|---|---|
| One embedding (256 × float32) | 1024 B |
| One `Cluster` (centroid + int + dataclass overhead) | ≈ 1.1 KB |
| One speaker (up to `max_clusters` clusters) | ≈ 8.8 KB at cap (default 8) |

### Whole `SpeakerStore`
- Hard upper bound: `26 * max_clusters` clusters total (alphabet labeling).
- Default config: `26 * 8 = 208` clusters → **≈ 230 KB**.

### Audio buffer in `main`
- Bounded at `3 s * 16000 samples/s * 4 B = 192 KB`.

### `audio_q`
- Bounded only by how long the encoder stalls — under normal load it
  hovers at 0–1 frames because each main-loop iteration drains it
  ([main.py:47-53](../main.py#L47-L53)).

### What grows with session length
- `chunks` counter: int.
- `total_dropped_samples` counter: int.
- Nothing else. The cluster cap means the store saturates after a few minutes
  per speaker and stays flat.

---

## 5. Time per chunk

Per 1-second slice:

| Step | Cost |
|---|---|
| Buffer concat | `O(buffered_samples)`, bounded ≤ 48k floats. Sub-ms. |
| `encoder.embed_utterance` | Fixed by Resemblyzer model — typically 50–200 ms on CPU. **Dominant cost.** |
| Cosine loop in `match_or_register` | `O(speakers * clusters_per_speaker)`. At the absolute cap (208 clusters) that's 208 cosine computations on 256-D vectors — sub-ms with numpy. |
| Centroid update on merge | `O(D)` where `D = 256`. Negligible. |
| Print | Negligible. |

The encoder dominates by roughly three orders of magnitude.

---

## 6. Backlog handling

If main-thread processing (encoder + match + print) takes longer than 1 second
per chunk, audio accumulates in `audio_q` and then in `buffer`. Behavior:

1. `audio_q` drains every loop iteration — it doesn't grow unless the loop
   itself stalls.
2. `buffer` is capped at 3 seconds. When it exceeds the cap at
   [main.py:56-66](../main.py#L56-L66), the **oldest** samples are sliced off
   and a warning is logged to stderr with how many seconds were dropped.
3. The mic input stream itself never blocks — the callback always succeeds in
   enqueuing. Sustained backlog is reported via dropped-sample counters, not
   lost frames at the OS level.

This policy favors **real-time freshness** over completeness.

---

## 7. Invariants

True after any successful `match_or_register` call:

- `_speakers` is non-empty.
- Every `Cluster.count >= 1`.
- `len(_speakers) <= 26`.
- `len(clusters) <= max_clusters` for every speaker.
- Every `centroid.shape == (256,)` and `centroid.dtype == np.float32`.
- The score returned to the caller equals `max(cos(emb, c.centroid))` over
  every cluster across every speaker as of the moment of the call — no
  aggregation across a speaker's clusters.

---

## 8. Configuration knobs

| Symbol | Location | Default | Effect |
|---|---|---|---|
| `THRESHOLD` | [main.py:10](../main.py#L10) | 0.75 | Min cosine for "same speaker." Lower → more merging into existing speakers; higher → more new-speaker registrations. |
| `merge_threshold` | `SpeakerStore.__init__` | 0.95 | Min cosine for "same mode of that speaker." Lower → more centroid merging (fewer clusters); higher → more new clusters per speaker. |
| `max_clusters` | `SpeakerStore.__init__` | 8 | Hard cap on clusters per speaker. When reached, medium-similarity embeddings are dropped. |
| `CHUNK_SECONDS` | [main.py:11](../main.py#L11) | 1.0 | Length of audio that produces one embedding. Larger → more stable embeddings, slower reaction. |
| `SAMPLE_RATE` | [main.py:12](../main.py#L12) | 16000 | Required by Resemblyzer; don't change without re-validating the encoder. |
| `MAX_BUFFER_SECONDS` | [main.py:14](../main.py#L14) | 3.0 | Backlog cap before oldest audio is dropped. |
