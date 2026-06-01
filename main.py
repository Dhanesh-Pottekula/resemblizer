import queue
import sys
import time

import numpy as np
import sounddevice as sd
from resemblyzer import VoiceEncoder

from speaker_store import SpeakerStore

THRESHOLD = 0.75
CHUNK_SECONDS = 1.0
SAMPLE_RATE = 16000
CHUNK_SAMPLES = int(CHUNK_SECONDS * SAMPLE_RATE)
MAX_BUFFER_SECONDS = 3.0


def main() -> int:
    print("Loading VoiceEncoder...", flush=True)
    encoder = VoiceEncoder()
    store = SpeakerStore(threshold=THRESHOLD)

    audio_q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, _frames, _time_info, status):
        if status:
            print(f"Mic status: {status}", file=sys.stderr, flush=True)
        audio_q.put(indata[:, 0].copy())

    print(
        f"Listening (chunk={CHUNK_SECONDS}s, threshold={THRESHOLD}). Ctrl-C to stop.",
        flush=True,
    )
    start = time.monotonic()
    chunks = 0
    buffer = np.empty(0, dtype=np.float32)
    total_dropped_samples = 0
    max_buffer_samples = int(MAX_BUFFER_SECONDS * SAMPLE_RATE)

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=callback,
        ):
            while True:
                frame = audio_q.get()
                pieces = [frame]
                while True:
                    try:
                        pieces.append(audio_q.get_nowait())
                    except queue.Empty:
                        break
                buffer = np.concatenate([buffer, *pieces])

                # If encoding falls behind realtime, drop the oldest audio so we
                # keep processing fresh chunks instead of an ever-growing backlog.
                if len(buffer) > max_buffer_samples:
                    dropped = len(buffer) - max_buffer_samples
                    buffer = buffer[dropped:]
                    total_dropped_samples += dropped
                    print(
                        f"[warn] backlog: dropped {dropped / SAMPLE_RATE:.2f}s of audio "
                        f"(total dropped={total_dropped_samples / SAMPLE_RATE:.2f}s)",
                        file=sys.stderr,
                        flush=True,
                    )

                while len(buffer) >= CHUNK_SAMPLES:
                    audio = buffer[:CHUNK_SAMPLES]
                    buffer = buffer[CHUNK_SAMPLES:]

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
