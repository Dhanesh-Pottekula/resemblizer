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
