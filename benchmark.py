import argparse
import sys

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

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
    p.add_argument("--input", type=str, default=None, help="Load audio from WAV file instead of recording mic")
    p.add_argument("--save", type=str, default="recording.wav", help="Save recording to this file (default: recording.wav)")
    return p.parse_args(argv)


def record(duration: float) -> np.ndarray:
    print(f"Recording {duration:.0f}s — speak now...", flush=True)
    frames = int(duration * SAMPLE_RATE)
    audio = sd.rec(frames, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    print("Recording done.", flush=True)
    return audio[:, 0]


def save_wav(path: str, audio: np.ndarray) -> None:
    wavfile.write(path, SAMPLE_RATE, audio)
    print(f"Saved to {path}", flush=True)


def load_wav(path: str) -> np.ndarray:
    sr, audio = wavfile.read(path)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, got {sr} Hz — resample {path} first")
    return audio.astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    chunk_samples = int(args.chunk * SAMPLE_RATE)

    try:
        if args.input:
            print(f"Loading audio from {args.input}...", flush=True)
            audio = load_wav(args.input)
        else:
            audio = record(args.duration)
            save_wav(args.save, audio)
    except Exception as exc:
        print(f"Audio failed: {exc}", file=sys.stderr)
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

    runner = BenchmarkRunner(encoders, chunks, threshold=args.threshold, chunk_duration=args.chunk)
    paths = runner.run_all()

    if not paths:
        print("All encoders failed — no reports written.", file=sys.stderr)
        return 1

    print("\nReports written:")
    for p in paths:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
