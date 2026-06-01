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
        chunk_duration: float = 1.0,
    ):
        self.encoders = encoders
        self.chunks = chunks
        self.threshold = threshold
        self.chunk_duration = chunk_duration
        Path("reports").mkdir(exist_ok=True)

    def run_all(self) -> list[str]:
        paths = []
        for enc in self.encoders:
            try:
                paths.append(self._run_one(enc))
            except Exception as exc:
                print(f"[{enc.name}] benchmark failed — skipping. ({exc})", flush=True)
        return paths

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
        store = SpeakerStore(threshold=encoder.threshold)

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
            f"**Date:** {date.today()}  **Chunks:** {len(latencies)}  **Embedding dim:** {encoder.embed_dim}  **Threshold:** {encoder.threshold}",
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
            elapsed = i * self.chunk_duration
            lines.append(f"| t={elapsed:.1f}s | {label} | {sim} | {'yes' if was_new else 'no'} |")

        lines += [
            "",
            "## Speakers Registered",
            f"{len(store.speakers)} speakers across {len(latencies)} chunks.",
        ]

        slug = encoder.name.lower().replace(" ", "-")
        path = f"reports/{slug}-report.md"
        Path(path).write_text("\n".join(lines) + "\n")
        return path
