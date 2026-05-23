import string

import numpy as np


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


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

    def _next_label(self) -> str:
        idx = len(self._speakers)
        if idx >= len(string.ascii_uppercase):
            raise RuntimeError("POC supports at most 26 speakers")
        return f"Speaker {string.ascii_uppercase[idx]}"
