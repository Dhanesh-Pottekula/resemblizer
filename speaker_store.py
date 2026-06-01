import string
from dataclasses import dataclass

import numpy as np


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / norm)


@dataclass
class Cluster:
    centroid: np.ndarray
    count: int = 1


class SpeakerStore:
    """Online-clustering speaker registry.

    Each speaker holds up to `max_clusters` running-mean centroids — one per
    "mode" of their voice. Decision per new embedding (best cosine across all
    centroids of all speakers):
      score >= merge_threshold  → merge into that centroid (running mean)
      threshold <= score < merge_threshold → add as a new cluster on that speaker
      score < threshold         → register as a new speaker
    """

    def __init__(
        self,
        threshold: float = 0.75,
        merge_threshold: float = 0.95,
        max_clusters: int = 8,
    ):
        self.threshold = threshold
        self.merge_threshold = merge_threshold
        self.max_clusters = max_clusters
        self._speakers: dict[str, list[Cluster]] = {}

    @property
    def speakers(self) -> dict[str, list[Cluster]]:
        return self._speakers

    def match_or_register(self, emb: np.ndarray) -> tuple[str, float, bool]:
        if not self._speakers:
            label = self._next_label()
            self._speakers[label] = [Cluster(centroid=emb)]
            return label, 0.0, True

        best_label = None
        best_cluster_idx = -1
        best_score = -1.0
        for label, clusters in self._speakers.items():
            for idx, cluster in enumerate(clusters):
                score = _cosine(emb, cluster.centroid)
                if score > best_score:
                    best_score = score
                    best_label = label
                    best_cluster_idx = idx

        if best_score < self.threshold:
            new_label = self._next_label()
            self._speakers[new_label] = [Cluster(centroid=emb)]
            return new_label, float(best_score), True

        clusters = self._speakers[best_label]
        if best_score >= self.merge_threshold:
            c = clusters[best_cluster_idx]
            c.centroid = (c.centroid * c.count + emb) / (c.count + 1)
            c.count += 1
        elif len(clusters) < self.max_clusters:
            clusters.append(Cluster(centroid=emb))
        # else: at cap with no clear merge target → skip (favor stability)

        return best_label, float(best_score), False

    def _next_label(self) -> str:
        idx = len(self._speakers)
        if idx >= len(string.ascii_uppercase):
            raise RuntimeError("POC supports at most 26 speakers")
        return f"Speaker {string.ascii_uppercase[idx]}"
