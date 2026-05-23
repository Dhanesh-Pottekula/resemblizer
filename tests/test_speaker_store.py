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
