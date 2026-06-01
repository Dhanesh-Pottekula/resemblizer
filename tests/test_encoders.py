import numpy as np
import pytest
from encoder_base import EncoderBase


def test_encoder_base_is_abstract():
    with pytest.raises(TypeError):
        EncoderBase()


from encoders.resemblyzer_enc import ResemblyzerEncoder


def test_resemblyzer_embed_shape():
    enc = ResemblyzerEncoder()
    enc.load()
    chunk = np.zeros(16000, dtype=np.float32)
    emb = enc.embed(chunk)
    assert emb.shape == (256,)
    assert emb.dtype == np.float32


import torch
from unittest.mock import MagicMock, patch
from encoders.ecapa_enc import EcapaEncoder


def test_ecapa_embed_shape():
    enc = EcapaEncoder()
    mock_clf = MagicMock()
    mock_clf.encode_batch.return_value = torch.zeros(1, 192)
    with patch("encoders.ecapa_enc.EncoderClassifier.from_hparams", return_value=mock_clf):
        enc.load()
    emb = enc.embed(np.zeros(16000, dtype=np.float32))
    assert emb.shape == (192,)
    assert emb.dtype == np.float32


from encoders.xvector_enc import XVectorEncoder


def test_xvector_embed_shape():
    enc = XVectorEncoder()
    mock_clf = MagicMock()
    mock_clf.encode_batch.return_value = torch.zeros(1, 512)
    with patch("encoders.xvector_enc.EncoderClassifier.from_hparams", return_value=mock_clf):
        enc.load()
    emb = enc.embed(np.zeros(16000, dtype=np.float32))
    assert emb.shape == (512,)
    assert emb.dtype == np.float32


from encoders.resnet_enc import ResNetEncoder


def test_resnet_embed_shape():
    enc = ResNetEncoder()
    mock_clf = MagicMock()
    mock_clf.encode_batch.return_value = torch.zeros(1, 256)
    with patch("encoders.resnet_enc.EncoderClassifier.from_hparams", return_value=mock_clf):
        enc.load()
    emb = enc.embed(np.zeros(16000, dtype=np.float32))
    assert emb.shape == (256,)
    assert emb.dtype == np.float32


from benchmark_runner import BenchmarkRunner


class _MockEncoder(EncoderBase):
    name = "Mock"
    embed_dim = 4
    threshold = 0.75

    def load(self) -> None:
        pass

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        return np.zeros(4, dtype=np.float32)


def test_benchmark_runner_writes_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()

    chunks = [np.zeros(16000, dtype=np.float32)] * 3
    runner = BenchmarkRunner([_MockEncoder()], chunks, threshold=0.75)
    paths = runner.run_all()

    assert len(paths) == 1
    text = (tmp_path / paths[0]).read_text()
    assert "## Model Load" in text
    assert "## Inference Latency" in text
    assert "## CPU Usage" in text
    assert "## Speaker Timeline" in text
    assert "## Speakers Registered" in text


from benchmark import parse_args


def test_parse_args_defaults():
    args = parse_args([])
    assert args.duration == 30
    assert args.chunk == 1.0
    assert args.threshold == 0.75


def test_parse_args_custom():
    args = parse_args(["--duration", "10", "--chunk", "2.0", "--threshold", "0.8"])
    assert args.duration == 10
    assert args.chunk == 2.0
    assert args.threshold == 0.8


def test_benchmark_runner_skips_failing_encoder(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()

    class _FailEncoder(EncoderBase):
        name = "Fail"
        embed_dim = 4

        def load(self) -> None:
            raise RuntimeError("download failed")

        def embed(self, chunk: np.ndarray) -> np.ndarray:
            return np.zeros(4, dtype=np.float32)

    chunks = [np.zeros(16000, dtype=np.float32)] * 2
    runner = BenchmarkRunner([_FailEncoder(), _MockEncoder()], chunks, threshold=0.75)
    paths = runner.run_all()

    assert len(paths) == 1  # only Mock succeeded
    captured = capsys.readouterr()
    assert "Fail" in captured.out
    assert "skipping" in captured.out.lower()
