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
