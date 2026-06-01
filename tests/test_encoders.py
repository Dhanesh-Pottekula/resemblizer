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
