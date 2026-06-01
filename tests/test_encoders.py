import numpy as np
import pytest
from encoder_base import EncoderBase


def test_encoder_base_is_abstract():
    with pytest.raises(TypeError):
        EncoderBase()
