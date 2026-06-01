import numpy as np
from resemblyzer import VoiceEncoder

from encoder_base import EncoderBase


class ResemblyzerEncoder(EncoderBase):
    name = "Resemblyzer GE2E"
    embed_dim = 256
    threshold = 0.75

    def load(self) -> None:
        self._encoder = VoiceEncoder()

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        return self._encoder.embed_utterance(chunk)
