import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

from encoder_base import EncoderBase


class ResNetEncoder(EncoderBase):
    name = "ResNet"
    embed_dim = 256
    threshold = 0.25

    def load(self) -> None:
        self._clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-resnet-voxceleb",
            savedir="models/resnet",
        )

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        waveform = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0)
        emb = self._clf.encode_batch(waveform)
        return emb.squeeze().detach().numpy().astype(np.float32)
