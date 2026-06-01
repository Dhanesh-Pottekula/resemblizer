import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

from encoder_base import EncoderBase


class XVectorEncoder(EncoderBase):
    name = "X-vector"
    embed_dim = 512
    threshold = 0.65

    def load(self) -> None:
        self._clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            savedir="models/xvector",
        )

    def embed(self, chunk: np.ndarray) -> np.ndarray:
        waveform = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0)
        emb = self._clf.encode_batch(waveform)
        return emb.squeeze().detach().numpy().astype(np.float32)
