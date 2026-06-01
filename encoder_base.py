from abc import ABC, abstractmethod

import numpy as np


class EncoderBase(ABC):
    name: str
    embed_dim: int
    threshold: float

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def embed(self, chunk: np.ndarray) -> np.ndarray: ...
