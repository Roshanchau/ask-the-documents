"""On-disk cache of document vectors, keyed by content + model + dimension."""

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np


class VectorCache:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    @staticmethod
    def key(texts: Sequence[str], model_name: str, dim: int) -> str:
        """Any change to the texts, their order, the model or the dimension gives a new key."""
        digest = hashlib.sha256(f"{model_name}\n{dim}\n".encode("utf-8"))
        for text in texts:
            digest.update(len(text).to_bytes(8, "big"))  # length prefix: no ambiguous joins
            digest.update(text.encode("utf-8"))
        return digest.hexdigest()

    def load(self, key: str, expected_shape: tuple[int, int]) -> np.ndarray | None:
        """Return cached vectors, or None on a miss or an unusable file."""
        path = self._path(key)
        try:
            vectors = np.load(path, allow_pickle=False)  # never unpickle: no code execution on load
        except (OSError, ValueError):
            return None
        return vectors if vectors.shape == expected_shape else None

    def save(self, key: str, vectors: np.ndarray) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.save(f, vectors, allow_pickle=False)
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written cache file

    def _path(self, key: str) -> Path:
        return self._directory / f"{key}.npy"
