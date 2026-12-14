"""Local CPU embeddings with intfloat/multilingual-e5-small via fastembed (ONNX, no API key)."""

import asyncio
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

# e5 was trained with these prefixes; leaving them out lowers retrieval quality.
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class E5Embedder:
    """Implements interfaces.Embedder. Model inference runs in a worker thread."""

    def __init__(self, model_name: str, dim: int, cache_dir: Path) -> None:
        _register_custom_model(model_name, dim)
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
        self._model_name = model_name
        self._dim = dim

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return await asyncio.to_thread(self._embed, [PASSAGE_PREFIX + t for t in texts])

    async def embed_query(self, text: str) -> np.ndarray:
        return (await asyncio.to_thread(self._embed, [QUERY_PREFIX + text]))[0]

    def _embed(self, texts: list[str]) -> np.ndarray:
        # ONNX Runtime releases the GIL, so a thread keeps the event loop free.
        return np.asarray(list(self._model.embed(texts)), dtype=np.float32)


def _register_custom_model(model_name: str, dim: int) -> None:
    """fastembed ships only multilingual-e5-large, so the small model is registered by hand."""
    try:
        TextEmbedding.add_custom_model(
            model=model_name,
            pooling=PoolingType.MEAN,  # e5 is trained with mean pooling
            normalization=True,        # unit vectors: dot product == cosine similarity
            sources=ModelSource(hf=model_name),
            dim=dim,
            model_file="onnx/model.onnx",
        )
    except ValueError:
        pass  # already registered in this process
