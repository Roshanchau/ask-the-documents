"""Contracts between components. The pipeline depends on these, not on providers."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from app.domain.models import Chunk, LLMAnswer
from app.api.schemas import AskResponse


class Retriever(Protocol):
    """Returns the chunks most relevant to the question, best first."""

    async def retrieve(self, question: str) -> list[Chunk]: ...


class Embedder(Protocol):
    """Turns text into L2-normalised vectors, one row per input, in input order."""

    @property
    def model_name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    async def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    async def embed_query(self, text: str) -> np.ndarray: ...


class AnswerGenerator(Protocol):
    """Turns chat messages into a schema-valid LLMAnswer."""

    async def generate(self, messages: list[dict[str, str]]) -> LLMAnswer: ...


class QuestionAnswerer(Protocol):
    async def answer(self, question: str) -> AskResponse: ...
