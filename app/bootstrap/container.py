"""Composition root: builds the app's components from settings."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.cache.answer_cache import AnswerCache, fingerprint
from app.llm.answer_format import RESPONSE_FORMAT
from app.config.settings import Settings
from app.domain.models import Chunk
from app.embeddings.e5_embedder import E5Embedder
from app.chunking.ingest import load_chunks
from app.interfaces.protocols import AnswerGenerator, Embedder, QuestionAnswerer
from app.llm.groq_client import GroqAnswerGenerator
from app.pipeline.qa_pipeline import QAPipeline
from app.llm.prompt import SYSTEM_PROMPT
from app.retrieval.hybrid import HybridRetriever
from app.embeddings.vector_cache import VectorCache

RETRIEVAL_TOP_K = 8


@dataclass(frozen=True)
class Services:
    answerer: QuestionAnswerer
    cache: AnswerCache


async def build_services(settings: Settings, generator: AnswerGenerator | None = None) -> Services:
    """`generator` lets tests replace the LLM; by default Groq is used."""
    retriever, corpus_key = await build_retrieval(settings)
    answerer = QAPipeline(retriever, generator or build_groq_generator(settings))
    answers_key = answers_fingerprint(corpus_key, settings.llm_model, settings.llm_reasoning_effort)
    return Services(answerer, AnswerCache(settings.answer_cache_path, answers_key))


async def build_retrieval(settings: Settings) -> tuple[HybridRetriever, str]:
    """The retriever, plus a key identifying the documents and embedding model."""
    chunks = load_chunks(settings.documents_dir)
    if not chunks:
        raise RuntimeError(f"No .md documents found in {settings.documents_dir}")
    embedder = E5Embedder(settings.embedding_model, settings.embedding_dim, settings.model_cache_dir)
    vectors, corpus_key = await _load_or_embed(chunks, embedder, VectorCache(settings.vector_cache_dir))
    return HybridRetriever(chunks, vectors, embedder, top_k=RETRIEVAL_TOP_K), corpus_key


def build_groq_generator(settings: Settings) -> GroqAnswerGenerator:
    return GroqAnswerGenerator(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.llm_model,
        reasoning_effort=settings.llm_reasoning_effort,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        output_retries=settings.llm_output_retries,
    )


def answers_fingerprint(
    corpus_key: str, llm_model: str, reasoning_effort: str, system_prompt: str = SYSTEM_PROMPT
) -> str:
    """Changes whenever documents, embedding model, LLM, reasoning effort, prompt or answer format change."""
    return fingerprint(
        documents_and_embeddings=corpus_key,  # chunk text + embedding model + dimension
        llm_model=llm_model,
        reasoning_effort=reasoning_effort,
        system_prompt=system_prompt,
        answer_format=json.dumps(RESPONSE_FORMAT, sort_keys=True),  # exactly what the LLM is sent
    )


async def _load_or_embed(
    chunks: Sequence[Chunk], embedder: Embedder, cache: VectorCache
) -> tuple[np.ndarray, str]:
    texts = [c.text for c in chunks]
    key = cache.key(texts, embedder.model_name, embedder.dim)
    vectors = cache.load(key, (len(texts), embedder.dim))
    if vectors is None:
        vectors = await embedder.embed_passages(texts)
        cache.save(key, vectors)
    return vectors, key
