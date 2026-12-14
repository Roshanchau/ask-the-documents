"""Retrieval tests. Unit tests use a fake embedder; the last ones use the real model."""

import asyncio
from pathlib import Path

import numpy as np
import pytest

from app.bm25 import BM25
from app.domain import Chunk
from app.embeddings import E5Embedder
from app.ingest import load_chunks
from app.retrieval import HybridRetriever, reciprocal_rank_fusion
from app.text_tokens import tokenize

ROOT = Path(__file__).resolve().parent.parent


class FakeEmbedder:
    model_name = "fake"
    dim = 2

    def __init__(self, query_vector: list[float]) -> None:
        self._query = np.array(query_vector, dtype=np.float32)

    async def embed_passages(self, texts):
        raise NotImplementedError

    async def embed_query(self, text: str) -> np.ndarray:
        return self._query


def _chunk(n: int, body: str) -> Chunk:
    return Chunk(id=f"c{n}", document=f"doc_{n}.md", heading_path=("Doc",), body=body)


# --- tokenisation -----------------------------------------------------------

def test_english_is_lowercased_and_not_stripped():
    assert tokenize("Free FOR orders") == ["free", "for", "orders"]


@pytest.mark.parametrize("word, stem", [("בבאר", "באר"), ("ליום", "יום"), ("ההשכרה", "השכרה")])
def test_hebrew_prefix_is_stripped_and_original_kept(word, stem):
    assert tokenize(word) == [word, stem]


def test_short_hebrew_word_is_not_over_stripped():
    assert tokenize("מה") == ["מה"]


# --- BM25 and fusion ----------------------------------------------------------

def test_bm25_ranks_the_matching_document_first():
    scores = BM25(["express delivery", "standard delivery costs", "tent care"], tokenize).scores("standard")
    assert int(np.argmax(scores)) == 1
    assert scores[2] == 0


def test_rrf_prefers_items_ranked_by_both_lists():
    assert reciprocal_rank_fusion([[0, 1, 2], [1, 2, 0]])[0] == 1


# --- hybrid retriever (fake embedder) -----------------------------------------

def _retriever(top_k: int, reserved: int) -> HybridRetriever:
    chunks = [_chunk(1, "standard delivery"), _chunk(2, "express delivery"),
              _chunk(3, "delivery days"), _chunk(4, "החלפת רוכסן 90")]
    vectors = np.array([[1, 0], [0.9, 0.1], [0.8, 0.2], [0, 1]], dtype=np.float32)
    return HybridRetriever(chunks, vectors, FakeEmbedder([1, 0]), top_k=top_k,
                           reserved_other_language=reserved)


def test_reserved_place_keeps_best_other_language_hit():
    ids = [c.id for c in asyncio.run(_retriever(top_k=3, reserved=1).retrieve("delivery"))]
    assert ids == ["c1", "c2", "c4"]  # Hebrew c4 ranks last on both signals, yet is kept


def test_without_reservation_other_language_hit_is_dropped():
    ids = [c.id for c in asyncio.run(_retriever(top_k=3, reserved=0).retrieve("delivery"))]
    assert "c4" not in ids


def test_returns_top_k_unique_chunks():
    chunks = asyncio.run(_retriever(top_k=4, reserved=1).retrieve("delivery"))
    assert len(chunks) == 4 == len({c.id for c in chunks})


# --- real model: English question, Hebrew-only answer -----------------------

@pytest.fixture(scope="module")
def real_retriever() -> HybridRetriever:
    embedder = E5Embedder("intfloat/multilingual-e5-small", 384, ROOT / ".cache/models")
    chunks = load_chunks(ROOT / "documents")
    vectors = asyncio.run(embedder.embed_passages([c.text for c in chunks]))
    return HybridRetriever(chunks, vectors, embedder)


@pytest.mark.parametrize("question, document", [
    ("How much does it cost to replace a zipper at the repair lab?", "he_03_repair_lab.md"),  # q5
    ("Are there guided hikes?", "he_06_workshops_and_hikes.md"),                              # unseen
])
def test_english_question_finds_hebrew_chunk(real_retriever, question, document):
    found = [c.document for c in asyncio.run(real_retriever.retrieve(question))]
    assert document in found
