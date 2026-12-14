"""Map the LLM's output onto the /ask response contract.

The LLM only picks passage numbers; document names and passage text come from
our own chunks, so they are always exact.
"""

from collections.abc import Sequence

from app.domain import Chunk, LLMAnswer
from app.schemas import MAX_SOURCES, AskResponse, Source


def build_response(llm_answer: LLMAnswer, ranked_chunks: Sequence[Chunk]) -> AskResponse:
    """ranked_chunks: the passages shown to the LLM, best first, numbered from 1."""
    if not llm_answer.answerable:
        # Nothing was used to answer, so no sources are claimed.
        return AskResponse(answer=llm_answer.answer, answerable=False, sources=[])

    used = _cited_chunks(llm_answer.used_passages, ranked_chunks)
    if not used:
        # Answered but cited nothing valid: fall back to what it was shown.
        used = list(ranked_chunks)

    return AskResponse(
        answer=llm_answer.answer,
        answerable=True,
        sources=[Source(document=c.document, passage=c.text) for c in used[:MAX_SOURCES]],
    )


def _cited_chunks(numbers: Sequence[int], ranked_chunks: Sequence[Chunk]) -> list[Chunk]:
    """Valid citations, de-duplicated, in retrieval rank order (best first)."""
    valid = {n for n in numbers if 1 <= n <= len(ranked_chunks)}
    return [ranked_chunks[n - 1] for n in sorted(valid)]
