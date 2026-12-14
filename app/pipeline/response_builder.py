"""Map the LLM's output onto the /ask response contract.

The LLM only picks chunk ids; document names and passage text come from our
own chunks, so they are always exact.
"""

from collections.abc import Sequence

from app.domain.models import Chunk, LLMAnswer
from app.pipeline.messages import not_in_documents
from app.api.schemas import MAX_SOURCES, AskResponse, Source


def build_response(question: str, llm_answer: LLMAnswer, ranked_chunks: Sequence[Chunk]) -> AskResponse:
    """ranked_chunks: the chunks shown to the LLM, best first."""
    if not llm_answer.answerable:
        answer = llm_answer.answer.strip() or not_in_documents(question)
        return AskResponse(answer=answer, answerable=False, sources=[])

    cited = _cited_in_rank_order(llm_answer.used_chunk_ids, ranked_chunks)
    if not cited:
        # An answer that cites nothing we retrieved is unsupported: don't return it.
        return AskResponse(answer=not_in_documents(question), answerable=False, sources=[])

    return AskResponse(
        answer=llm_answer.answer,
        answerable=True,
        sources=[Source(document=c.document, passage=c.text) for c in cited[:MAX_SOURCES]],
    )


def _cited_in_rank_order(chunk_ids: Sequence[str], ranked_chunks: Sequence[Chunk]) -> list[Chunk]:
    """Ids that were not retrieved are discarded; order and de-duplication follow the ranking."""
    cited = set(chunk_ids)
    return [c for c in ranked_chunks if c.id in cited]
