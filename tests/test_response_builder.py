"""The /ask response must match the shape in the task brief exactly."""

import pytest
from pydantic import ValidationError

from app.domain import Chunk, LLMAnswer
from app.response_builder import build_response
from app.schemas import AskResponse

# The example response from the task brief (README.md, section 2), verbatim.
BRIEF_EXAMPLE = {
    "answer": "Standard delivery costs 25 NIS.",
    "answerable": True,
    "sources": [
        {
            "document": "en_02_shipping_policy.md",
            "passage": "Standard delivery ... Costs 25 NIS.",
        }
    ],
}


def _chunk(n: int) -> Chunk:
    return Chunk(id=f"doc{n}-x", document=f"doc_{n}.md", heading_path=("Doc", f"S{n}"), body=f"Body {n}")


RANKED = [_chunk(n) for n in range(1, 7)]  # 6 passages, best first


def _answer(used: list[int], answerable: bool = True) -> LLMAnswer:
    return LLMAnswer(answer="A", answerable=answerable, used_passages=used)


def test_brief_example_round_trips_unchanged():
    assert AskResponse.model_validate(BRIEF_EXAMPLE).model_dump() == BRIEF_EXAMPLE


def test_built_response_has_exactly_the_brief_keys():
    dumped = build_response(_answer([1]), RANKED).model_dump()
    assert list(dumped) == ["answer", "answerable", "sources"]
    assert list(dumped["sources"][0]) == ["document", "passage"]


def test_internal_fields_never_leak():
    with pytest.raises(ValidationError):
        AskResponse.model_validate({**BRIEF_EXAMPLE, "used_passages": [1]})


def test_document_is_file_name_and_passage_is_exact_chunk_text():
    source = build_response(_answer([2]), RANKED).sources[0]
    assert source.document == "doc_2.md"
    assert source.passage == RANKED[1].text


def test_sources_are_in_rank_order_and_deduplicated():
    docs = [s.document for s in build_response(_answer([3, 1, 3]), RANKED).sources]
    assert docs == ["doc_1.md", "doc_3.md"]


def test_invalid_passage_numbers_are_ignored():
    docs = [s.document for s in build_response(_answer([0, 2, 7, -1]), RANKED).sources]
    assert docs == ["doc_2.md"]


def test_at_most_five_sources():
    assert len(build_response(_answer([1, 2, 3, 4, 5, 6]), RANKED).sources) == 5


def test_unanswerable_has_no_sources():
    response = build_response(_answer([1, 2], answerable=False), RANKED)
    assert response.answerable is False
    assert response.sources == []


def test_answerable_without_valid_citations_falls_back_to_top_passages():
    docs = [s.document for s in build_response(_answer([99]), RANKED).sources]
    assert docs == ["doc_1.md", "doc_2.md", "doc_3.md", "doc_4.md", "doc_5.md"]
