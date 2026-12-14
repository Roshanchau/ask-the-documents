"""The /ask response must match the shape in the task brief exactly."""

import pytest
from pydantic import ValidationError

from app.domain.models import Chunk, LLMAnswer
from app.pipeline.messages import NOT_IN_DOCUMENTS
from app.pipeline.response_builder import build_response
from app.api.schemas import AskResponse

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

EN_QUESTION = "How much is delivery?"
HE_QUESTION = "כמה עולה משלוח?"


def _chunk(n: int) -> Chunk:
    return Chunk(id=f"c{n}", document=f"doc_{n}.md", heading_path=("Doc", f"S{n}"), body=f"Body {n}")


RANKED = [_chunk(n) for n in range(1, 7)]  # 6 chunks, best first


def _answer(used: list[str], answerable: bool = True, answer: str = "A") -> LLMAnswer:
    return LLMAnswer(answerable=answerable, answer=answer, used_chunk_ids=used)


def _build(used: list[str], question: str = EN_QUESTION, **kwargs) -> AskResponse:
    return build_response(question, _answer(used, **kwargs), RANKED)


def test_brief_example_round_trips_unchanged():
    assert AskResponse.model_validate(BRIEF_EXAMPLE).model_dump() == BRIEF_EXAMPLE


def test_built_response_has_exactly_the_brief_keys():
    dumped = _build(["c1"]).model_dump()
    assert list(dumped) == ["answer", "answerable", "sources"]
    assert list(dumped["sources"][0]) == ["document", "passage"]


def test_internal_fields_never_leak():
    with pytest.raises(ValidationError):
        AskResponse.model_validate({**BRIEF_EXAMPLE, "used_chunk_ids": ["c1"]})


def test_document_is_file_name_and_passage_is_exact_chunk_text():
    source = _build(["c2"]).sources[0]
    assert source.document == "doc_2.md"
    assert source.passage == RANKED[1].text


def test_sources_are_in_rank_order_and_deduplicated():
    docs = [s.document for s in _build(["c3", "c1", "c3"]).sources]
    assert docs == ["doc_1.md", "doc_3.md"]


def test_ids_that_were_not_retrieved_are_discarded():
    docs = [s.document for s in _build(["c2", "zzz", "c9"]).sources]
    assert docs == ["doc_2.md"]


def test_at_most_five_sources():
    assert len(_build([f"c{n}" for n in range(1, 7)]).sources) == 5


def test_unanswerable_keeps_model_wording_and_has_no_sources():
    response = _build(["c1", "c2"], answerable=False, answer="Not in the documents.")
    assert response.model_dump() == {"answer": "Not in the documents.", "answerable": False, "sources": []}


def test_unanswerable_with_empty_answer_uses_fixed_message():
    assert _build([], answerable=False, answer="  ").answer == NOT_IN_DOCUMENTS["en"]


def test_no_valid_ids_becomes_unanswerable_in_english():
    response = _build(["zzz"], answer="Made-up answer.")
    assert response.model_dump() == {"answer": NOT_IN_DOCUMENTS["en"], "answerable": False, "sources": []}


def test_no_valid_ids_becomes_unanswerable_in_hebrew():
    response = _build([], question=HE_QUESTION, answer="תשובה")
    assert response.model_dump() == {"answer": NOT_IN_DOCUMENTS["he"], "answerable": False, "sources": []}
