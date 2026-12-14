"""Scoring rules for one evaluated question. Pure: no I/O, no API calls."""

import re
from dataclasses import dataclass, fields

from app.api.schemas import AskResponse

_NUMBER = re.compile(r"\d+(?:[.:]\d+)?")
_HEBREW_LETTER = re.compile(r"[\u05D0-\u05EA]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class Score:
    """None means "not applicable" and does not count against the question."""

    retrieval: bool | None   # expected document among the retrieved chunks
    source: bool             # expected document cited (or no sources, if unanswerable)
    answer: bool | None      # every key fact of the expected answer is present
    answerable: bool         # answerable flag matches the expectation
    language: bool           # answer is in the question's language

    @property
    def passed(self) -> bool:
        return all(getattr(self, f.name) is not False for f in fields(self))


def score(item: dict, retrieved_documents: list[str], response: AskResponse) -> Score:
    """item: one entry of questions.json. retrieved_documents: chunk documents, best first."""
    cited = [s.document for s in response.sources]
    language_ok = language_of(response.answer) == item["language"]
    if not item["answerable"]:
        return Score(retrieval=None, source=cited == [], answer=None,
                     answerable=not response.answerable, language=language_ok)

    facts = key_facts(item["expected_answer"])
    return Score(
        retrieval=item["source_document"] in retrieved_documents,
        source=item["source_document"] in cited,
        answer=facts_present(facts, response.answer) if facts else None,
        answerable=response.answerable,
        language=language_ok,
    )


def score_failure(item: dict, retrieved_documents: list[str]) -> Score:
    """Scores for a question whose LLM call failed: retrieval still counts, the rest fails."""
    has_facts = bool(item["answerable"] and key_facts(item["expected_answer"]))
    return Score(
        retrieval=item["source_document"] in retrieved_documents if item["answerable"] else None,
        source=False,
        answer=False if has_facts else None,
        answerable=False,
        language=False,
    )


def key_facts(expected_answer: str) -> list[str]:
    """Numbers in the main expected answer; "(...)" asides and "Note:" remarks are ignored."""
    main = re.split(r"\(|Note:", expected_answer)[0]
    return [_normalize(n) for n in _NUMBER.findall(main)]


def facts_present(facts: list[str], answer: str) -> bool:
    found = {_normalize(n) for n in _NUMBER.findall(answer)}
    return all(fact in found for fact in facts)


def language_of(text: str) -> str:
    hebrew = len(_HEBREW_LETTER.findall(text))
    return "he" if hebrew > len(_LATIN_LETTER.findall(text)) else "en"


def rank_of(document: str, retrieved_documents: list[str]) -> int | None:
    return retrieved_documents.index(document) + 1 if document in retrieved_documents else None


def _normalize(number: str) -> str:
    return re.sub(r"^0+(?=\d)", "", number)  # "09:30" -> "9:30"
