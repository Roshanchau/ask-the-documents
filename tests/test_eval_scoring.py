import pytest

from app.api.schemas import AskResponse, Source
from evals.scoring import facts_present, key_facts, language_of, score, score_failure


@pytest.mark.parametrize("expected, facts", [
    ("Standard delivery costs 25 NIS. It is free for orders above 349 NIS.", ["25", "349"]),
    ("30 days from delivery. (Non-members have 14 days.)", ["30"]),
    ("9:30 to 19:00. (The other two branches close at 20:00.)", ["9:30", "19:00"]),
    ("90 NIS. Note: this answer exists only in a Hebrew document.", ["90"]),
])
def test_key_facts_ignore_asides_and_notes(expected, facts):
    assert key_facts(expected) == facts


def test_facts_match_whole_numbers_only():
    assert facts_present(["25"], "It costs 25 NIS.")
    assert not facts_present(["25"], "It costs 125 NIS.")
    assert facts_present(["9:30"], "Open 09:30–19:00.")


def test_hebrew_answer_with_numbers_counts():
    assert facts_present(["60", "2"], "60 ₪ ליום. תקופת ההשכרה המינימלית היא 2 ימים.")


@pytest.mark.parametrize("text, language", [
    ("60 ₪ ליום.", "he"), ("Replacing a zipper costs 90 NIS.", "en"), ("₪ 90 עבור החלפת רוכסן", "he"),
])
def test_language_of(text, language):
    assert language_of(text) == language


def _item(answerable=True, doc="he_03_repair_lab.md", expected="90 NIS.", lang="en"):
    return {"id": "q", "language": lang, "question": "?", "answerable": answerable,
            "expected_answer": expected, "source_document": doc if answerable else None}


def _response(answer, answerable=True, docs=()):
    return AskResponse(answer=answer, answerable=answerable,
                       sources=[Source(document=d, passage="p") for d in docs])


def test_cross_language_answer_passes_all_checks():
    result = score(_item(), ["en_04_warranty.md", "he_03_repair_lab.md"],
                   _response("Replacing a zipper costs 90 NIS.", docs=["he_03_repair_lab.md"]))
    assert result.passed


def test_wrong_number_fails_only_the_answer_check():
    result = score(_item(), ["he_03_repair_lab.md"],
                   _response("It costs 45 NIS.", docs=["he_03_repair_lab.md"]))
    assert result.answer is False and result.source and result.retrieval and not result.passed


def test_correct_refusal_passes():
    result = score(_item(answerable=False), [], _response("The documents do not say.", answerable=False))
    assert result.passed and result.retrieval is None and result.answer is None


def test_guessing_on_an_unanswerable_question_fails():
    result = score(_item(answerable=False), [],
                   _response("It costs 1,200 NIS.", docs=["en_01_company_overview.md"]))
    assert not result.answerable and not result.source and not result.passed


def test_failed_call_still_scores_retrieval():
    result = score_failure(_item(), ["en_04_warranty.md", "he_03_repair_lab.md"])
    assert result.retrieval is True and result.source is False and not result.passed


def test_failed_call_on_unanswerable_question_keeps_retrieval_not_applicable():
    result = score_failure(_item(answerable=False), [])
    assert result.retrieval is None and result.answer is None and not result.passed
