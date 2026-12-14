import pytest

from app.retrieval.bm25 import BM25
from app.retrieval.text_tokens import contains_hebrew, tokenize


def test_english_is_lowercased_and_not_stripped():
    assert tokenize("Free FOR orders") == ["free", "for", "orders"]


@pytest.mark.parametrize("word, stem", [("בבאר", "באר"), ("ליום", "יום"), ("ההשכרה", "השכרה")])
def test_hebrew_prefix_is_stripped_and_original_kept(word, stem):
    assert tokenize(word) == [word, stem]


def test_short_hebrew_word_is_not_over_stripped():
    assert tokenize("מה") == ["מה"]


def test_sample_question_yields_prefix_free_stems():
    tokens = tokenize("מה שעות הפתיחה של הסניף בבאר שבע ביום שלישי?")
    assert {"פתיחה", "סניף", "באר", "יום"} <= set(tokens)


def test_mixed_hebrew_and_english():
    assert tokenize("אוהל Ridgeline Aravah 2") == ["אוהל", "ridgeline", "aravah", "2"]


def test_numbers_are_kept_and_currency_symbols_dropped():
    assert tokenize("90 ₪") == ["90"]


def test_maqaf_separates_words():
    assert {"בית", "ספר"} <= set(tokenize("בית־ספר"))


def test_niqqud_does_not_split_words():
    assert tokenize("בְּבֵאר שֶׁבַע") == tokenize("בבאר שבע")


def test_bm25_matches_a_prefixed_query_word_to_the_bare_document_word():
    scores = BM25(["סניף באר שבע", "סניף חיפה"], tokenize).scores("בבאר")
    assert scores[0] > 0 and scores[1] == 0


@pytest.mark.parametrize("text, expected", [("שלום", True), ("hello", False), ("Tent אוהל", True)])
def test_contains_hebrew(text, expected):
    assert contains_hebrew(text) is expected
