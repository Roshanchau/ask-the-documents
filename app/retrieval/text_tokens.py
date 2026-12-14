"""Tokenisation for keyword search, with light Hebrew prefix handling."""

import re

_WORD = re.compile(r"\w+")
_HEBREW = re.compile(r"[\u0590-\u05FF]")
# Niqqud and cantillation marks. Hebrew punctuation that separates words is kept:
# maqaf U+05BE, paseq U+05C0, sof pasuq U+05C3, nun hafukha U+05C6.
_HEBREW_MARKS = re.compile(r"[\u0591-\u05BD\u05BF\u05C1\u05C2\u05C4\u05C5\u05C7]")

# Hebrew attaches prepositions/articles to the next word: ו (and), ה (the), ב (in),
# כ (as), ל (to), מ (from), ש (that), plus common combinations. Longest first.
HEBREW_PREFIXES = ("וכש", "וה", "וב", "ול", "ומ", "וש", "כש", "שה", "שב", "של",
                   "מה", "בה", "לה", "ו", "ה", "ב", "כ", "ל", "מ", "ש")
MIN_STEM_LENGTH = 2


def contains_hebrew(text: str) -> bool:
    return bool(_HEBREW.search(text))


def tokenize(text: str) -> list[str]:
    """Lower-cased words; Hebrew words also yield their prefix-stripped form.

    Both forms are kept, so an exact match is never lost by over-stripping.
    """
    tokens: list[str] = []
    for word in _WORD.findall(_HEBREW_MARKS.sub("", text).lower()):
        tokens.append(word)
        if contains_hebrew(word):
            stem = _strip_prefix(word)
            if stem != word:
                tokens.append(stem)
    return tokens


def _strip_prefix(word: str) -> str:
    for prefix in HEBREW_PREFIXES:
        if word.startswith(prefix) and len(word) - len(prefix) >= MIN_STEM_LENGTH:
            return word[len(prefix):]
    return word
