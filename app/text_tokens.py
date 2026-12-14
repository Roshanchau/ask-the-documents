"""Tokenisation for keyword search, with light Hebrew prefix handling."""

import re

_WORD = re.compile(r"\w+")
_HEBREW = re.compile(r"[֐-׿]")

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
    for word in _WORD.findall(text.lower()):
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
