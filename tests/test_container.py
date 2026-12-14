import pytest

from app.bootstrap.container import answers_fingerprint

BASE = {"corpus_key": "k", "llm_model": "m", "reasoning_effort": "low", "system_prompt": "p"}


def test_fingerprint_is_stable_for_the_same_inputs():
    assert answers_fingerprint(**BASE) == answers_fingerprint(**BASE)


@pytest.mark.parametrize("field", list(BASE))
def test_fingerprint_changes_when_any_input_changes(field):
    assert answers_fingerprint(**{**BASE, field: BASE[field] + "-changed"}) != answers_fingerprint(**BASE)
