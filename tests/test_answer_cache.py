import asyncio
import sqlite3

from app.cache.answer_cache import AnswerCache
from app.api.schemas import AskResponse

RESPONSE = AskResponse(answer="25 NIS.", answerable=True, sources=[])


def test_miss_then_hit(tmp_path):
    cache = AnswerCache(tmp_path / "a.sqlite3", "fp1")
    assert asyncio.run(cache.get("How much is delivery?")) is None
    asyncio.run(cache.put("How much is delivery?", RESPONSE))
    assert asyncio.run(cache.get("How much is delivery?")) == RESPONSE


def test_case_and_whitespace_do_not_matter(tmp_path):
    cache = AnswerCache(tmp_path / "a.sqlite3", "fp1")
    asyncio.run(cache.put("how much is delivery?", RESPONSE))
    assert asyncio.run(cache.get("  How   MUCH is delivery? ")) == RESPONSE


def test_survives_restart(tmp_path):
    asyncio.run(AnswerCache(tmp_path / "a.sqlite3", "fp1").put("q", RESPONSE))
    assert asyncio.run(AnswerCache(tmp_path / "a.sqlite3", "fp1").get("q")) == RESPONSE


def test_new_fingerprint_misses_and_purges_old_rows(tmp_path):
    path = tmp_path / "a.sqlite3"
    asyncio.run(AnswerCache(path, "old").put("q", RESPONSE))
    assert asyncio.run(AnswerCache(path, "new").get("q")) is None
    assert sqlite3.connect(path).execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 0


def test_question_text_is_not_stored(tmp_path):
    path = tmp_path / "a.sqlite3"
    asyncio.run(AnswerCache(path, "fp1").put("my secret question", RESPONSE))
    assert b"my secret question" not in path.read_bytes()
