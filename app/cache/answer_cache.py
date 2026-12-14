"""SQLite cache of /ask responses for repeated questions.

Every key includes a fingerprint of what can change an answer (documents,
models, prompt). Rows with another fingerprint never match and are deleted
on start-up. Only questions' hashes are stored, never their text.
"""

import asyncio
import hashlib
import json
import logging
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from app.api.schemas import AskResponse

log = logging.getLogger(__name__)


def fingerprint(**parts: str) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def normalize_question(question: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


class AnswerCache:
    def __init__(self, path: Path, fingerprint: str) -> None:
        self._path = path
        self._fingerprint = fingerprint
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:  # fails loudly at start-up if unusable
            db.execute(
                "CREATE TABLE IF NOT EXISTS answers ("
                "key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, response TEXT NOT NULL)"
            )
            db.execute("DELETE FROM answers WHERE fingerprint != ?", (fingerprint,))

    async def get(self, question: str) -> AskResponse | None:
        try:
            row = await asyncio.to_thread(self._select, self._key(question))
            return AskResponse.model_validate_json(row) if row else None
        except (sqlite3.Error, ValueError) as exc:  # a broken cache is just a miss
            log.warning("answer cache read failed: %s", type(exc).__name__)
            return None

    async def put(self, question: str, response: AskResponse) -> None:
        try:
            await asyncio.to_thread(self._upsert, self._key(question), response.model_dump_json())
        except sqlite3.Error as exc:
            log.warning("answer cache write failed: %s", type(exc).__name__)

    def _select(self, key: str) -> str | None:
        with self._db() as db:
            row = db.execute("SELECT response FROM answers WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def _upsert(self, key: str, response_json: str) -> None:
        with self._db() as db:
            db.execute(
                "INSERT OR REPLACE INTO answers (key, fingerprint, response) VALUES (?, ?, ?)",
                (key, self._fingerprint, response_json),
            )

    def _key(self, question: str) -> str:
        text = f"{self._fingerprint}\n{normalize_question(question)}"
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        # One short-lived connection per call: safe across worker threads.
        conn = sqlite3.connect(self._path, timeout=5)
        try:
            with conn:  # commit on success, roll back on error
                yield conn
        finally:
            conn.close()
