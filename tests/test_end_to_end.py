"""Full stack with only the LLM faked: real documents, chunking, local embeddings,
hybrid retrieval, prompt, response builder, FastAPI and SQLite cache. No API key."""

import asyncio
import re
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.bootstrap.container import build_services
from app.domain.models import LLMAnswer
from app.api.main import create_app
from app.pipeline.messages import NOT_IN_DOCUMENTS

ROOT = Path(__file__).resolve().parent.parent
_CHUNK = re.compile(r'<chunk id="([^"]+)">\n(.*?)\n</chunk>', re.S)

Q1 = "How much does standard delivery cost, and from what order value is it free?"
Q4 = "כמה עולה להשכיר אוהל זוגי ליום, ומה תקופת ההשכרה המינימלית?"
Q5 = "How much does it cost to replace a zipper at the repair lab?"
Q6 = "What is the purchase price of the Ridgeline Aravah 2 tent?"


class FakeLLM:
    """Stands in for Groq. Answers only if a chunk containing `fact` reached the
    prompt, citing that chunk; otherwise refuses, like a well-behaved model."""

    def __init__(self) -> None:
        self.calls = 0
        self.prompts: list[str] = []
        self._fact: str | None = None
        self._answer = ""
        self._forced_ids: list[str] | None = None

    def knows(self, fact: str, answer: str) -> None:
        self._fact, self._answer = fact, answer

    def cites(self, chunk_ids: list[str], answer: str) -> None:
        self._forced_ids, self._answer = chunk_ids, answer

    async def generate(self, messages):
        self.calls += 1
        prompt = messages[1]["content"]
        self.prompts.append(prompt)
        if self._forced_ids is not None:
            return LLMAnswer(answerable=True, answer=self._answer, used_chunk_ids=self._forced_ids)
        for chunk_id, text in _CHUNK.findall(prompt):
            if self._fact and self._fact in text:
                return LLMAnswer(answerable=True, answer=self._answer, used_chunk_ids=[chunk_id])
        return LLMAnswer(answerable=False, answer="The documents do not say.", used_chunk_ids=[])


@pytest.fixture(scope="module")
def vector_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("vectors")  # embeddings computed once per module


def _settings(tmp_path: Path, vector_dir: Path, **overrides) -> Settings:
    return Settings(
        _env_file=None,                       # never read the developer's .env
        groq_api_key="unused-in-tests",
        model_cache_dir=ROOT / ".cache/models",
        vector_cache_dir=vector_dir,
        answer_cache_path=tmp_path / "answers.sqlite3",
        **overrides,
    )


def _client(settings: Settings, llm: FakeLLM) -> TestClient:
    return TestClient(create_app(asyncio.run(build_services(settings, generator=llm))))


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(tmp_path, vector_dir, llm):
    with _client(_settings(tmp_path, vector_dir), llm) as c:
        yield c


def _ask(client, question):
    return client.post("/ask", json={"question": question})


# --- response format ----------------------------------------------------------

def test_answer_has_the_brief_format_and_the_right_source(client, llm):
    llm.knows("Costs 25 NIS.", "Standard delivery costs 25 NIS. It is free above 349 NIS.")
    response = _ask(client, Q1)
    body = response.json()

    assert response.status_code == 200 and response.headers["X-Cache"] == "MISS"
    assert list(body) == ["answer", "answerable", "sources"]
    assert body["answerable"] is True
    assert [s["document"] for s in body["sources"]] == ["en_02_shipping_policy.md"]
    passage = body["sources"][0]["passage"]
    assert passage.startswith("Shipping Policy > ") and "Costs 25 NIS." in passage


def test_hebrew_question_is_answered_from_the_hebrew_document(client, llm):
    llm.knows("| אוהל זוגי | 60 ₪ |", "60 ₪ ליום. תקופת ההשכרה המינימלית היא 2 ימים.")
    body = _ask(client, Q4).json()
    assert [s["document"] for s in body["sources"]] == ["he_04_gear_rental.md"]
    assert f"<question>\n{Q4}\n</question>" in llm.prompts[-1]


def test_english_question_is_answered_from_a_hebrew_only_document(client, llm):
    llm.knows("| החלפת רוכסן | 90 ₪ |", "Replacing a zipper costs 90 NIS.")
    assert [s["document"] for s in _ask(client, Q5).json()["sources"]] == ["he_03_repair_lab.md"]


# --- cache hit ----------------------------------------------------------------

def test_repeated_question_is_served_from_cache_without_the_llm(client, llm):
    llm.knows("Costs 25 NIS.", "25 NIS.")
    first, again, respaced = _ask(client, Q1), _ask(client, Q1), _ask(client, f"  {Q1.upper()}  ")
    assert [r.headers["X-Cache"] for r in (first, again, respaced)] == ["MISS", "HIT", "HIT"]
    assert first.json() == again.json() == respaced.json()
    assert llm.calls == 1


# --- cache invalidation -------------------------------------------------------

@pytest.mark.parametrize("change", ["llm_model", "documents"])
def test_cache_is_invalidated_when_documents_or_model_change(tmp_path, vector_dir, llm, change):
    llm.knows("Costs 25 NIS.", "25 NIS.")
    with _client(_settings(tmp_path, vector_dir), llm) as c:
        assert [_ask(c, Q1).headers["X-Cache"] for _ in range(2)] == ["MISS", "HIT"]

    if change == "llm_model":
        changed = _settings(tmp_path, vector_dir, llm_model="another-model")
    else:  # edit a document unrelated to the question: any change invalidates
        docs = tmp_path / "documents"
        shutil.copytree(ROOT / "documents", docs)
        club = docs / "en_05_summit_club.md"
        club.write_text(club.read_text(encoding="utf-8") + "\nA new paragraph.\n", encoding="utf-8")
        changed = _settings(tmp_path, vector_dir, documents_dir=docs)

    with _client(changed, llm) as c:
        assert _ask(c, Q1).headers["X-Cache"] == "MISS"
    assert llm.calls == 2


# --- refusal ------------------------------------------------------------------

def test_refuses_when_the_documents_lack_the_answer(client, llm):
    body = _ask(client, Q6).json()  # the fake LLM knows no fact: nothing to cite
    assert body == {"answer": "The documents do not say.", "answerable": False, "sources": []}


@pytest.mark.parametrize("question, language", [(Q1, "en"), (Q4, "he")])
def test_answer_citing_no_retrieved_chunk_becomes_a_refusal(client, llm, question, language):
    llm.cites(["not-a-retrieved-chunk"], "A made-up answer.")
    assert _ask(client, question).json() == {
        "answer": NOT_IN_DOCUMENTS[language], "answerable": False, "sources": []}


# --- empty input --------------------------------------------------------------

@pytest.mark.parametrize("request_kwargs", [
    {"json": {}},
    {"json": {"question": ""}},
    {"json": {"question": " \n\t "}},
    {"json": {"question": None}},
    {"content": b"not json", "headers": {"Content-Type": "application/json"}},
])
def test_empty_or_malformed_input_is_rejected_before_the_llm(client, llm, request_kwargs):
    assert client.post("/ask", **request_kwargs).status_code == 422
    assert llm.calls == 0
