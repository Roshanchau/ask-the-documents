import pytest
from fastapi.testclient import TestClient

from app.cache.answer_cache import AnswerCache
from app.bootstrap.container import Services
from app.domain.models import AnswerGenerationError
from app.api.main import create_app
from app.api.schemas import AskResponse

RESULT = AskResponse(answer="25 NIS.", answerable=True,
                     sources=[{"document": "en_02_shipping_policy.md", "passage": "Costs 25 NIS."}])


class FakeAnswerer:
    def __init__(self) -> None:
        self.calls = 0
        self.fail = False

    async def answer(self, question: str) -> AskResponse:
        self.calls += 1
        if self.fail:
            raise AnswerGenerationError("rate limited")
        return RESULT


@pytest.fixture
def answerer():
    return FakeAnswerer()


@pytest.fixture
def client(tmp_path, answerer):
    services = Services(answerer, AnswerCache(tmp_path / "a.sqlite3", "fp"))
    with TestClient(create_app(services)) as c:
        yield c


def _ask(client, question="How much is delivery?"):
    return client.post("/ask", json={"question": question})


def test_repeat_question_is_served_from_cache(client, answerer):
    first, second = _ask(client), _ask(client)
    assert first.headers["X-Cache"] == "MISS" and second.headers["X-Cache"] == "HIT"
    assert first.json() == second.json() == RESULT.model_dump()
    assert answerer.calls == 1


def test_cache_status_is_not_in_the_body(client):
    assert list(_ask(client).json()) == ["answer", "answerable", "sources"]


def test_errors_return_503_and_are_not_cached(client, answerer):
    answerer.fail = True
    assert _ask(client).status_code == 503
    answerer.fail = False
    response = _ask(client)
    assert response.status_code == 200 and response.headers["X-Cache"] == "MISS"
    assert answerer.calls == 2


@pytest.mark.parametrize("payload", [
    {}, {"question": ""}, {"question": "   "}, {"question": 123}, {"question": "x" * 1001},
])
def test_invalid_input_is_rejected_before_answering(client, answerer, payload):
    assert client.post("/ask", json=payload).status_code == 422
    assert answerer.calls == 0


def test_extra_fields_are_ignored(client):
    assert client.post("/ask", json={"question": "Delivery?", "id": "q1"}).status_code == 200
