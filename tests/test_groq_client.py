"""Groq client retry rules, with a fake `create()`: no network, no API key."""

import asyncio
from types import SimpleNamespace

import groq
import httpx
import pytest

from app.domain.models import AnswerGenerationError
from app.llm.groq_client import GroqAnswerGenerator

OK_JSON = '{"answerable": false, "answer": "The documents do not say.", "used_chunk_ids": []}'


def _bad_request(code: str) -> groq.BadRequestError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return groq.BadRequestError(
        f"Error code: 400 - {code}",
        response=httpx.Response(400, request=request),
        body={"error": {"code": code, "message": "...", "type": "invalid_request_error"}},
    )


def _generator(outcomes: list) -> tuple[GroqAnswerGenerator, list]:
    """outcomes: per call, an exception to raise or a JSON string to return."""
    calls: list = []
    generator = GroqAnswerGenerator("unused", "model", "low", 30, 0, output_retries=2)

    async def fake_create(**kwargs):
        outcome = outcomes[len(calls)]
        calls.append(kwargs)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))])

    generator._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    return generator, calls


def test_output_parse_failure_is_retried_until_it_succeeds():
    generator, calls = _generator([_bad_request("output_parse_failed"), OK_JSON])
    answer = asyncio.run(generator.generate([]))
    assert answer.answerable is False and len(calls) == 2


def test_persistent_output_failure_names_the_code_after_all_retries():
    generator, calls = _generator([_bad_request("output_parse_failed")] * 3)
    with pytest.raises(AnswerGenerationError, match="output_parse_failed"):
        asyncio.run(generator.generate([]))
    assert len(calls) == 3


def test_other_bad_requests_are_not_retried():
    generator, calls = _generator([_bad_request("model_not_found"), OK_JSON])
    with pytest.raises(AnswerGenerationError, match="model_not_found"):
        asyncio.run(generator.generate([]))
    assert len(calls) == 1
