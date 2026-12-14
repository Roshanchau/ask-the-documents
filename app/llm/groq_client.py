"""Answer generation with the Groq API, constrained to the LLMAnswer JSON schema."""

import logging

import groq
from groq import AsyncGroq
from pydantic import ValidationError

from app.llm.answer_format import RESPONSE_FORMAT
from app.domain.models import AnswerGenerationError, LLMAnswer

log = logging.getLogger(__name__)

# Groq rejects a generation it cannot parse as the schema. Generation is random,
# so retrying the same request usually succeeds. Other 400s are never retried.
_OUTPUT_ERRORS = {"output_parse_failed", "json_validate_failed"}


class GroqAnswerGenerator:
    """Implements interfaces.AnswerGenerator.

    The Groq SDK retries 408, 409, 429 and 5xx responses with exponential
    backoff (honouring Retry-After); other errors are raised immediately.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        reasoning_effort: str,
        timeout_seconds: float,
        max_retries: int,
        output_retries: int = 2,
    ) -> None:
        self._client = AsyncGroq(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries)
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._output_retries = output_retries

    async def generate(self, messages: list[dict[str, str]]) -> LLMAnswer:
        for attempt in range(self._output_retries + 1):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    response_format=RESPONSE_FORMAT,
                    reasoning_effort=self._reasoning_effort,
                )
                break
            except groq.BadRequestError as exc:
                code = _error_code(exc)
                if code in _OUTPUT_ERRORS and attempt < self._output_retries:
                    log.info("Groq output error %s; retrying (%d/%d)", code, attempt + 1, self._output_retries)
                    continue
                raise AnswerGenerationError(f"Groq request failed: BadRequestError ({code})") from exc
            except groq.APIError as exc:  # status errors, timeouts, connection errors
                raise AnswerGenerationError(f"Groq request failed: {type(exc).__name__}") from exc
        # Validate anyway: defence in depth if the provider ever relaxes the schema.
        try:
            return LLMAnswer.model_validate_json(response.choices[0].message.content or "")
        except ValidationError as exc:
            raise AnswerGenerationError("Groq answer did not match the schema") from exc


def _error_code(exc: groq.APIStatusError) -> str | None:
    body = exc.body if isinstance(exc.body, dict) else {}
    error = body.get("error", body)
    return error.get("code") if isinstance(error, dict) else None
