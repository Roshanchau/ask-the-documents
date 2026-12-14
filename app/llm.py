"""Answer generation with the Groq API, constrained to the LLMAnswer JSON schema."""

import groq
from groq import AsyncGroq
from pydantic import ValidationError

from app.domain import AnswerGenerationError, LLMAnswer

_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "strict": True,  # the model can only emit JSON that matches the schema
        "schema": LLMAnswer.model_json_schema(),
    },
}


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
    ) -> None:
        self._client = AsyncGroq(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries)
        self._model = model
        self._reasoning_effort = reasoning_effort

    async def generate(self, messages: list[dict[str, str]]) -> LLMAnswer:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                response_format=_RESPONSE_FORMAT,
                reasoning_effort=self._reasoning_effort,
            )
        except groq.APIError as exc:  # status errors, timeouts, connection errors
            raise AnswerGenerationError(f"Groq request failed: {type(exc).__name__}") from exc
        # Validate anyway: defence in depth if the provider ever relaxes the schema.
        try:
            return LLMAnswer.model_validate_json(response.choices[0].message.content or "")
        except ValidationError as exc:
            raise AnswerGenerationError("Groq answer did not match the schema") from exc
