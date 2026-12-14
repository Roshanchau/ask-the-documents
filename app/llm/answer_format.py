"""The structured-output contract sent to the LLM: it must reply with an LLMAnswer.

The wrapper follows the OpenAI-compatible `response_format` shape that Groq uses.
"""

from app.domain.models import LLMAnswer

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "strict": True,  # the model can only emit JSON that matches the schema
        "schema": LLMAnswer.model_json_schema(),
    },
}
