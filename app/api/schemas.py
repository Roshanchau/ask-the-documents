"""The /ask API contract. Field names match the task brief exactly."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_SOURCES = 5
MAX_QUESTION_CHARS = 1000

Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
]


class AskRequest(BaseModel):
    # Unknown fields are ignored, not rejected: a client sending extras still works.
    question: Question


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str  # file name, e.g. "en_02_shipping_policy.md"
    passage: str   # text of the chunk that was used


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    answerable: bool
    sources: list[Source] = Field(default_factory=list, max_length=MAX_SOURCES)
