"""The /ask API contract. Field names match the task brief exactly."""

from pydantic import BaseModel, ConfigDict, Field

MAX_SOURCES = 5


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str  # file name, e.g. "en_02_shipping_policy.md"
    passage: str   # text of the chunk that was used


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    answerable: bool
    sources: list[Source] = Field(default_factory=list, max_length=MAX_SOURCES)
