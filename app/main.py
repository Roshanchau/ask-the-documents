"""FastAPI entry point: one endpoint, POST /ask."""

from fastapi import FastAPI
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class Source(BaseModel):
    document: str  # file name, e.g. "en_02_shipping_policy.md"
    passage: str   # text of the chunk that was used


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[Source] = Field(default_factory=list, max_length=5)


app = FastAPI(title="Ask the Documents")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    # Placeholder until retrieval and the LLM are wired in.
    return AskResponse(answer="Not implemented yet.", answerable=False, sources=[])
