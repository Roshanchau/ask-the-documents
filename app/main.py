"""FastAPI entry point: one endpoint, POST /ask."""

from fastapi import FastAPI

from app.schemas import AskRequest, AskResponse

app = FastAPI(title="Ask the Documents")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    # Placeholder until retrieval and the LLM are wired in.
    return AskResponse(answer="Not implemented yet.", answerable=False, sources=[])
