"""HTTP layer: POST /ask."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response

from app.config.settings import get_settings
from app.bootstrap.container import Services, build_services
from app.domain.models import AnswerGenerationError
from app.api.schemas import AskRequest, AskResponse

CACHE_HEADER = "X-Cache"
log = logging.getLogger(__name__)


def create_app(services: Services | None = None) -> FastAPI:
    """Tests pass ready-made services; in production they are built at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or await build_services(get_settings())
        yield

    app = FastAPI(title="Ask the Documents", lifespan=lifespan)

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request, response: Response) -> AskResponse:
        services: Services = request.app.state.services

        cached = await services.cache.get(body.question)
        if cached is not None:
            response.headers[CACHE_HEADER] = "HIT"
            return cached

        try:
            result = await services.answerer.answer(body.question)
        except AnswerGenerationError as exc:  # not cached: the next call retries
            log.warning("answer generation failed: %s", exc)  # never logs the question
            raise HTTPException(503, "The answer service is temporarily unavailable. Please retry.") from exc

        await services.cache.put(body.question, result)
        response.headers[CACHE_HEADER] = "MISS"
        return result

    return app


app = create_app()
