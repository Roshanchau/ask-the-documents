"""Question -> answer: retrieve, build the prompt, generate, build the response."""

from app.interfaces.protocols import AnswerGenerator, Retriever
from app.llm.prompt import build_messages
from app.pipeline.response_builder import build_response
from app.api.schemas import AskResponse


class QAPipeline:
    def __init__(self, retriever: Retriever, generator: AnswerGenerator) -> None:
        self._retriever = retriever
        self._generator = generator

    async def answer(self, question: str) -> AskResponse:
        chunks = await self._retriever.retrieve(question)  # top 8, best first
        llm_answer = await self._generator.generate(build_messages(question, chunks))
        return build_response(question, llm_answer, chunks)
