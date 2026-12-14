import asyncio

from app.domain.models import Chunk, LLMAnswer
from app.pipeline.qa_pipeline import QAPipeline


class FakeRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    async def retrieve(self, question: str) -> list[Chunk]:
        return self.chunks


class FakeGenerator:
    def __init__(self, answer: LLMAnswer) -> None:
        self.answer = answer
        self.messages: list[dict[str, str]] | None = None

    async def generate(self, messages):
        self.messages = messages
        return self.answer


CHUNKS = [Chunk(id=f"c{n}", document=f"doc_{n}.md", heading_path=("Doc",), body=f"Body {n}")
          for n in range(1, 9)]


def test_pipeline_sends_retrieved_chunks_and_returns_cited_sources():
    generator = FakeGenerator(LLMAnswer(answerable=True, answer="90 NIS.", used_chunk_ids=["c6"]))
    response = asyncio.run(QAPipeline(FakeRetriever(CHUNKS), generator).answer("Zipper price?"))

    user = generator.messages[1]["content"]
    assert all(f'<chunk id="c{n}">' in user for n in range(1, 9))
    assert response.model_dump() == {
        "answer": "90 NIS.",
        "answerable": True,
        "sources": [{"document": "doc_6.md", "passage": "Doc\n\nBody 6"}],
    }
