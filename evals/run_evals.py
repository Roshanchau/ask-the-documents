"""Run the sample questions through the real system and write a markdown results table.

Usage:
    python -m evals.run_evals [--questions questions.json] [--out evals/results.md] [--delay 15]

Needs GROQ_API_KEY. Questions run one at a time with a pause between them, to stay
within Groq's free tier; the Groq SDK also retries 429s, honouring Retry-After.
The answer cache is bypassed so every answer is fresh.
"""

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from app.bootstrap.container import RETRIEVAL_TOP_K, build_groq_generator, build_retrieval
from app.config.settings import PROJECT_ROOT, get_settings
from app.domain.models import AnswerGenerationError
from app.pipeline.qa_pipeline import QAPipeline
from evals.report import Row, render
from evals.scoring import rank_of, score, score_failure


async def run(questions_path: Path, out_path: Path, delay_seconds: float) -> None:
    settings = get_settings()
    retriever, _ = await build_retrieval(settings)
    pipeline = QAPipeline(retriever, build_groq_generator(settings))
    items = json.loads(questions_path.read_text(encoding="utf-8"))

    rows: list[Row] = []
    for i, item in enumerate(items):
        if i:
            await asyncio.sleep(delay_seconds)  # pace calls for the free tier
        retrieved = [c.document for c in await retriever.retrieve(item["question"])]
        rank = rank_of(item["source_document"], retrieved) if item["source_document"] else None
        try:
            response = await pipeline.answer(item["question"])
        except AnswerGenerationError as exc:  # record and keep going
            rows.append(Row(item, rank, None, score_failure(item, retrieved), error=str(exc)))
            print(f"{item['id']}: ERROR {exc}")
            continue
        result = score(item, retrieved, response)
        rows.append(Row(item, rank, response, result))
        print(f"{item['id']}: {'PASS' if result.passed else 'FAIL'}  {result}")

    run_info = {
        "Date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "LLM": f"{settings.llm_model} (reasoning effort: {settings.llm_reasoning_effort})",
        "Embeddings": f"{settings.embedding_model} ({settings.embedding_dim} dimensions)",
        "Retrieval": f"BM25 + cosine, RRF, top {RETRIEVAL_TOP_K}",
        "Questions": questions_path.name,
    }
    out_path.write_text(render(rows, run_info), encoding="utf-8")
    passed = sum(1 for r in rows if r.score and r.score.passed)
    print(f"\n{passed}/{len(rows)} questions passed all checks. Report: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the system on questions.json.")
    parser.add_argument("--questions", type=Path, default=PROJECT_ROOT / "questions.json")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "evals" / "results.md")
    parser.add_argument("--delay", type=float, default=15.0, help="seconds between LLM calls")
    args = parser.parse_args()
    asyncio.run(run(args.questions, args.out, args.delay))


if __name__ == "__main__":
    main()
