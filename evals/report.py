"""Render evaluation results as a markdown report."""

from collections.abc import Sequence
from dataclasses import dataclass, fields

from app.api.schemas import AskResponse
from evals.scoring import Score

_MARK = {True: "✅", False: "❌", None: "n/a"}


@dataclass(frozen=True)
class Row:
    item: dict
    retrieval_rank: int | None
    response: AskResponse | None
    score: Score
    error: str | None = None


def render(rows: Sequence[Row], run_info: dict[str, str]) -> str:
    metrics = [f.name for f in fields(Score)]
    lines = ["# Evaluation results", ""]
    lines += [f"- **{key}:** {value}" for key, value in run_info.items()]
    lines += ["", "## Summary", "", "| Metric | Score |", "|---|---|"]
    for metric in metrics:
        values = [getattr(r.score, metric) for r in rows]
        applicable = [v for v in values if v is not None]
        lines.append(f"| {metric} | {sum(applicable)}/{len(applicable)} |")
    passed = sum(1 for r in rows if r.score.passed)
    lines.append(f"| **all checks** | **{passed}/{len(rows)}** |")

    lines += ["", "## Per question", "",
              "| ID | Lang | Question | Answer | Sources | Retrieval rank | "
              + " | ".join(metrics) + " | Pass |",
              "|" + "---|" * (6 + len(metrics) + 1)]
    for r in rows:
        answer = r.response.answer if r.response else f"ERROR: {r.error}"
        sources = ", ".join(s.document for s in r.response.sources) if r.response else ""
        marks = [_MARK[getattr(r.score, m)] for m in metrics]
        lines.append("| " + " | ".join([
            r.item["id"], r.item["language"], _cell(r.item["question"]), _cell(answer),
            _cell(sources) or "—", str(r.retrieval_rank or "—"), *marks,
            _MARK[r.score.passed],
        ]) + " |")
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
