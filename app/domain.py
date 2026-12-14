"""Core data types shared across the app."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

HEADING_SEPARATOR = " > "


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage of a document."""

    id: str                       # stable: same document + heading path -> same id
    document: str                 # file name, e.g. "en_02_shipping_policy.md"
    heading_path: tuple[str, ...] # e.g. ("Shipping Policy", "Delivery inside Israel", "Standard delivery")
    body: str                     # section text under the deepest heading

    @property
    def text(self) -> str:
        """Heading path + body: what gets embedded and returned as the passage."""
        return f"{HEADING_SEPARATOR.join(self.heading_path)}\n\n{self.body}"


class LLMAnswer(BaseModel):
    """What the LLM must return. Its JSON schema is sent to the LLM as a strict output format."""

    model_config = ConfigDict(extra="forbid")

    answerable: bool           # decided first: the schema fixes the generation order
    answer: str
    used_chunk_ids: list[str]  # ids of the <chunk> elements the answer relies on


class AnswerGenerationError(Exception):
    """The LLM could not produce a valid answer (network, rate limit, bad output...)."""
