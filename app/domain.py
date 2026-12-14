"""Core data types shared across the app."""

from dataclasses import dataclass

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
