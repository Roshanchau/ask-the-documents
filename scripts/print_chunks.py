"""Print every chunk produced by ingestion.

Usage:
    python -m scripts.print_chunks [--documents-dir documents]
"""

import argparse
from pathlib import Path

from app.chunking.ingest import load_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Print all document chunks.")
    parser.add_argument("--documents-dir", type=Path, default=Path("documents"))
    args = parser.parse_args()

    chunks = load_chunks(args.documents_dir)
    for chunk in chunks:
        print(f"=== {chunk.id}  ({chunk.document}, {len(chunk.body)} chars)")
        print(chunk.text)
        print()
    print(f"{len(chunks)} chunks from {len({c.document for c in chunks})} documents")


if __name__ == "__main__":
    main()
