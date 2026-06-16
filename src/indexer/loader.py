"""
Knowledge base loader.
Reads all JSON files from the knowledge base directory and returns
a flat list of document dicts ready for embedding.
"""

import json
from pathlib import Path
from typing import Any

from src.config import settings


def load_knowledge_base(kb_dir: str | None = None) -> list[dict[str, Any]]:
    """Load all JSON knowledge base files and return a flat list of entries.

    Each entry is enriched with ``source_file`` so we can trace back
    to the original file during debugging.

    Args:
        kb_dir: Path to the knowledge base directory.
                Defaults to ``settings.KNOWLEDGE_BASE_DIR``.

    Returns:
        List of dicts, one per FAQ entry.
    """
    kb_path = Path(kb_dir or settings.KNOWLEDGE_BASE_DIR)

    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_path}")

    documents: list[dict[str, Any]] = []

    for json_file in sorted(kb_path.glob("*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            entries = json.load(f)

        for entry in entries:
            entry["source_file"] = json_file.name
            documents.append(entry)

    print(f"[Loader] Loaded {len(documents)} entries from {kb_path}")
    return documents


def build_embed_text(entry: dict[str, Any]) -> str:
    """Build the text string used for embedding.

    Combines category, title, content, and keywords into a single
    string that gives the embedding model maximum context.

    Args:
        entry: A single knowledge base entry dict.

    Returns:
        Combined text for embedding.
    """
    category = entry.get("category", "")
    subcategory = entry.get("subcategory", "")
    title = entry.get("title", "")
    content = entry.get("content", "")
    keywords = entry.get("keywords", [])

    parts = [
        f"Kategori: {category} - {subcategory}",
        f"Pertanyaan: {title}",
        f"Jawaban: {content}",
        f"Keywords: {', '.join(keywords)}",
    ]
    return "\n".join(parts)
