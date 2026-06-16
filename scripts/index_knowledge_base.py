"""
CLI script to index the knowledge base into ChromaDB.

Usage:
    python -m scripts.index_knowledge_base
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.indexer.embedder import index_knowledge_base


def main() -> None:
    """Run the knowledge base indexing pipeline."""
    print("=" * 60)
    print("  Knowledge Base Indexing Pipeline")
    print("=" * 60)

    count = index_knowledge_base()

    print("=" * 60)
    print(f"  Done! {count} documents indexed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
