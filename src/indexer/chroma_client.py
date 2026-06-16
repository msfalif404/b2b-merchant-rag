"""
ChromaDB client and collection management.
"""

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config import settings


def get_chroma_client() -> chromadb.ClientAPI:
    """Create a persistent ChromaDB client.

    Returns:
        A ChromaDB ``PersistentClient`` pointed at the configured
        persist directory.
    """
    return chromadb.PersistentClient(
        path=settings.CHROMA_PERSIST_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_or_create_collection(
    client: chromadb.ClientAPI | None = None,
    collection_name: str | None = None,
) -> chromadb.Collection:
    """Get or create a ChromaDB collection.

    Args:
        client: Optional ChromaDB client. Creates one if not provided.
        collection_name: Name of the collection.
                         Defaults to ``settings.CHROMA_COLLECTION_NAME``.

    Returns:
        A ChromaDB ``Collection`` instance.
    """
    if client is None:
        client = get_chroma_client()

    name = collection_name or settings.CHROMA_COLLECTION_NAME

    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"[ChromaDB] Collection '{name}' ready — {collection.count()} documents")
    return collection
