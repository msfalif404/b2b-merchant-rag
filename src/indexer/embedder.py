"""
Embedder — generates OpenAI embeddings and upserts documents into ChromaDB.
"""

from typing import Any

from openai import OpenAI

from src.config import settings
from src.indexer.loader import build_embed_text, load_knowledge_base
from src.indexer.chroma_client import get_chroma_client, get_or_create_collection


def _get_openai_client() -> OpenAI:
    """Return an OpenAI client using the configured API key."""
    return OpenAI(api_key=settings.OPENAI_API_KEY)


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of texts via OpenAI.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors.
    """
    client = _get_openai_client()
    response = client.embeddings.create(
        input=texts,
        model=settings.EMBEDDING_MODEL,
    )
    return [item.embedding for item in response.data]


def index_knowledge_base() -> int:
    """Load the knowledge base, embed all entries, and upsert into ChromaDB.

    Returns:
        Number of documents indexed.
    """
    # 1. Load documents
    documents = load_knowledge_base()

    if not documents:
        print("[Embedder] No documents to index.")
        return 0

    # 2. Build texts for embedding
    texts = [build_embed_text(doc) for doc in documents]

    # 3. Generate embeddings (batch)
    print(f"[Embedder] Generating embeddings for {len(texts)} documents...")
    embeddings = generate_embeddings(texts)

    # 4. Prepare data for ChromaDB
    ids = [doc["id"] for doc in documents]
    metadatas = []
    for doc in documents:
        metadatas.append({
            "id": doc["id"],
            "category": doc.get("category", ""),
            "subcategory": doc.get("subcategory", ""),
            "title": doc.get("title", ""),
            "audience": doc.get("audience", ""),
            "keywords": ", ".join(doc.get("keywords", [])),
            "source_file": doc.get("source_file", ""),
        })

    # 5. Upsert into ChromaDB
    chroma_client = get_chroma_client()
    collection = get_or_create_collection(chroma_client)

    # ChromaDB supports batch upsert
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    print(f"[Embedder] Successfully indexed {len(ids)} documents into ChromaDB.")
    return len(ids)
