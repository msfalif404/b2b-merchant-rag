"""
Hybrid retriever — combines ChromaDB vector search with BM25 keyword search.

Uses Reciprocal Rank Fusion (RRF) to merge the two ranked lists into a
single result set.  The ``bm25_weight`` and ``vector_weight`` parameters
control how much each source contributes to the final ranking.
"""

from typing import Any

from openai import OpenAI

from src.config import settings
from src.indexer.chroma_client import get_chroma_client, get_or_create_collection
from src.retriever.bm25_retriever import BM25Retriever


class HybridRetriever:
    """Retrieve documents using both vector similarity and BM25 keyword matching.

    The two ranked lists are fused via **Reciprocal Rank Fusion (RRF)**
    so that a document appearing at the top of *both* lists gets the
    highest final score.

    Attributes:
        bm25: The BM25 retriever instance.
        collection: The ChromaDB collection.
        openai_client: OpenAI client for generating query embeddings.
        top_k: Number of final results to return.
        bm25_weight: Weight for BM25 scores in fusion.
        vector_weight: Weight for vector similarity scores in fusion.
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever | None = None,
        top_k: int | None = None,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
    ) -> None:
        self.bm25 = bm25_retriever or BM25Retriever()
        self.collection = get_or_create_collection(get_chroma_client())
        self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.top_k = top_k or settings.RETRIEVER_TOP_K
        self.bm25_weight = bm25_weight or settings.BM25_WEIGHT
        self.vector_weight = vector_weight or settings.VECTOR_WEIGHT

    def _embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for the user query."""
        response = self.openai_client.embeddings.create(
            input=[query],
            model=settings.EMBEDDING_MODEL,
        )
        return response.data[0].embedding

    def _vector_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Run a vector similarity search against ChromaDB."""
        query_embedding = self._embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        docs: list[dict[str, Any]] = []
        if results and results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                docs.append({
                    "id": doc_id,
                    "text": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    # ChromaDB returns distances; convert to similarity
                    "score": 1 - (results["distances"][0][i] if results["distances"] else 0),
                })
        return docs

    def search(self, query: str) -> list[dict[str, Any]]:
        """Run hybrid search: vector + BM25 with Reciprocal Rank Fusion.

        Args:
            query: User query string.

        Returns:
            List of result dicts with keys:
            ``id``, ``title``, ``content``, ``category``,
            ``subcategory``, ``audience``, ``score``, ``source``.
        """
        fetch_k = self.top_k * 2  # fetch more from each source for better fusion

        # 1. Vector search
        vector_results = self._vector_search(query, fetch_k)

        # 2. BM25 search
        bm25_results = self.bm25.search(query, fetch_k)

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[str, float] = {}
        doc_data: dict[str, dict[str, Any]] = {}
        k = 60  # RRF constant

        # Score from vector search
        for rank, vr in enumerate(vector_results):
            doc_id = vr["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0)
            rrf_scores[doc_id] += self.vector_weight / (k + rank + 1)
            if doc_id not in doc_data:
                doc_data[doc_id] = {
                    "id": doc_id,
                    "title": vr["metadata"].get("title", ""),
                    "content": vr["text"],
                    "category": vr["metadata"].get("category", ""),
                    "subcategory": vr["metadata"].get("subcategory", ""),
                    "audience": vr["metadata"].get("audience", ""),
                    "keywords": vr["metadata"].get("keywords", ""),
                }

        # Score from BM25 search
        for rank, br in enumerate(bm25_results):
            doc_id = br["document"]["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0)
            rrf_scores[doc_id] += self.bm25_weight / (k + rank + 1)
            if doc_id not in doc_data:
                doc = br["document"]
                doc_data[doc_id] = {
                    "id": doc_id,
                    "title": doc.get("title", ""),
                    "content": br["text"],
                    "category": doc.get("category", ""),
                    "subcategory": doc.get("subcategory", ""),
                    "audience": doc.get("audience", ""),
                    "keywords": ", ".join(doc.get("keywords", [])),
                }

        # 4. Sort by fused score and return top_k
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

        results: list[dict[str, Any]] = []
        for doc_id in sorted_ids[: self.top_k]:
            entry = doc_data[doc_id].copy()
            entry["score"] = round(rrf_scores[doc_id], 6)
            entry["source"] = "hybrid"
            results.append(entry)

        return results
