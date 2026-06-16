"""
BM25 retriever for keyword-based search.

Builds a BM25 index over the knowledge base documents so that
keyword-heavy queries (exact product names, error codes, etc.)
still surface the right documents even when the embedding model
misses them.
"""

import re
from typing import Any

from rank_bm25 import BM25Okapi

from src.indexer.loader import build_embed_text, load_knowledge_base


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer.

    Strips punctuation and lowercases everything so that BM25
    matching is case-insensitive and not thrown off by commas, etc.

    Args:
        text: Raw text string.

    Returns:
        List of lowercased tokens.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


class BM25Retriever:
    """In-memory BM25 index over the knowledge base.

    Attributes:
        documents: The raw knowledge base entries.
        corpus_texts: The combined text used for each entry.
        bm25: The ``BM25Okapi`` index.
    """

    def __init__(self, documents: list[dict[str, Any]] | None = None) -> None:
        """Build the BM25 index.

        Args:
            documents: Pre-loaded KB entries.  If *None*, they are
                       loaded from disk via :func:`load_knowledge_base`.
        """
        if documents is None:
            documents = load_knowledge_base()

        self.documents = documents
        self.corpus_texts = [build_embed_text(doc) for doc in documents]

        tokenized_corpus = [_tokenize(text) for text in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        print(f"[BM25] Index built with {len(documents)} documents")

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the top-k documents ranked by BM25 score.

        Each result dict contains:
        - ``document``: the original KB entry dict
        - ``score``: the raw BM25 score
        - ``text``: the combined text used for embedding

        Args:
            query: User query string.
            top_k: Number of results to return.

        Returns:
            List of result dicts sorted by score (descending).
        """
        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Pair each document with its score and sort descending
        scored = sorted(
            zip(range(len(self.documents)), scores),
            key=lambda x: x[1],
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for idx, score in scored[:top_k]:
            results.append({
                "document": self.documents[idx],
                "score": float(score),
                "text": self.corpus_texts[idx],
            })

        return results
