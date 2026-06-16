"""
In-memory response cache with TTL eviction.

Caches RAG responses keyed by a normalised version of the user query
so that identical (or near-identical) questions are served instantly
without hitting the LLM or vector store again.
"""

import hashlib
import time
from typing import Any

from src.config import settings


class ResponseCache:
    """Simple in-memory LRU-style cache with TTL.

    Attributes:
        max_size: Maximum number of cached entries.
        ttl: Time-to-live in seconds for each cache entry.
    """

    def __init__(
        self,
        max_size: int | None = None,
        ttl: int | None = None,
    ) -> None:
        self.max_size = max_size or settings.CACHE_MAX_SIZE
        self.ttl = ttl or settings.CACHE_TTL_SECONDS
        self._cache: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _normalize_query(query: str) -> str:
        """Normalise a query for cache-key generation.

        Lowercases, strips whitespace, and removes excess spaces
        so that "Cara  ganti  PASSWORD " and "cara ganti password"
        map to the same key.
        """
        return " ".join(query.lower().strip().split())

    @staticmethod
    def _hash_key(normalised: str) -> str:
        """Return a short SHA-256 hex digest as cache key."""
        return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:16]

    def get(self, query: str) -> dict[str, Any] | None:
        """Look up a cached response.

        Returns *None* on miss or if the entry has expired.

        Args:
            query: The raw user query.

        Returns:
            Cached response dict or None.
        """
        normalised = self._normalize_query(query)
        key = self._hash_key(normalised)

        entry = self._cache.get(key)
        if entry is None:
            return None

        # Check TTL
        if time.time() - entry["timestamp"] > self.ttl:
            del self._cache[key]
            return None

        return entry["data"]

    def put(self, query: str, data: dict[str, Any]) -> None:
        """Store a response in the cache.

        If the cache is full the oldest entry is evicted.

        Args:
            query: The raw user query.
            data: The response dict to cache.
        """
        normalised = self._normalize_query(query)
        key = self._hash_key(normalised)

        # Evict oldest if at capacity
        if len(self._cache) >= self.max_size and key not in self._cache:
            oldest_key = min(self._cache, key=lambda k: self._cache[k]["timestamp"])
            del self._cache[oldest_key]

        self._cache[key] = {
            "data": data,
            "timestamp": time.time(),
        }

    def clear(self) -> None:
        """Flush the entire cache."""
        self._cache.clear()

    @property
    def size(self) -> int:
        """Return the current number of cached entries."""
        return len(self._cache)
