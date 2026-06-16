"""
Node functions for the LangGraph RAG workflow.

Each function receives the current ``AgentState`` and returns a partial
state update dict.
"""

from typing import Any

from openai import OpenAI

from src.config import settings
from src.agent.state import AgentState
from src.agent.prompts import SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE
from src.cache.response_cache import ResponseCache
from src.retriever.hybrid_retriever import HybridRetriever

# ---- Module-level singletons (initialised lazily) ----
_retriever: HybridRetriever | None = None
_cache: ResponseCache | None = None
_openai_client: OpenAI | None = None


def get_retriever() -> HybridRetriever:
    """Lazy-initialise the hybrid retriever."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def get_cache() -> ResponseCache:
    """Lazy-initialise the response cache."""
    global _cache
    if _cache is None:
        _cache = ResponseCache()
    return _cache


def get_openai_client() -> OpenAI:
    """Lazy-initialise the OpenAI client."""
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai_client


# ---- Node functions ----


def check_cache(state: AgentState) -> dict[str, Any]:
    """Check whether a cached response exists for this query.

    Returns:
        Partial state with ``response``, ``sources``, and ``cached``
        populated if there was a cache hit; empty dict otherwise.
    """
    cache = get_cache()
    cached = cache.get(state["query"])

    if cached is not None:
        print(f"[Cache] HIT for query: {state['query'][:60]}...")
        return {
            "response": cached["response"],
            "sources": cached["sources"],
            "cached": True,
        }

    print(f"[Cache] MISS for query: {state['query'][:60]}...")
    return {"cached": False}


def retrieve(state: AgentState) -> dict[str, Any]:
    """Run hybrid retrieval (vector + BM25) for the user query.

    Returns:
        Partial state with ``retrieved_docs`` populated.
    """
    retriever = get_retriever()
    docs = retriever.search(state["query"])
    print(f"[Retrieve] Found {len(docs)} documents")
    return {"retrieved_docs": docs}


def generate(state: AgentState) -> dict[str, Any]:
    """Generate an answer using GPT-4o-mini grounded on retrieved docs.

    Returns:
        Partial state with ``response`` and ``sources`` populated.
    """
    docs = state.get("retrieved_docs", [])

    # Build context from retrieved documents
    context_parts: list[str] = []
    sources: list[str] = []
    for doc in docs:
        doc_id = doc.get("id", "unknown")
        title = doc.get("title", "")
        content = doc.get("content", "")
        category = doc.get("category", "")

        context_parts.append(
            f"[{doc_id}] ({category}) {title}\n{content}"
        )
        sources.append(doc_id)

    context = "\n\n".join(context_parts) if context_parts else "Tidak ada konteks yang ditemukan."

    # Build the prompt
    user_message = RAG_PROMPT_TEMPLATE.format(
        context=context,
        query=state["query"],
    )

    # Call OpenAI
    client = get_openai_client()
    completion = client.chat.completions.create(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    response_text = completion.choices[0].message.content or ""
    print(f"[Generate] Response length: {len(response_text)} chars")

    # Store in cache
    cache = get_cache()
    cache.put(state["query"], {"response": response_text, "sources": sources})

    return {"response": response_text, "sources": sources}
