"""
Agent state schema for the LangGraph workflow.
"""

from typing import Any
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """State that flows through the LangGraph RAG pipeline.

    Attributes:
        query: The original user query.
        retrieved_docs: Documents returned by the hybrid retriever.
        response: The final generated answer text.
        sources: List of source document IDs used in the answer.
        cached: Whether the response was served from cache.
    """

    query: str
    retrieved_docs: list[dict[str, Any]]
    response: str
    sources: list[str]
    cached: bool
