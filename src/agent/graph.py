"""
LangGraph workflow definition for the RAG agent.

The graph is:

    check_cache ──► (cached?) ──yes──► END
                        │
                       no
                        │
                    retrieve ──► generate ──► END
"""

from langgraph.graph import StateGraph, END

from src.agent.state import AgentState
from src.agent.nodes import check_cache, retrieve, generate


def _should_retrieve(state: AgentState) -> str:
    """Routing function: skip retrieval+generation if cached."""
    if state.get("cached"):
        return "end"
    return "retrieve"


def build_graph() -> StateGraph:
    """Build and compile the LangGraph RAG workflow.

    Returns:
        A compiled LangGraph ``StateGraph`` ready to invoke.
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("check_cache", check_cache)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)

    # Set entry point
    graph.set_entry_point("check_cache")

    # Conditional edge: cache hit → END, cache miss → retrieve
    graph.add_conditional_edges(
        "check_cache",
        _should_retrieve,
        {
            "end": END,
            "retrieve": "retrieve",
        },
    )

    # Sequential edges
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


# Pre-built compiled graph instance
rag_graph = build_graph()
