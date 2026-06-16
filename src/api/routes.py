"""
API route handlers.
"""

from fastapi import APIRouter, HTTPException

from src.agent.graph import rag_graph
from src.agent.nodes import get_cache
from src.api.schemas import QueryRequest, QueryResponse, HealthResponse
from src.indexer.chroma_client import get_chroma_client, get_or_create_collection

router = APIRouter()


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Tanya customer support AI",
    description="Kirim pertanyaan dan dapatkan jawaban dari knowledge base menggunakan RAG.",
)
async def query_rag(request: QueryRequest) -> QueryResponse:
    """Handle a user query through the RAG pipeline."""
    try:
        # Invoke the LangGraph workflow
        result = rag_graph.invoke({
            "query": request.query,
            "retrieved_docs": [],
            "response": "",
            "sources": [],
            "cached": False,
        })

        return QueryResponse(
            query=request.query,
            answer=result.get("response", ""),
            sources=result.get("sources", []),
            cached=result.get("cached", False),
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}",
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Cek status API, jumlah dokumen di ChromaDB, dan ukuran cache.",
)
async def health_check() -> HealthResponse:
    """Return system health information."""
    try:
        collection = get_or_create_collection(get_chroma_client())
        cache = get_cache()

        return HealthResponse(
            status="ok",
            collection_count=collection.count(),
            cache_size=cache.size,
        )
    except Exception as e:
        return HealthResponse(status=f"error: {str(e)}")


@router.post(
    "/cache/clear",
    summary="Clear response cache",
    description="Hapus semua entry dari response cache.",
)
async def clear_cache() -> dict[str, str]:
    """Flush the response cache."""
    cache = get_cache()
    cache.clear()
    return {"status": "cache cleared"}
