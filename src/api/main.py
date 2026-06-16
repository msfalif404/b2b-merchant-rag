"""
FastAPI application entry point.

Run with:
    uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router

app = FastAPI(
    title="B2B Merchant Support RAG API",
    description=(
        "AI-powered customer support API for B2B merchants. "
        "Uses hybrid retrieval (vector + BM25) with LangGraph orchestration "
        "and response caching."
    ),
    version="1.0.0",
)

# CORS — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(router, prefix="/api/v1", tags=["RAG"])


@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    """Root endpoint — basic welcome message."""
    return {
        "message": "B2B Merchant Support RAG API",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
