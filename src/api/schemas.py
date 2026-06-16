"""
Pydantic models for API request / response schemas.
"""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Incoming user query."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Pertanyaan dari merchant atau developer.",
        examples=["Bagaimana cara reset password?"],
    )


class SourceDocument(BaseModel):
    """A source document that contributed to the answer."""

    id: str = Field(..., description="ID dokumen sumber, e.g. ACC-001.")
    title: str = Field("", description="Judul dokumen.")
    category: str = Field("", description="Kategori dokumen.")
    subcategory: str = Field("", description="Sub-kategori dokumen.")
    score: float = Field(0.0, description="Skor relevansi dari hybrid retrieval.")


class QueryResponse(BaseModel):
    """Response returned by the RAG endpoint."""

    query: str = Field(..., description="Pertanyaan asli dari user.")
    answer: str = Field(..., description="Jawaban yang di-generate oleh AI.")
    sources: list[str] = Field(
        default_factory=list,
        description="List of source document IDs.",
    )
    cached: bool = Field(
        False,
        description="Apakah jawaban ini berasal dari cache.",
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    collection_count: int = Field(
        0, description="Jumlah dokumen di ChromaDB collection."
    )
    cache_size: int = Field(0, description="Jumlah entry di cache saat ini.")
