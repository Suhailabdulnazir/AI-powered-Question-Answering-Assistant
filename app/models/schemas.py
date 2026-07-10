from typing import Optional
from pydantic import BaseModel, Field


# ---------- Document models ----------

class DocumentInfo(BaseModel):
    """Represents one uploaded document, returned by GET /documents."""
    document_id: str
    filename: str
    page_count: int
    chunk_count: int


class DocumentUploadResponse(BaseModel):
    """Returned after a successful POST /documents/upload."""
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    message: str = "Document uploaded and indexed successfully."


class DocumentListResponse(BaseModel):
    """Returned by GET /documents."""
    documents: list[DocumentInfo]
    total: int


class DocumentDeleteResponse(BaseModel):
    """Returned by DELETE /documents/{id}."""
    document_id: str
    message: str = "Document deleted successfully."


# ---------- Chat models ----------

class ChatRequest(BaseModel):
    """Incoming request body for POST /chat."""
    question: str = Field(..., min_length=1, max_length=2000, description="The user's question")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID to maintain conversation history. "
                    "If omitted, a new session_id is generated and returned.",
    )
    document_id: Optional[str] = Field(
        default=None,
        description="Optional. If provided, restricts retrieval to only this "
                    "document's chunks. If omitted, searches across all uploaded documents.",
    )


class SourceReference(BaseModel):
    """One retrieved source shown to the user for a chat answer."""
    document: str
    page: int


class ChatResponse(BaseModel):
    """Returned by POST /chat."""
    answer: str
    sources: list[SourceReference]
    session_id: str


# ---------- Error model ----------

class ErrorResponse(BaseModel):
    """Standard shape for error responses across the API."""
    error: str
    detail: Optional[str] = None