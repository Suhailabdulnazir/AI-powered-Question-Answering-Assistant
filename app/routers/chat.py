import uuid

from fastapi import APIRouter, HTTPException

from app.models.schemas import ChatRequest, ChatResponse, SourceReference
from app.services import document_registry
from app.services.rag_chain import handle_chat_turn
from app.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    documents = document_registry.list_documents()
    if not documents:
        raise HTTPException(
            status_code=400,
            detail="No documents have been uploaded yet. Upload a PDF before asking questions.",
        )

    if request.document_id and document_registry.get_document(request.document_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{request.document_id}' not found.",
        )

    session_id = request.session_id or str(uuid.uuid4())

    result = handle_chat_turn(request.question, session_id, request.document_id)

    logger.info(
        "Chat request handled | session_id=%s | question_len=%d | sources_count=%d | document_id_filter=%s",
        session_id, len(request.question), len(result["sources"]), request.document_id or "none",
    )

    return ChatResponse(
        answer=result["answer"],
        sources=[SourceReference(**s) for s in result["sources"]],
        session_id=session_id,
    )