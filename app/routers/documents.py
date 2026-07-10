import os

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import settings
from app.logging_config import get_logger
from app.models.schemas import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentInfo,
    DocumentDeleteResponse,
)
from app.utils.validation import (
    validate_pdf_upload,
    validate_non_empty,
    sanitize_filename,
    generate_document_id,
    validate_file_size
)
from app.services.pdf_extractor import extract_pages, pages_to_documents, PDFExtractionError
from app.services.text_splitter import split_documents
from app.services.vector_store import add_chunks, delete_document_chunks
from app.services import document_registry

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)):
    validate_pdf_upload(file)

    raw_bytes = await file.read()
    validate_non_empty(raw_bytes, file.filename)
    validate_non_empty(raw_bytes, file.filename)
    validate_file_size(raw_bytes, file.filename)

    safe_filename = sanitize_filename(file.filename)
    document_id = generate_document_id()

    try:
        pages = extract_pages(raw_bytes, safe_filename)
    except PDFExtractionError as exc:
        logger.error("Extraction failed for upload '%s': %s", safe_filename, exc)
        raise HTTPException(status_code=422, detail=str(exc))

    page_documents = pages_to_documents(pages, document_id, safe_filename)
    chunks = split_documents(page_documents, settings.chunk_size, settings.chunk_overlap)
    add_chunks(chunks)

    os.makedirs(settings.upload_dir, exist_ok=True)
    stored_path = os.path.join(settings.upload_dir, f"{document_id}.pdf")
    with open(stored_path, "wb") as f:
        f.write(raw_bytes)

    document_registry.add_document(
        document_id=document_id,
        filename=safe_filename,
        page_count=len(pages),
        chunk_count=len(chunks),
    )

    logger.info(
        "Uploaded document | document_id=%s | filename=%s | pages=%d | chunks=%d",
        document_id, safe_filename, len(pages), len(chunks),
    )

    return DocumentUploadResponse(
        document_id=document_id,
        filename=safe_filename,
        page_count=len(pages),
        chunk_count=len(chunks),
    )


@router.get("", response_model=DocumentListResponse)
def list_documents():
    """Returns every uploaded document currently tracked in the registry."""
    documents = document_registry.list_documents()
    return DocumentListResponse(
        documents=[DocumentInfo(**doc) for doc in documents],
        total=len(documents),
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(document_id: str):
    """
    Deletes a document completely:
    - removes its chunks from ChromaDB
    - removes its stored PDF file from disk
    - removes its entry from the registry
    Returns 404 if the document_id doesn't exist.
    """
    existing = document_registry.get_document(document_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")

    delete_document_chunks(document_id)

    stored_path = os.path.join(settings.upload_dir, f"{document_id}.pdf")
    if os.path.exists(stored_path):
        os.remove(stored_path)
    else:
        logger.warning("PDF file for document_id=%s was already missing on disk", document_id)

    document_registry.remove_document(document_id)

    logger.info("Deleted document | document_id=%s", document_id)

    return DocumentDeleteResponse(document_id=document_id)