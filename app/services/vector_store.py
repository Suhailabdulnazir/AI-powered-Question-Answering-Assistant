from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import settings
from app.logging_config import get_logger


from fastapi import HTTPException
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logger = get_logger(__name__)

_embedding_model: HuggingFaceEmbeddings | None = None
_vectorstore: Chroma | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Loads the embedding model once and reuses it across requests (singleton
    pattern). Loading all-MiniLM-L6-v2 takes a few seconds — we don't want
    to pay that cost on every single upload or chat request.
    """
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading embedding model all-MiniLM-L6-v2 (first load takes a moment)...")
        _embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _embedding_model


def get_vectorstore() -> Chroma:
    """
    Returns a singleton Chroma vectorstore instance backed by persistent
    local storage at settings.chroma_dir, so data survives server restarts.
    """
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name="rag_documents",
            embedding_function=get_embedding_model(),
            persist_directory=settings.chroma_dir,
        )
    return _vectorstore

def add_chunks(chunks: list[Document]) -> None:
    if not chunks:
        logger.info("No chunks to add — skipping vector store write.")
        return
    try:
        ids = [chunk.metadata["chunk_id"] for chunk in chunks]
        vectorstore = get_vectorstore()
        vectorstore.add_documents(documents=chunks, ids=ids)
        logger.info("Added %d chunks to ChromaDB", len(chunks))
    except Exception as exc:
        logger.error("Failed to add chunks to ChromaDB: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to store document in the vector database.")


def delete_document_chunks(document_id: str) -> None:
    try:
        vectorstore = get_vectorstore()
        vectorstore.delete(where={"document_id": document_id})
        logger.info("Deleted all chunks for document_id=%s from ChromaDB", document_id)
    except Exception as exc:
        logger.error("Failed to delete chunks for document_id=%s: %s", document_id, exc)
        raise HTTPException(status_code=500, detail="Failed to delete document data from the vector database.")


# def add_chunks(chunks: list[Document]) -> None:
#     """Embeds and stores a list of chunk Documents in ChromaDB."""
#     if not chunks:
#         logger.info("No chunks to add — skipping vector store write.")
#         return

#     ids = [chunk.metadata["chunk_id"] for chunk in chunks]
#     vectorstore = get_vectorstore()
#     vectorstore.add_documents(documents=chunks, ids=ids)
#     logger.info("Added %d chunks to ChromaDB", len(chunks))


# def delete_document_chunks(document_id: str) -> None:
#     """Removes every chunk belonging to a given document_id from ChromaDB."""
#     vectorstore = get_vectorstore()
#     vectorstore.delete(where={"document_id": document_id})
#     logger.info("Deleted all chunks for document_id=%s from ChromaDB", document_id)