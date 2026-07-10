from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.logging_config import get_logger

logger = get_logger(__name__)


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """
    Splits page-level Documents into smaller chunk Documents using LangChain's
    RecursiveCharacterTextSplitter.

    We call split_documents() (not split_text()) specifically because it
    automatically copies each source Document's metadata (document_id,
    document_name, page_number) onto every chunk it produces — we never have
    to manually re-attach that metadata ourselves.

    Because each input Document is exactly one page, the splitter never
    merges text across two different pages, so every resulting chunk's
    page_number stays accurate and unambiguous.

    separators are tried in order: paragraph breaks first, then line breaks,
    then sentence ends, then words, then raw characters as a last resort.
    This means splits happen at natural boundaries whenever possible, rather
    than mid-word.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    # Guard against blank/whitespace-only chunks (rare edge case at odd boundaries)
    chunks = [c for c in chunks if c.page_content.strip()]

    # Attach a stable, unique chunk_id to each chunk's metadata.
    # ChromaDB needs a unique ID per chunk, and we need it for citations/deletion.
    for index, chunk in enumerate(chunks):
        document_id = chunk.metadata.get("document_id")
        chunk.metadata["chunk_id"] = f"{document_id}_chunk_{index}"

    logger.info("Split into %d chunks using LangChain RecursiveCharacterTextSplitter", len(chunks))
    return chunks