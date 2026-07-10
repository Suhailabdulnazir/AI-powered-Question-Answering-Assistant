import fitz  # PyMuPDF

from app.logging_config import get_logger
from langchain_core.documents import Document

logger = get_logger(__name__)


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be opened or contains no extractable text."""


class PageText:
    """Simple container: one page's extracted text plus its 1-based page number."""

    def __init__(self, page_number: int, text: str):
        self.page_number = page_number
        self.text = text


def extract_pages(pdf_bytes: bytes, filename: str) -> list[PageText]:
    """
    Opens a PDF from raw bytes and extracts text page by page.
    Page numbers returned are 1-based (page 1, not page 0) to match
    how a human would reference a page.

    Raises PDFExtractionError if the file can't be opened or has no text at all.
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        logger.error("Failed to open PDF '%s': %s", filename, exc)
        raise PDFExtractionError(
            f"'{filename}' could not be opened. It may be corrupted or not a valid PDF."
        ) from exc

    pages: list[PageText] = []
    for index, page in enumerate(doc):
        raw_text = page.get_text().strip()
        if raw_text:  # skip pages with no text at all (e.g. a blank page)
            pages.append(PageText(page_number=index + 1, text=raw_text))

    total_pages = doc.page_count  # capture this BEFORE closing the document
    doc.close()

    if not pages:
        logger.error("No extractable text found in '%s'", filename)
        raise PDFExtractionError(
            f"'{filename}' contains no extractable text. "
            "It may be a scanned/image-only PDF."
        )

    logger.info(
        "Extracted text from '%s' | total_pages=%d | pages_with_text=%d",
        filename, total_pages, len(pages),
    )
    return pages
def pages_to_documents(pages: list[PageText], document_id: str, document_name: str) -> list[Document]:
    """
    Converts our extracted pages into LangChain Document objects, one per page.
    page_number stays 1-based here, matching what we cite to the user later.
    This is the bridge between our own PyMuPDF extraction and LangChain's
    text-splitting and vector-store components, which both expect Documents.
    """
    return [
        Document(
            page_content=page.text,
            metadata={
                "document_id": document_id,
                "document_name": document_name,
                "page_number": page.page_number,
            },
        )
        for page in pages
    ]