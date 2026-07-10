import fitz
import pytest

from app.services.pdf_extractor import extract_pages, pages_to_documents, PDFExtractionError


def make_test_pdf_bytes(page_texts: list[str]) -> bytes:
    """Helper: builds a real, valid PDF in memory with one page per string given."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_pages_returns_correct_page_count():
    pdf_bytes = make_test_pdf_bytes(["Hello world", "Second page content"])
    pages = extract_pages(pdf_bytes, "test.pdf")
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2


def test_extract_pages_captures_text_content():
    pdf_bytes = make_test_pdf_bytes(["Unique marker ABC123"])
    pages = extract_pages(pdf_bytes, "test.pdf")
    assert "Unique marker ABC123" in pages[0].text


def test_extract_pages_skips_blank_pages_but_keeps_others():
    doc = fitz.open()
    doc.new_page()  # blank page, no text inserted
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Real content here")
    pdf_bytes = doc.tobytes()
    doc.close()

    pages = extract_pages(pdf_bytes, "test.pdf")
    # Only the page with real text should be returned
    assert len(pages) == 1
    assert "Real content here" in pages[0].text
    # Its page_number should reflect its true position (page 2), not be renumbered to 1
    assert pages[0].page_number == 2


def test_extract_pages_raises_on_corrupt_bytes():
    with pytest.raises(PDFExtractionError):
        extract_pages(b"this is not a real pdf", "corrupt.pdf")


def test_extract_pages_raises_when_no_text_anywhere():
    doc = fitz.open()
    doc.new_page()  # entirely blank, no text at all
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()

    with pytest.raises(PDFExtractionError):
        extract_pages(pdf_bytes, "blank.pdf")


def test_pages_to_documents_attaches_correct_metadata():
    pdf_bytes = make_test_pdf_bytes(["Page one text"])
    pages = extract_pages(pdf_bytes, "resume.pdf")
    documents = pages_to_documents(pages, document_id="doc-123", document_name="resume.pdf")

    assert len(documents) == 1
    assert documents[0].page_content == pages[0].text
    assert documents[0].metadata["document_id"] == "doc-123"
    assert documents[0].metadata["document_name"] == "resume.pdf"
    assert documents[0].metadata["page_number"] == 1