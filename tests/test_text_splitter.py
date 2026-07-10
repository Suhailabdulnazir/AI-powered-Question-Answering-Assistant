from langchain_core.documents import Document

from app.services.text_splitter import split_documents


def test_short_document_stays_as_one_chunk():
    docs = [Document(page_content="Short text.", metadata={"document_id": "d1", "page_number": 1})]
    chunks = split_documents(docs, chunk_size=900, chunk_overlap=175)
    assert len(chunks) == 1
    assert chunks[0].page_content == "Short text."


def test_long_document_splits_into_multiple_chunks():
    long_text = "This is a sentence. " * 100  # well over 900 chars
    docs = [Document(page_content=long_text, metadata={"document_id": "d1", "page_number": 1})]
    chunks = split_documents(docs, chunk_size=900, chunk_overlap=175)
    assert len(chunks) > 1


def test_no_blank_chunks_produced():
    long_text = "Word " * 500
    docs = [Document(page_content=long_text, metadata={"document_id": "d1", "page_number": 1})]
    chunks = split_documents(docs, chunk_size=900, chunk_overlap=175)
    for chunk in chunks:
        assert chunk.page_content.strip() != ""


def test_metadata_preserved_on_every_chunk():
    docs = [Document(
        page_content="Some page content here.",
        metadata={"document_id": "d1", "document_name": "test.pdf", "page_number": 3},
    )]
    chunks = split_documents(docs, chunk_size=900, chunk_overlap=175)
    for chunk in chunks:
        assert chunk.metadata["document_id"] == "d1"
        assert chunk.metadata["document_name"] == "test.pdf"
        assert chunk.metadata["page_number"] == 3


def test_chunk_ids_are_unique():
    long_text = "Sentence number filler text here. " * 100
    docs = [Document(page_content=long_text, metadata={"document_id": "d1", "page_number": 1})]
    chunks = split_documents(docs, chunk_size=900, chunk_overlap=175)
    chunk_ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunks_do_not_cross_page_boundaries():
    docs = [
        Document(page_content="A" * 50, metadata={"document_id": "d1", "page_number": 1}),
        Document(page_content="B" * 50, metadata={"document_id": "d1", "page_number": 2}),
    ]
    chunks = split_documents(docs, chunk_size=900, chunk_overlap=175)
    assert len(chunks) == 2
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[1].metadata["page_number"] == 2