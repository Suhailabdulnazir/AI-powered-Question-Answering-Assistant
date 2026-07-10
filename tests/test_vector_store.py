import pytest

from app.services import vector_store
from langchain_core.documents import Document


@pytest.fixture(autouse=True)
def isolated_vectorstore(tmp_path, monkeypatch):
    """
    Points ChromaDB at a temporary directory for each test, and resets
    the module's singleton so every test gets a fresh, isolated Chroma
    collection — never touching your real data/chroma directory.
    """
    monkeypatch.setattr(vector_store.settings, "chroma_dir", str(tmp_path / "test_chroma"))
    monkeypatch.setattr(vector_store, "_vectorstore", None)
    yield
    monkeypatch.setattr(vector_store, "_vectorstore", None)


def make_chunk(chunk_id: str, document_id: str, text: str, page: int = 1) -> Document:
    return Document(
        page_content=text,
        metadata={
            "document_id": document_id,
            "document_name": f"{document_id}.pdf",
            "page_number": page,
            "chunk_id": chunk_id,
        },
    )


def test_add_chunks_stores_them_retrievably():
    chunks = [make_chunk("c1", "doc1", "The refund policy allows returns within 30 days.")]
    vector_store.add_chunks(chunks)

    results = vector_store.get_vectorstore().similarity_search("refund policy", k=1)
    assert len(results) == 1
    assert "refund policy" in results[0].page_content.lower()


def test_add_chunks_with_empty_list_does_not_error():
    vector_store.add_chunks([])  # should simply no-op, not raise


def test_delete_document_chunks_removes_only_target_document():
    chunks_doc1 = [make_chunk("c1", "doc1", "Content about cats and pets.")]
    chunks_doc2 = [make_chunk("c2", "doc2", "Content about dogs and pets.")]
    vector_store.add_chunks(chunks_doc1)
    vector_store.add_chunks(chunks_doc2)

    vector_store.delete_document_chunks("doc1")

    remaining = vector_store.get_vectorstore().similarity_search("pets", k=5)
    remaining_doc_ids = {doc.metadata["document_id"] for doc in remaining}

    assert "doc1" not in remaining_doc_ids
    assert "doc2" in remaining_doc_ids


def test_get_embedding_model_returns_singleton():
    model1 = vector_store.get_embedding_model()
    model2 = vector_store.get_embedding_model()
    assert model1 is model2