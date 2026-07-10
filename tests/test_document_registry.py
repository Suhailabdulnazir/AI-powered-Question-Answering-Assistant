import os
import json
import pytest

from app.services import document_registry


@pytest.fixture(autouse=True)
def use_temp_registry(tmp_path, monkeypatch):
    """
    Redirects the registry to a temporary file for each test, so tests
    never touch your real data/documents_registry.json.
    """
    temp_registry_path = str(tmp_path / "test_registry.json")
    monkeypatch.setattr(document_registry, "REGISTRY_PATH", temp_registry_path)
    yield


def test_add_and_get_document():
    document_registry.add_document("doc1", "file1.pdf", page_count=3, chunk_count=10)
    result = document_registry.get_document("doc1")
    assert result["filename"] == "file1.pdf"
    assert result["page_count"] == 3
    assert result["chunk_count"] == 10


def test_get_nonexistent_document_returns_none():
    assert document_registry.get_document("does-not-exist") is None


def test_list_documents_returns_all_entries():
    document_registry.add_document("doc1", "a.pdf", 1, 2)
    document_registry.add_document("doc2", "b.pdf", 3, 4)
    docs = document_registry.list_documents()
    filenames = {d["filename"] for d in docs}
    assert filenames == {"a.pdf", "b.pdf"}


def test_remove_document_returns_true_when_existed():
    document_registry.add_document("doc1", "file1.pdf", 1, 1)
    assert document_registry.remove_document("doc1") is True
    assert document_registry.get_document("doc1") is None


def test_remove_document_returns_false_when_not_existed():
    assert document_registry.remove_document("never-existed") is False


def test_registry_persists_to_disk(tmp_path, monkeypatch):
    """Confirms data actually gets written to and read back from a file,
    matching what happens across a real server restart."""
    temp_path = str(tmp_path / "persist_test.json")
    monkeypatch.setattr(document_registry, "REGISTRY_PATH", temp_path)

    document_registry.add_document("doc1", "file1.pdf", 2, 5)

    with open(temp_path, "r") as f:
        raw = json.load(f)
    assert "doc1" in raw
    assert raw["doc1"]["filename"] == "file1.pdf"