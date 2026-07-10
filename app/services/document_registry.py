import json
import os
from threading import Lock

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

REGISTRY_PATH = os.path.join(os.path.dirname(settings.chroma_dir), "documents_registry.json")
_lock = Lock()


def _load_registry() -> dict:
    if not os.path.exists(REGISTRY_PATH):
        return {}
    try:
        with open(REGISTRY_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Registry file unreadable/corrupted, treating as empty: %s", exc)
        return {}

def _save_registry(registry: dict) -> None:
    os.makedirs(os.path.dirname(REGISTRY_PATH), exist_ok=True)
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2)


def add_document(document_id: str, filename: str, page_count: int, chunk_count: int) -> None:
    """Records a newly uploaded document. Thread-safe via a simple lock."""
    with _lock:
        registry = _load_registry()
        registry[document_id] = {
            "document_id": document_id,
            "filename": filename,
            "page_count": page_count,
            "chunk_count": chunk_count,
        }
        _save_registry(registry)
    logger.info("Registered document %s in registry", document_id)


def list_documents() -> list[dict]:
    """Returns all registered documents as a list of dicts."""
    with _lock:
        registry = _load_registry()
    return list(registry.values())


def get_document(document_id: str) -> dict | None:
    """Returns one document's registry entry, or None if it doesn't exist."""
    with _lock:
        registry = _load_registry()
    return registry.get(document_id)


def remove_document(document_id: str) -> bool:
    """Removes a document from the registry. Returns True if it existed."""
    with _lock:
        registry = _load_registry()
        if document_id not in registry:
            return False
        del registry[document_id]
        _save_registry(registry)
    logger.info("Removed document %s from registry", document_id)
    return True