from collections import deque
from threading import Lock

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

# NON-PERSISTENT: this history lives only in server memory.
# Restarting the server clears all conversation history for every session.
# This matches the spec's explicit instruction: "a simple in-memory
# conversation store... clearly documented as non-persistent."
_history: dict[str, deque] = {}
_lock = Lock()


def get_history(session_id: str) -> list[dict]:
    """
    Returns this session's past exchanges, oldest first.
    Each exchange is a dict: {"question": ..., "answer": ...}
    Returns an empty list if the session has no history yet.
    """
    with _lock:
        dq = _history.get(session_id)
        return list(dq) if dq else []


def add_exchange(session_id: str, question: str, answer: str) -> None:
    """
    Appends one exchange to a session's history. The deque's maxlen
    automatically drops the oldest exchange once more than
    settings.max_history_exchanges (5) are stored — this is what
    enforces "keep only the latest 5 exchanges" with zero extra logic.
    """
    with _lock:
        if session_id not in _history:
            _history[session_id] = deque(maxlen=settings.max_history_exchanges)
        _history[session_id].append({"question": question, "answer": answer})
        current_len = len(_history[session_id])
    logger.info("Stored exchange | session_id=%s | history_len=%d", session_id, current_len)


def clear_history(session_id: str) -> None:
    """Removes a session's history entirely. Not required by spec, but
    useful for testing and for a future 'reset conversation' feature."""
    with _lock:
        _history.pop(session_id, None)