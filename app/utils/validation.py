import re
import uuid

from fastapi import UploadFile, HTTPException

ALLOWED_CONTENT_TYPES = {"application/pdf"}
ALLOWED_EXTENSION = ".pdf"

MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB — generous for a text-based PDF
def validate_file_size(raw_bytes: bytes, filename: str) -> None:
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"'{filename}' exceeds the maximum allowed size of 20MB.",
        )
        
def validate_pdf_upload(file: UploadFile) -> None:
    """
    Raises HTTPException(400) if the uploaded file is not an acceptable PDF.
    Does NOT check file content/corruption — that happens during extraction,
    since only actually opening the PDF reveals if it's readable.
    """
    filename = file.filename or ""

    if not filename.lower().endswith(ALLOWED_EXTENSION):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: '{filename}'. Only .pdf files are accepted.",
        )

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid content type: '{file.content_type}'. Expected application/pdf.",
        )


def validate_non_empty(raw_bytes: bytes, filename: str) -> None:
    """Raises HTTPException(400) if the uploaded file has no content."""
    if len(raw_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file '{filename}' is empty.",
        )


def sanitize_filename(filename: str) -> str:
    """
    Strips directory components and unsafe characters from a client-supplied filename.
    We never trust client-provided paths — this guards against path traversal
    (e.g. '../../etc/passwd.pdf') and unusual characters breaking the filesystem.
    """
    # Drop any directory path the client might have sent, keep only the base name
    base_name = filename.replace("\\", "/").split("/")[-1]

    # Allow only letters, numbers, dots, dashes, underscores, spaces
    safe_name = re.sub(r"[^A-Za-z0-9._\- ]", "_", base_name)

    return safe_name.strip() or "unnamed.pdf"


def generate_document_id() -> str:
    """Generates a UUID string to use as the internal document identifier."""
    return str(uuid.uuid4())