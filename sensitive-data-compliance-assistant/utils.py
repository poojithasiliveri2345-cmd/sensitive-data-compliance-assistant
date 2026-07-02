"""
utils.py
--------
Shared utility functions used across the application:
- Logging configuration
- Input validation (file type / size checks)
- Small text-processing helpers (chunking, cleaning)

Keeping these in one module avoids duplicating boilerplate in
app.py, parser.py, detector.py, summarizer.py, and qa.py.
"""

import logging
import os
import re
from typing import List

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
# A single, application-wide logger. Streamlit re-executes the script on every
# interaction, so we guard against attaching duplicate handlers.
def get_logger(name: str = "compliance_assistant") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

        # Also persist logs to a file for auditability (bonus: "audit logging")
        os.makedirs("logs", exist_ok=True)
        file_handler = logging.FileHandler("logs/app.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


logger = get_logger()

# ---------------------------------------------------------------------------
# Validation constants
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".csv"}
MAX_FILE_SIZE_MB = 10  # Reasonable cap for a demo/internship-scale app


class ValidationError(Exception):
    """Raised when an uploaded file fails validation checks."""
    pass


def validate_uploaded_file(uploaded_file) -> None:
    """
    Validate a Streamlit UploadedFile object before processing.

    Checks:
        1. File extension is one of PDF / TXT / CSV
        2. File size does not exceed MAX_FILE_SIZE_MB
        3. File is not empty

    Raises:
        ValidationError with a human-readable message if any check fails.
    """
    if uploaded_file is None:
        raise ValidationError("No file was uploaded.")

    filename = uploaded_file.name
    ext = os.path.splitext(filename)[1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext}'. Allowed types: PDF, TXT, CSV."
        )

    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValidationError(
            f"File too large ({size_mb:.2f} MB). Max allowed is {MAX_FILE_SIZE_MB} MB."
        )

    if uploaded_file.size == 0:
        raise ValidationError("Uploaded file is empty.")

    logger.info(f"File '{filename}' passed validation ({size_mb:.2f} MB, {ext}).")


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize whitespace to make regex matching and chunking more reliable."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """
    Split text into overlapping chunks for the lightweight RAG pipeline in qa.py.

    Args:
        text: full document text
        chunk_size: approximate number of characters per chunk
        overlap: number of characters shared between consecutive chunks,
                 which helps avoid losing context at chunk boundaries.

    Returns:
        List of text chunks.
    """
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        if end == text_len:
            break
        start = end - overlap  # step forward but keep overlap

    return chunks


def mask_value(value: str, visible_chars: int = 4) -> str:
    """
    Redact a sensitive value, keeping only the last `visible_chars` characters
    visible. Used by the UI to display detected data safely (bonus: data masking).

    Example: mask_value("1234567890123456") -> "************3456"
    """
    if len(value) <= visible_chars:
        return "*" * len(value)
    return "*" * (len(value) - visible_chars) + value[-visible_chars:]
