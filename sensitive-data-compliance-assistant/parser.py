"""
parser.py
---------
Handles extraction of raw text from the three supported document types:
PDF, TXT, and CSV.

Design decision:
    Each parser returns a *plain text* representation of the document,
    regardless of source format. This keeps detector.py, summarizer.py,
    and qa.py format-agnostic -- they only ever deal with strings.
    CSV files are additionally returned as a pandas DataFrame so the UI
    can render them as a table if desired.
"""

import io
import os
from typing import Optional, Tuple

import pandas as pd
import pdfplumber

from utils import get_logger, clean_text

logger = get_logger(__name__)


class ParsingError(Exception):
    """Raised when a document cannot be parsed."""
    pass


def parse_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a PDF using pdfplumber.

    pdfplumber is chosen over PyPDF2 because it handles text layout
    (tables, columns) more reliably, which matters for detecting
    structured sensitive data like bank details laid out in tables.
    """
    text_parts = []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            if len(pdf.pages) == 0:
                raise ParsingError("PDF has no pages.")
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""
                text_parts.append(page_text)
                logger.info(f"Extracted page {i + 1}/{len(pdf.pages)} ({len(page_text)} chars)")
    except Exception as e:
        logger.error(f"Failed to parse PDF: {e}")
        raise ParsingError(f"Could not read PDF file: {e}")

    full_text = "\n".join(text_parts)
    if not full_text.strip():
        # Likely a scanned/image-only PDF with no extractable text layer.
        raise ParsingError(
            "No extractable text found in this PDF. It may be a scanned "
            "image-only document (OCR is listed as a bonus feature, not yet enabled)."
        )
    return clean_text(full_text)


def parse_txt(file_bytes: bytes) -> str:
    """Decode a TXT file, trying UTF-8 first then falling back to latin-1."""
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("UTF-8 decode failed, falling back to latin-1.")
        text = file_bytes.decode("latin-1", errors="replace")
    return clean_text(text)


def parse_csv(file_bytes: bytes) -> Tuple[str, Optional[pd.DataFrame]]:
    """
    Parse a CSV file into both:
        1. A flattened text representation (for regex scanning / QA context)
        2. A pandas DataFrame (for table rendering in the UI)
    """
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:
        logger.error(f"Failed to parse CSV: {e}")
        raise ParsingError(f"Could not read CSV file: {e}")

    if df.empty:
        raise ParsingError("CSV file is empty or has no rows.")

    # Flatten to text: header row + each row's values, so regex detectors
    # (which operate on plain text) can scan every cell.
    text_lines = [", ".join(str(c) for c in df.columns)]
    for _, row in df.iterrows():
        text_lines.append(", ".join(str(v) for v in row.values))

    flat_text = clean_text("\n".join(text_lines))
    return flat_text, df


def parse_document(filename: str, file_bytes: bytes) -> Tuple[str, Optional[pd.DataFrame]]:
    """
    Dispatch to the correct parser based on file extension.

    Returns:
        (text, dataframe_or_none)
    """
    ext = os.path.splitext(filename)[1].lower()
    logger.info(f"Parsing document '{filename}' as '{ext}'")

    if ext == ".pdf":
        return parse_pdf(file_bytes), None
    elif ext == ".txt":
        return parse_txt(file_bytes), None
    elif ext == ".csv":
        return parse_csv(file_bytes)
    else:
        raise ParsingError(f"Unsupported extension: {ext}")
