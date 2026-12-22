"""Ingestion errors. Each maps to an HTTP status and a stable, client-safe error code.

Messages must never contain document contents or internal details.
"""

from __future__ import annotations


class IngestionError(Exception):
    status_code = 422
    code = "ingestion_failed"
    default_message = "The document could not be processed"

    def __init__(self, message: str | None = None) -> None:
        self.message = message or self.default_message
        super().__init__(self.message)


class UnsupportedFileTypeError(IngestionError):
    status_code = 415
    code = "unsupported_file_type"
    default_message = (
        "Unsupported file type. Allowed: PDF, DOCX, HTML, Markdown, TXT, CSV, PNG, JPEG, WebP"
    )


class FileTooLargeError(IngestionError):
    status_code = 413
    code = "file_too_large"
    default_message = "File exceeds the maximum upload size"


class ExtractionError(IngestionError):
    code = "extraction_failed"
    default_message = "The file appears to be corrupt or could not be read"


class EmptyDocumentError(IngestionError):
    code = "empty_document"
    default_message = "No extractable text was found in the document"


class LimitExceededError(IngestionError):
    code = "limit_exceeded"
    default_message = "The document exceeds a processing limit"


class IngestionTimeoutError(IngestionError):
    code = "processing_timeout"
    default_message = "Processing took too long; try a smaller document"


class OcrUnavailableError(IngestionError):
    status_code = 503
    code = "ocr_unavailable"
    default_message = "Text recognition (OCR) is temporarily unavailable; retry later"


class OcrLimitError(IngestionError):
    status_code = 429
    code = "ocr_limit_reached"
    default_message = "Daily OCR limit reached; try again tomorrow"
