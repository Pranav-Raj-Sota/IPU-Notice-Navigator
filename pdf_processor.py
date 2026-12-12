"""Download and extract text from official IPU PDFs without saving them."""

from __future__ import annotations

from dataclasses import dataclass
from http.client import InvalidURL
import os
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import Request, urlopen


ExtractionMethod = Literal["digital_text", "ocr"]
MAX_PDF_BYTES = 30 * 1024 * 1024
MIN_MEANINGFUL_CHARACTERS = 40
WINDOWS_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _configure_tesseract() -> None:
    """Point pytesseract at a known Windows installation when one exists."""
    try:
        import pytesseract
    except ImportError:
        return

    candidate = os.environ.get("TESSERACT_CMD") or WINDOWS_TESSERACT_PATH
    if os.path.isfile(candidate):
        pytesseract.pytesseract.tesseract_cmd = candidate


@dataclass(frozen=True)
class ProcessingResult:
    """Structured result for one PDF processing attempt."""

    pdf_url: str
    extracted_text: str
    extraction_method: ExtractionMethod | None
    page_count: int | None
    status: str
    error: str | None = None
    warning: str | None = None


def _meaningful_text(text: str) -> bool:
    return sum(character.isalnum() for character in text) >= MIN_MEANINGFUL_CHARACTERS


def _download_pdf(pdf_url: str, timeout: int) -> bytes:
    try:
        parts = urlsplit(pdf_url)
    except ValueError as error:
        raise ValueError(f"Malformed PDF URL: {error}") from error
    if parts.scheme.lower() != "https" or not parts.netloc:
        raise ValueError("PDF URL must be a valid HTTPS URL.")
    try:
        if not parts.hostname:
            raise ValueError("PDF URL must include a valid host.")
        # Accessing port also validates malformed port syntax.
        parts.port
    except ValueError as error:
        raise ValueError(f"Malformed PDF URL: {error}") from error

    # Quote URL components separately so path/query separators remain structural.
    encoded_url = urlunsplit((
        parts.scheme,
        parts.netloc,
        quote(parts.path, safe="/%:@!$&'()*+,;=-._~%"),
        quote(parts.query, safe="/?@!$&'()*+,;=:%-._~%"),
        parts.fragment,
    ))
    try:
        request = Request(encoded_url, headers={"User-Agent": "IPU-Notice-Navigator/0.1 (PDF text extraction)"})
    except (ValueError, InvalidURL) as error:
        raise ValueError(f"Malformed PDF URL: {error}") from error
    with urlopen(request, timeout=timeout) as response:
        final_url = urlsplit(response.geturl())
        if final_url.scheme.lower() != "https":
            raise ValueError("The PDF request redirected away from HTTPS.")
        if response.status < 200 or response.status >= 300:
            raise URLError(f"HTTP status {response.status}")
        data = response.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise ValueError(f"PDF exceeds the {MAX_PDF_BYTES // (1024 * 1024)} MB size limit.")
    return data


def _ocr_page(page: object, timeout: int = 30) -> str:
    """Render one PyMuPDF page and run Tesseract with basic image cleanup."""
    try:
        import pytesseract
        from PIL import Image, ImageOps
    except ImportError as error:
        raise RuntimeError("OCR is unavailable: install pytesseract and Pillow.") from error

    _configure_tesseract()

    try:
        pytesseract.get_tesseract_version()
    except Exception as error:
        raise RuntimeError("OCR is unavailable: the Tesseract executable could not be found or started.") from error

    try:
        import pymupdf

        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        image = ImageOps.autocontrast(ImageOps.grayscale(image))
        return pytesseract.image_to_string(image, timeout=timeout)
    except Exception as error:
        if error.__class__.__name__ == "RuntimeError" and "timeout" in str(error).lower():
            raise TimeoutError(f"OCR page timed out after {timeout} seconds") from error
        raise RuntimeError(f"Tesseract OCR could not process a page: {error}") from error


def _extract(data: bytes, pdf_url: str, ocr_timeout: int = 30, ocr_page_limit: int = 20) -> ProcessingResult:
    try:
        import pymupdf
    except ImportError:
        return ProcessingResult(pdf_url, "", None, None, "failed", "PyMuPDF is unavailable; install the project requirements.")

    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:
        return ProcessingResult(pdf_url, "", None, None, "failed", f"Malformed or unreadable PDF: {error}")

    with document:
        page_count = document.page_count
        if page_count == 0:
            return ProcessingResult(pdf_url, "", None, 0, "empty_document", "PDF contains no pages.")
        try:
            digital_text = "\n\n".join(page.get_text("text") for page in document).strip()
        except Exception as error:
            return ProcessingResult(pdf_url, "", None, page_count, "failed", f"Text extraction failed: {error}")

        if _meaningful_text(digital_text):
            return ProcessingResult(pdf_url, digital_text, "digital_text", page_count, "success")

        ocr_pages = min(page_count, max(0, ocr_page_limit))
        chunks: list[str] = []
        errors: list[str] = []
        for index in range(ocr_pages):
            try:
                chunks.append(_ocr_page(document[index], timeout=ocr_timeout))
            except Exception as error:
                errors.append(f"Page {index + 1}: {error}")
        ocr_text = "\n\n".join(chunks).strip()
        skipped_pages = page_count - ocr_pages
        warning_parts = ["Digital text was empty or too sparse for meaningful processing."]
        if skipped_pages:
            warning_parts.append(f"OCR skipped {skipped_pages} page(s) due to the page limit ({ocr_page_limit}).")
        warning = " ".join(warning_parts)
        error_text = "; ".join(errors) or None
        if errors and not _meaningful_text(ocr_text):
            status = "ocr_unavailable" if errors[0].startswith("Page 1: OCR is unavailable:") else "failed"
            return ProcessingResult(pdf_url, ocr_text or digital_text, "ocr" if ocr_text else None, page_count, status, error_text, warning)

        if _meaningful_text(ocr_text):
            return ProcessingResult(
                pdf_url, ocr_text, "ocr", page_count, "success",
                error=error_text,
                warning=warning + " Text was obtained with OCR.",
            )
        return ProcessingResult(
            pdf_url, ocr_text, "ocr", page_count, "empty_document",
            error=error_text,
            warning=warning + " Neither digital extraction nor OCR found meaningful text.",
        )


def process_pdf(pdf_url: str, timeout: int = 30, ocr_timeout: int = 30, ocr_page_limit: int = 20) -> ProcessingResult:
    """Fetch an HTTPS PDF and extract digital text or OCR it when needed."""
    try:
        data = _download_pdf(pdf_url, timeout)
        return _extract(data, pdf_url, ocr_timeout=ocr_timeout, ocr_page_limit=ocr_page_limit)
    except Exception as error:
        return ProcessingResult(pdf_url, "", None, None, "failed", f"PDF download failed: {error}")


def process_pdfs(pdf_urls: list[str], timeout: int = 30, ocr_timeout: int = 30, ocr_page_limit: int = 20) -> list[ProcessingResult]:
    """Process URLs in order while downloading each exact URL at most once."""
    cache: dict[str, ProcessingResult] = {}
    results: list[ProcessingResult] = []
    for pdf_url in pdf_urls:
        if pdf_url not in cache:
            try:
                cache[pdf_url] = process_pdf(pdf_url, timeout=timeout, ocr_timeout=ocr_timeout, ocr_page_limit=ocr_page_limit)
            except Exception as error:
                cache[pdf_url] = ProcessingResult(pdf_url, "", None, None, "failed", str(error))
        results.append(cache[pdf_url])
    return results
