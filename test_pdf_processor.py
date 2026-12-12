"""Offline tests for PDF text extraction."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import pymupdf
except ImportError:
    pymupdf = None

import pdf_processor


@unittest.skipIf(pymupdf is None, "PyMuPDF is required to create synthetic PDF fixtures")
class PDFProcessorTests(unittest.TestCase):
    url = "https://www.ipu.ac.in/sample.pdf"

    @staticmethod
    def pdf_bytes(text=None):
        document = pymupdf.open()
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
        payload = document.tobytes()
        document.close()
        return payload

    def test_extracts_digital_text(self):
        content = "Official notice about semester examination schedule and published dates for enrolled students."
        result = pdf_processor._extract(self.pdf_bytes(content), self.url)
        self.assertEqual(result.extraction_method, "digital_text")
        self.assertEqual(result.page_count, 1)
        self.assertEqual(result.status, "success")
        self.assertIn(content, result.extracted_text)
        self.assertEqual(result.pdf_url, self.url)

    def test_empty_pdf_reports_missing_ocr_dependencies(self):
        with patch.object(pdf_processor, "_ocr_page", side_effect=RuntimeError(
            "OCR is unavailable: install pytesseract and Pillow."
        )):
            result = pdf_processor._extract(self.pdf_bytes(), self.url)
        self.assertEqual(result.status, "ocr_unavailable")
        self.assertEqual(result.page_count, 1)
        self.assertIsNone(result.extraction_method)
        self.assertIn("unavailable", result.error)

    def test_ocr_timeout_is_recorded_and_next_page_is_attempted(self):
        document = pymupdf.open()
        document.new_page()
        document.new_page()
        payload = document.tobytes()
        document.close()
        with patch.object(pdf_processor, "_ocr_page", side_effect=[TimeoutError("OCR page timed out"), "useful text " * 10]) as ocr:
            result = pdf_processor._extract(payload, self.url, ocr_timeout=7)
        self.assertEqual(result.status, "success")
        self.assertIn("Page 1: OCR page timed out", result.error)
        self.assertEqual(ocr.call_count, 2)

    def test_ocr_page_limit_reports_skipped_pages(self):
        document = pymupdf.open()
        for _ in range(3):
            document.new_page()
        payload = document.tobytes()
        document.close()
        with patch.object(pdf_processor, "_ocr_page", return_value="tiny") as ocr:
            result = pdf_processor._extract(payload, self.url, ocr_page_limit=1)
        self.assertEqual(ocr.call_count, 1)
        self.assertIn("OCR skipped 2 page(s)", result.warning)

    def test_malformed_pdf_is_reported(self):
        result = pdf_processor._extract(b"not a PDF", self.url)
        self.assertEqual(result.status, "failed")
        self.assertIn("Malformed", result.error)

    def test_rejects_non_https_url_without_network_access(self):
        result = pdf_processor.process_pdf("http://www.ipu.ac.in/sample.pdf")
        self.assertEqual(result.status, "failed")
        self.assertIn("HTTPS", result.error)


class URLCacheTests(unittest.TestCase):
    def test_download_encodes_spaces_and_parentheses_without_encoding_separators(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.geturl.return_value = "https://www.ipu.ac.in/Pubinfo2026/nt051126158p%20(3).pdf?download=1&lang=en"
        response.status = 200
        response.read.return_value = b"pdf bytes"
        url = "https://www.ipu.ac.in/Pubinfo2026/nt051126158p (3).pdf?download=1&lang=en"
        with patch.object(pdf_processor, "urlopen", return_value=response) as open_url:
            result = pdf_processor._download_pdf(url, 30)
        self.assertEqual(result, b"pdf bytes")
        self.assertEqual(
            open_url.call_args.args[0].full_url,
            "https://www.ipu.ac.in/Pubinfo2026/nt051126158p%20(3).pdf?download=1&lang=en",
        )

    def test_malformed_url_is_a_result_and_batch_continues(self):
        malformed = "not a URL"
        valid = "https://www.ipu.ac.in/good.pdf"
        response = MagicMock()
        response.__enter__.return_value = response
        response.geturl.return_value = valid
        response.status = 200
        response.read.return_value = b"pdf"
        with patch.object(pdf_processor, "urlopen", return_value=response) as open_url, \
             patch.object(pdf_processor, "_extract", return_value=pdf_processor.ProcessingResult(
                 valid, "text", "digital_text", 1, "success")):
            results = pdf_processor.process_pdfs([malformed, valid])
        self.assertEqual(results[0].status, "failed")
        self.assertIn("valid HTTPS URL", results[0].error)
        self.assertEqual(results[1].status, "success")
        open_url.assert_called_once()

    def test_same_url_is_processed_once_per_batch(self):
        result = pdf_processor.ProcessingResult(
            "https://www.ipu.ac.in/sample.pdf", "text", "digital_text", 1, "success"
        )
        with patch.object(pdf_processor, "process_pdf", return_value=result) as process:
            results = pdf_processor.process_pdfs([result.pdf_url, result.pdf_url])
        process.assert_called_once_with(result.pdf_url, timeout=30, ocr_timeout=30, ocr_page_limit=20)
        self.assertEqual(results, [result, result])

    def test_download_failure_is_returned_as_structured_result(self):
        with patch.object(pdf_processor, "_download_pdf", side_effect=OSError("connection refused")):
            result = pdf_processor.process_pdf("https://www.ipu.ac.in/sample.pdf")
        self.assertEqual(result.status, "failed")
        self.assertIn("connection refused", result.error)


class TesseractDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.pytesseract = SimpleNamespace(
            pytesseract=SimpleNamespace(tesseract_cmd="tesseract")
        )
        self.modules_patch = patch.dict("sys.modules", {"pytesseract": self.pytesseract})
        self.modules_patch.start()

    def tearDown(self):
        self.modules_patch.stop()

    def test_uses_environment_executable_when_it_exists(self):
        with patch.dict("os.environ", {"TESSERACT_CMD": r"D:\OCR\tesseract.exe"}), \
             patch("pdf_processor.os.path.isfile", return_value=True):
            pdf_processor._configure_tesseract()
        self.assertEqual(self.pytesseract.pytesseract.tesseract_cmd, r"D:\OCR\tesseract.exe")

    def test_uses_standard_windows_executable_when_it_exists(self):
        with patch.dict("os.environ", {}, clear=True), \
             patch("pdf_processor.os.path.isfile", return_value=True) as isfile:
            pdf_processor._configure_tesseract()
        isfile.assert_called_once_with(pdf_processor.WINDOWS_TESSERACT_PATH)
        self.assertEqual(self.pytesseract.pytesseract.tesseract_cmd, pdf_processor.WINDOWS_TESSERACT_PATH)

    def test_leaves_path_lookup_unchanged_when_no_known_executable_exists(self):
        original = self.pytesseract.pytesseract.tesseract_cmd
        with patch.dict("os.environ", {}, clear=True), \
             patch("pdf_processor.os.path.isfile", return_value=False):
            pdf_processor._configure_tesseract()
        self.assertEqual(self.pytesseract.pytesseract.tesseract_cmd, original)


if __name__ == "__main__":
    unittest.main()
