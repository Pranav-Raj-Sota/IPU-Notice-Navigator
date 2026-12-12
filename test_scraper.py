import unittest
from datetime import date
from unittest.mock import patch

from scrape_notices import Notice, SOURCES, normalize_pdf_url, page_url, parse_notices, scrape_archive

HTML = """<table><tr><th>Title</th><th>Date</th></tr>
<tr><td><a href="/a.pdf">Recent notice</a></td><td>01-10-2026</td></tr>
<tr><td><a href="/old.pdf">Older notice</a></td><td>30-09-2026</td></tr></table>"""


class ScraperTests(unittest.TestCase):
    def test_parses_pdf_and_deduplicates_normalized_identifier(self):
        result = parse_notices(HTML, "https://www.ipu.ac.in/notices.php")
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].title, "Recent notice")
        self.assertEqual(result[0].pdf_url, "https://www.ipu.ac.in/a.pdf")
        self.assertEqual(normalize_pdf_url("HTTPS://IPU.AC.IN/a.pdf#x"), "https://ipu.ac.in/a.pdf")

    def test_page_url_and_sources_cover_three_official_sections(self):
        self.assertEqual(page_url(2, 100), "https://www.ipu.ac.in/notices.php?limit=100&page=2")
        self.assertEqual(len(SOURCES), 3)

    @patch("scrape_notices.fetch_html")
    def test_cutoff_pagination_and_duplicate_sections(self, fetch):
        # Each source has one populated page and an empty second page.
        fetch.side_effect = [HTML, "", HTML, "", HTML, ""]
        result = scrape_archive(date(2026, 10, 1))
        self.assertEqual(len(result.notices), 1)
        self.assertEqual(result.notices[0].title, "Recent notice")
        self.assertIn("Examination Notices", result.notices[0].source_section)
        self.assertEqual(result.pages_fetched, 6)

    @patch("scrape_notices.fetch_html")
    def test_partial_network_failure_keeps_prior_results(self, fetch):
        from urllib.error import URLError
        fetch.side_effect = [HTML, "", URLError("offline"), ""]
        result = scrape_archive(date(2026, 10, 1))
        self.assertEqual(len(result.notices), 1)
        self.assertTrue(result.errors)

    @patch("scrape_notices.fetch_html")
    def test_undated_official_notice_is_preserved_for_update_processing(self, fetch):
        html = '<table><tr><td><a href="/notice.pdf">Notice without listed date</a></td><td>New</td></tr></table>'
        fetch.side_effect = [html, "", ""]
        result = scrape_archive(date(2026, 12, 1), max_pages=1)
        self.assertEqual(len(result.notices), 1)
        self.assertEqual(result.notices[0].publication_date, "")


if __name__ == "__main__": unittest.main()
