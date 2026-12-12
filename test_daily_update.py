"""Offline tests for idempotent scheduled notice updates."""
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import daily_update
import notice_store
from scrape_notices import Notice, ScrapeResult


class DailyUpdateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = self.root / "notices.db"
        self.log = self.root / "update.log"
        notice_store.initialize_database(self.db)

    def tearDown(self):
        self.temp.cleanup()

    def test_total_scrape_failure_retains_database_and_logs_failure(self):
        with notice_store.database(self.db) as db:
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, created_at, updated_at)
                VALUES (?, ?, ?, ?)""", ("Existing", "https://ipu/existing.pdf", "now", "now"))
        scraper = lambda since: ScrapeResult([], ["offline"], 0)
        result = daily_update.run_daily_update(db_path=self.db, log_path=self.log, today=date(2026, 12, 12), scraper=scraper)
        self.assertFalse(result["ok"])
        with notice_store.database(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM notices").fetchone()[0], 1)
        self.assertIn("database left unchanged", self.log.read_text(encoding="utf-8"))

    def test_unexpected_import_failure_is_logged_and_does_not_delete_existing_rows(self):
        with notice_store.database(self.db) as db:
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, created_at, updated_at)
                VALUES (?, ?, ?, ?)""", ("Existing", "https://ipu/existing-safe.pdf", "now", "now"))
        scraper = lambda since: ScrapeResult([], [], 1)
        with patch.object(notice_store, "import_csv", side_effect=OSError("disk unavailable")):
            result = daily_update.run_daily_update(db_path=self.db, log_path=self.log, scraper=scraper)
        self.assertFalse(result["ok"])
        self.assertIn("disk unavailable", self.log.read_text(encoding="utf-8"))
        with notice_store.database(self.db) as db:
            self.assertEqual(db.execute("SELECT original_title FROM notices").fetchone()[0], "Existing")

    def test_classification_failure_keeps_import_summary_and_logs_stage_and_traceback(self):
        notice = Notice("Imported before classification error", "12-12-2026", "https://www.ipu.ac.in/partial.pdf",
                        "https://www.ipu.ac.in/notices.php", "Notices/Circulars")
        scraper = lambda since: ScrapeResult([notice], [], 1)
        processed = notice_store.pdf_processor.ProcessingResult(notice.pdf_url, "text", "digital_text", 1, "success")
        with patch.object(notice_store.pdf_processor, "process_pdfs", return_value=[processed]), \
             patch.object(notice_store, "classify_notices", side_effect=RuntimeError("classifier unavailable")):
            result = daily_update.run_daily_update(db_path=self.db, log_path=self.log, scraper=scraper)
        self.assertFalse(result["ok"])
        self.assertEqual(result["import"]["imported"], 1)
        log = self.log.read_text(encoding="utf-8")
        self.assertIn("FAIL classification raised RuntimeError: classifier unavailable", log)
        self.assertIn("traceback frames:", log)

    def test_importer_summary_without_failed_counter_is_tolerated(self):
        scraper = lambda since: ScrapeResult([], [], 1)
        summary = {"imported": 0, "already_existed": 0}
        with patch.object(notice_store, "import_csv", return_value=summary):
            result = daily_update.run_daily_update(db_path=self.db, log_path=self.log, scraper=scraper)
        self.assertTrue(result["ok"])
        self.assertIs(result["import"], summary)

    def test_task_setup_script_schedules_the_standalone_python_module_daily(self):
        script = (Path(__file__).parent / "setup_daily_update_task.ps1").read_text(encoding="utf-8")
        self.assertIn("New-ScheduledTaskTrigger -Daily", script)
        self.assertIn('"-m daily_update"', script)

    def test_daily_update_creates_ignored_data_directory_in_fresh_checkout(self):
        checkout = self.root / "fresh-checkout"
        scraper = lambda since: ScrapeResult([], [], 1)
        with patch.object(daily_update, "ROOT", checkout):
            result = daily_update.run_daily_update(db_path=self.db, log_path=self.log, scraper=scraper)
        self.assertTrue(result["ok"])
        self.assertTrue((checkout / "data").is_dir())

    def test_pdf_download_failure_is_logged_and_new_record_is_retained(self):
        notice = Notice("PDF retry notice", "12-12-2026", "https://www.ipu.ac.in/fails.pdf",
                        "https://www.ipu.ac.in/notices.php", "Notices/Circulars")
        scraper = lambda since: ScrapeResult([notice], [], 1)
        failed_pdf = notice_store.pdf_processor.ProcessingResult(notice.pdf_url, "", None, None, "failed", "offline PDF")
        with patch.object(notice_store.pdf_processor, "process_pdfs", return_value=[failed_pdf]):
            result = daily_update.run_daily_update(db_path=self.db, log_path=self.log, scraper=scraper)
        self.assertFalse(result["ok"])
        self.assertEqual(result["import"]["failed"], 1)
        self.assertIn("offline PDF", self.log.read_text(encoding="utf-8"))
        with notice_store.database(self.db) as db:
            self.assertEqual(db.execute("SELECT original_title FROM notices").fetchone()[0], "PDF retry notice")

    def test_daily_update_imports_and_classifies_new_notice_once(self):
        notice = Notice("New academic notice", "12-12-2026", "https://www.ipu.ac.in/new.pdf",
                        "https://www.ipu.ac.in/notices.php", "Notices/Circulars")
        scraper = lambda since: ScrapeResult([notice], [], 3)
        processed = notice_store.pdf_processor.ProcessingResult(notice.pdf_url, "actual extracted text", "digital_text", 1, "success")
        with patch.object(notice_store.pdf_processor, "process_pdfs", return_value=[processed]) as process:
            first = daily_update.run_daily_update(db_path=self.db, log_path=self.log, today=date(2026, 12, 12), scraper=scraper)
            second = daily_update.run_daily_update(db_path=self.db, log_path=self.log, today=date(2026, 12, 13), scraper=scraper)
        self.assertTrue(first["ok"] and second["ok"])
        self.assertEqual(first["import"]["imported"], 1)
        self.assertEqual(second["import"]["already_existed"], 1)
        process.assert_called_once_with([notice_store.normalize_pdf_url(notice.pdf_url)], timeout=30, ocr_timeout=30, ocr_page_limit=20)
        with notice_store.database(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM notices").fetchone()[0], 1)
            row = db.execute("SELECT classification_status, predicted_category FROM notices").fetchone()
        self.assertIn(row["classification_status"], {"classified", "review"})
        self.assertTrue(row["predicted_category"])

    def test_explicit_postgres_mode_uses_remote_storage_functions_without_local_sqlite(self):
        scraper = lambda since: ScrapeResult([], [], 1)
        imported = {"rows": 0, "imported": 0, "already_existed": 0, "processed": 0,
                    "successfully_processed": 0, "skipped": 0, "failed": 0,
                    "duplicates": 0, "processed_unique_urls": 0}
        with patch.dict("os.environ", {"IPU_NOTICE_STORAGE": "postgres"}), \
             patch("postgres_storage.initialize_database") as initialize, \
             patch("postgres_storage.import_csv", return_value=imported) as import_rows, \
             patch("postgres_storage.classify_notices", return_value={"classified": 0, "review": 0}) as classify, \
             patch.object(notice_store, "initialize_database") as sqlite_initialize:
            result = daily_update.run_daily_update(db_path=self.db, log_path=self.log, scraper=scraper)
        self.assertTrue(result["ok"])
        initialize.assert_called_once_with()
        import_rows.assert_called_once()
        classify.assert_called_once_with()
        sqlite_initialize.assert_not_called()

    def test_postgres_connection_exception_details_are_not_logged_or_returned(self):
        scraper = lambda since: ScrapeResult([], [], 1)
        credential_like_value = "postgresql://user:secret-password@example.invalid/db"
        with patch.dict("os.environ", {"IPU_NOTICE_STORAGE": "postgres"}), \
             patch("postgres_storage.initialize_database", side_effect=RuntimeError(credential_like_value)):
            result = daily_update.run_daily_update(db_path=self.db, log_path=self.log, scraper=scraper)
        self.assertFalse(result["ok"])
        self.assertNotIn("secret-password", self.log.read_text(encoding="utf-8"))
        self.assertNotIn("secret-password", str(result))


if __name__ == "__main__":
    unittest.main()
