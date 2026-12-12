"""Offline tests for SQLite import and classification."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import notice_store
from notice_classifier import CATEGORIES, FALLBACK, NoticeClassifier, normalize_title


class NoticeStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db_path = self.root / "notices.db"
        self.csv_path = self.root / "notices.csv"
        notice_store.initialize_database(self.db_path)

    def tearDown(self):
        self.temp.cleanup()

    def write_csv(self, rows):
        fields = ["title", "publication_date", "pdf_url", "source_page_url", "source_section"]
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_database_schema_and_insert_preserve_source_values(self):
        url = "https://www.ipu.ac.in/a.pdf"
        self.write_csv([{"title": "Original title", "publication_date": "", "pdf_url": url,
                         "source_page_url": "https://www.ipu.ac.in/notices.php", "source_section": "Notices/Circulars"}])
        result = notice_store.pdf_processor.ProcessingResult(url, "actual text", "digital_text", 1, "success")
        with patch.object(notice_store.pdf_processor, "process_pdfs", return_value=[result]):
            summary = notice_store.import_csv(self.csv_path, self.db_path)
        with notice_store.database(self.db_path) as db:
            row = db.execute("SELECT * FROM notices").fetchone()
        self.assertEqual(summary["imported"], 1)
        self.assertEqual(row["original_title"], "Original title")
        self.assertEqual(row["publication_date"], "")
        self.assertEqual(row["pdf_url"], url)
        self.assertEqual(row["extracted_text"], "actual text")
        self.assertEqual(row["extraction_method"], "digital_text")
        self.assertEqual(row["processing_status"], "success")
        self.assertTrue(row["created_at"] and row["updated_at"])

    def test_legacy_schema_gets_unknown_classification_source(self):
        with notice_store.database(self.db_path) as db:
            db.execute("ALTER TABLE notices DROP COLUMN classification_source")
        notice_store.initialize_database(self.db_path)
        with notice_store.database(self.db_path) as db:
            column_names = {row[1] for row in db.execute("PRAGMA table_info(notices)")}
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, created_at, updated_at)
                VALUES (?, ?, ?, ?)""", ("Existing row", "https://ipu/legacy.pdf", "now", "now"))
            source = db.execute("SELECT classification_source FROM notices").fetchone()[0]
        self.assertIn("classification_source", column_names)
        self.assertEqual(source, "unknown")

    def test_metadata_migration_preserves_existing_classification_values(self):
        with notice_store.database(self.db_path) as db:
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, predicted_category,
                audience_labels, classification_confidence, classification_status,
                classification_source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("Reviewed title", "https://ipu/migration.pdf", "Academic Information",
                 '["Students"]', None, "classified", "human_reviewed_exact", "now", "now"))
            for column in ("institute_name", "department", "programme", "institute_scope"):
                db.execute(f"ALTER TABLE notices DROP COLUMN {column}")
        notice_store.initialize_database(self.db_path)
        with notice_store.database(self.db_path) as db:
            row = db.execute("SELECT * FROM notices").fetchone()
            names = {item[1] for item in db.execute("PRAGMA table_info(notices)")}
        self.assertTrue({"institute_name", "department", "programme", "institute_scope"} <= names)
        self.assertEqual(row["predicted_category"], "Academic Information")
        self.assertEqual(row["audience_labels"], '["Students"]')
        self.assertIsNone(row["classification_confidence"])
        self.assertEqual(row["classification_status"], "classified")
        self.assertEqual(row["classification_source"], "human_reviewed_exact")
        self.assertIsNone(row["institute_name"])
        self.assertIsNone(row["department"])
        self.assertIsNone(row["programme"])
        self.assertEqual(row["institute_scope"], "unknown")

    def test_duplicate_normalized_url_and_batch_cache(self):
        url1, url2 = "https://WWW.IPU.AC.IN/a.pdf#one", "https://www.ipu.ac.in/a.pdf#two"
        self.write_csv([{"title": "First", "pdf_url": url1}, {"title": "Second", "pdf_url": url2}])
        result = notice_store.pdf_processor.ProcessingResult(url1, "same", "digital_text", 1, "success")
        with patch.object(notice_store.pdf_processor, "process_pdfs", return_value=[result]) as batch:
            summary = notice_store.import_csv(self.csv_path, self.db_path)
        self.assertEqual(batch.call_args.args[0], [notice_store.normalize_pdf_url(url1)])
        self.assertEqual(summary["imported"], 1)
        self.assertEqual(summary["duplicates"], 1)
        with notice_store.database(self.db_path) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM notices").fetchone()[0], 1)

    def test_reimport_does_not_reprocess_or_overwrite_reviewed_record(self):
        url = "https://www.ipu.ac.in/already.pdf"
        with notice_store.database(self.db_path) as db:
            db.execute("""INSERT INTO notices (original_title, publication_date, pdf_url, normalized_pdf_url,
                extracted_text, processing_status, predicted_category, audience_labels, classification_status, classification_source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", ("Reviewed original", "01-10-2026", url, url,
                "previous extraction", "success",
                "Academic Information", '["Students"]', "classified", "human_reviewed_exact", "now", "now"))
        self.write_csv([{"title": "Changed scraped title", "publication_date": "02-10-2026", "pdf_url": url}])
        with patch.object(notice_store.pdf_processor, "process_pdfs") as processor:
            summary = notice_store.import_csv(self.csv_path, self.db_path)
        processor.assert_not_called()
        self.assertEqual(summary["already_existed"], 1)
        with notice_store.database(self.db_path) as db:
            row = db.execute("SELECT original_title, predicted_category, audience_labels, classification_source FROM notices").fetchone()
        self.assertEqual(tuple(row), ("Reviewed original", "Academic Information", '["Students"]', "human_reviewed_exact"))

    def test_missing_pdf_url_is_preserved_without_network(self):
        self.write_csv([{"title": "Title", "publication_date": "", "pdf_url": ""}])
        with patch.object(notice_store.pdf_processor, "process_pdfs") as batch:
            summary = notice_store.import_csv(self.csv_path, self.db_path)
        batch.assert_not_called()
        self.assertEqual(summary["imported"], 1)
        with notice_store.database(self.db_path) as db:
            row = db.execute("SELECT pdf_url, processing_status FROM notices").fetchone()
        self.assertEqual(tuple(row), ("", "no_pdf_url"))

    def test_failed_pdf_does_not_stop_later_notice_and_progress_flushes(self):
        bad_url, good_url = "https://ipu/bad.pdf", "https://ipu/good.pdf"
        self.write_csv([{"title": "Bad PDF", "pdf_url": bad_url}, {"title": "Good PDF", "pdf_url": good_url}])
        good = notice_store.pdf_processor.ProcessingResult(good_url, "real text", "digital_text", 1, "success")
        failed = notice_store.pdf_processor.ProcessingResult(bad_url, "", None, None, "failed", "bad pdf")
        with patch.object(notice_store.pdf_processor, "process_pdfs", side_effect=[[failed], [good]]), patch("builtins.print") as output:
            summary = notice_store.import_csv(self.csv_path, self.db_path)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["successfully_processed"], 1)
        self.assertEqual(summary["imported"], 2)
        self.assertTrue(all(call.kwargs.get("flush") for call in output.call_args_list))

    def test_successful_existing_text_skips_reprocessing_and_preserves_review(self):
        url = "https://ipu/reviewed.pdf"
        with notice_store.database(self.db_path) as db:
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, extracted_text, processing_status,
                predicted_category, audience_labels, classification_status, classification_source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("Reviewed", url, "previous extraction", "success", "Academic Information", '["Students"]',
                 "classified", "human_reviewed_exact", "now", "now"))
        self.write_csv([{"title": "Changed title", "pdf_url": url}])
        with patch.object(notice_store.pdf_processor, "process_pdfs") as processor:
            summary = notice_store.import_csv(self.csv_path, self.db_path)
        processor.assert_not_called()
        self.assertEqual(summary["already_existed"], 1)
        self.assertEqual(summary["skipped"], 1)
        with notice_store.database(self.db_path) as db:
            row = db.execute("SELECT original_title, extracted_text, predicted_category, audience_labels FROM notices").fetchone()
        self.assertEqual(tuple(row), ("Reviewed", "previous extraction", "Academic Information", '["Students"]'))

    def test_classification_persists_predictions_and_review_status(self):
        classifier = NoticeClassifier()
        with notice_store.database(self.db_path) as db:
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, created_at, updated_at)
                VALUES (?, ?, ?, ?)""", ("Schedule of entrance examination", "https://ipu/a.pdf", "now", "now"))
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, created_at, updated_at)
                VALUES (?, ?, ?, ?)""", ("", "https://ipu/b.pdf", "now", "now"))
        counts = notice_store.classify_notices(self.db_path, classifier)
        self.assertEqual(counts["classified"] + counts["review"], 2)
        with notice_store.database(self.db_path) as db:
            rows = db.execute("SELECT predicted_category, audience_labels, classification_confidence, classification_status FROM notices ORDER BY id").fetchall()
        self.assertIn(rows[0]["predicted_category"], (*CATEGORIES, FALLBACK))
        self.assertIsInstance(json.loads(rows[0]["audience_labels"]), list)
        self.assertGreaterEqual(rows[0]["classification_confidence"], 0)
        self.assertEqual(rows[1]["predicted_category"], FALLBACK)
        self.assertEqual(rows[1]["classification_status"], "review")

    def test_classification_persists_reviewed_source_without_ml_confidence(self):
        title = "Oral Examination/Evaluation of Ph.D. thesis"
        with notice_store.database(self.db_path) as db:
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, created_at, updated_at)
                VALUES (?, ?, ?, ?)""", (title, "https://ipu/reviewed.pdf", "now", "now"))
        notice_store.classify_notices(self.db_path, NoticeClassifier())
        with notice_store.database(self.db_path) as db:
            row = db.execute("""SELECT predicted_category, audience_labels, classification_confidence,
                classification_status, classification_source FROM notices""").fetchone()
        self.assertEqual(row["predicted_category"], "Examinations & Datesheets")
        self.assertEqual(json.loads(row["audience_labels"]), ["Both"])
        self.assertIsNone(row["classification_confidence"])
        self.assertEqual(row["classification_status"], "classified")
        self.assertEqual(row["classification_source"], "human_reviewed_exact")

    def test_classify_only_updates_pending_rows_and_keeps_existing_reviewed_values(self):
        with notice_store.database(self.db_path) as db:
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, predicted_category,
                audience_labels, classification_status, classification_source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                ("Reviewed unchanged", "https://ipu/reviewed-immutable.pdf", "Holidays & Vacations",
                 '["Faculty"]', "classified", "human_reviewed_exact", "now", "now"))
            db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, classification_status,
                created_at, updated_at) VALUES (?, ?, 'pending', ?, ?)""",
                ("New unseen notice", "https://ipu/new-pending.pdf", "now", "now"))
        counts = notice_store.classify_notices(self.db_path)
        self.assertEqual(sum(counts.values()), 1)
        with notice_store.database(self.db_path) as db:
            reviewed = db.execute("SELECT predicted_category, audience_labels, classification_source FROM notices WHERE normalized_pdf_url=?",
                                  ("https://ipu/reviewed-immutable.pdf",)).fetchone()
        self.assertEqual(tuple(reviewed), ("Holidays & Vacations", '["Faculty"]', "human_reviewed_exact"))

    def test_classification_persists_metadata_separately_for_reviewed_notice(self):
        title = "Submission of Required Documents for Admission to Ph.D Programme(Law) winter session 2026-27 in USLLS, GGSIPU & VIPS"
        with notice_store.database(self.db_path) as db:
            db.execute("""INSERT INTO notices (original_title, extracted_text, normalized_pdf_url,
                created_at, updated_at) VALUES (?, ?, ?, ?, ?)""",
                (title, "Department of Law", "https://ipu/metadata.pdf", "now", "now"))
        notice_store.classify_notices(self.db_path, NoticeClassifier())
        with notice_store.database(self.db_path) as db:
            row = db.execute("""SELECT predicted_category, audience_labels, classification_source,
                institute_name, department, programme, institute_scope FROM notices""").fetchone()
        self.assertEqual(row["predicted_category"], "Academic Information")
        self.assertEqual(json.loads(row["audience_labels"]), ["Students", "Administration"])
        self.assertEqual(row["classification_source"], "human_reviewed_exact")
        self.assertIsNone(row["institute_name"])
        self.assertEqual(row["department"], "Law")
        self.assertEqual(row["programme"], "Ph.D. Programme (Law)")
        self.assertEqual(row["institute_scope"], "unknown")


class ClassifierTests(unittest.TestCase):
    def test_categories_and_fallback_behavior(self):
        classifier = NoticeClassifier()
        self.assertEqual(classifier.predict("", "").category, FALLBACK)
        self.assertTrue(classifier.predict("", "").review_required)
        self.assertEqual(len(classifier.category_model.classes_), 6)
        self.assertEqual(set(classifier.audience_binarizer.classes_), {"Students", "Faculty", "Both", "Administration"})

    def test_category_and_audience_models_receive_only_the_title(self):
        classifier = NoticeClassifier()
        title = "Schedule of entrance examination"
        noisy_pdf_body = "OCR noise " * 10000
        with patch.object(
            classifier.category_model,
            "predict_proba",
            return_value=np.array([[0.70, 0.10, 0.05, 0.05, 0.05, 0.05]]),
        ) as category_predict, patch.object(
            classifier.audience_model,
            "predict_proba",
            return_value=np.array([[0.8, 0.1, 0.1, 0.1]]),
        ) as audience_predict:
            classifier.predict(title, noisy_pdf_body)

        category_predict.assert_called_once_with([title])
        audience_predict.assert_called_once_with([title])

    def test_pdf_body_alone_does_not_replace_an_empty_title(self):
        classifier = NoticeClassifier()
        prediction = classifier.predict("", "This body describes an entrance examination schedule.")
        self.assertEqual(prediction.category, FALLBACK)
        self.assertEqual(prediction.audience_labels, ())
        self.assertEqual(prediction.confidence, 0.0)
        self.assertTrue(prediction.review_required)

    def test_exact_reviewed_title_uses_reviewed_category_and_audience(self):
        classifier = NoticeClassifier()
        self.assertEqual(len(classifier.reviewed_examples), 25)
        prediction = classifier.predict("Oral Examination/Evaluation of Ph.D. thesis")
        self.assertEqual(prediction.category, "Examinations & Datesheets")
        self.assertEqual(prediction.audience_labels, ("Both",))
        self.assertIsNone(prediction.confidence)
        self.assertFalse(prediction.review_required)
        self.assertEqual(prediction.source, "human_reviewed_exact")

    def test_exact_title_lookup_ignores_case_and_whitespace_differences(self):
        prediction = NoticeClassifier().predict("  ORAL   Examination/Evaluation\n of Ph.D. thesis  ")
        self.assertEqual(prediction.category, "Examinations & Datesheets")
        self.assertEqual(prediction.audience_labels, ("Both",))
        self.assertIsNone(prediction.confidence)
        self.assertEqual(prediction.source, "human_reviewed_exact")

    def test_unseen_title_uses_existing_ml_path(self):
        classifier = NoticeClassifier()
        with patch.object(
            classifier.category_model,
            "predict_proba",
            return_value=np.array([[0.70, 0.10, 0.05, 0.05, 0.05, 0.05]]),
        ) as category_predict, patch.object(
            classifier.audience_model,
            "predict_proba",
            return_value=np.array([[0.8, 0.1, 0.1, 0.1]]),
        ) as audience_predict:
            prediction = classifier.predict("An unseen notice title")
        category_predict.assert_called_once_with(["An unseen notice title"])
        audience_predict.assert_called_once_with(["An unseen notice title"])
        self.assertEqual(prediction.source, "ml")
        self.assertEqual(prediction.confidence, 0.70)

    def test_title_with_nontrivial_difference_uses_existing_ml_path(self):
        classifier = NoticeClassifier()
        changed_title = "Oral Examination/Evaluation of Ph.D. thesis - revised"
        with patch.object(
            classifier.category_model,
            "predict_proba",
            return_value=np.array([[0.70, 0.10, 0.05, 0.05, 0.05, 0.05]]),
        ) as category_predict, patch.object(
            classifier.audience_model,
            "predict_proba",
            return_value=np.array([[0.8, 0.1, 0.1, 0.1]]),
        ):
            prediction = classifier.predict(changed_title)
        category_predict.assert_called_once_with([changed_title])
        self.assertEqual(prediction.source, "ml")
        self.assertEqual(prediction.confidence, 0.70)

    def test_metadata_extracts_explicit_verified_programme_and_department(self):
        metadata = NoticeClassifier.extract_metadata(
            "Submission of Required Documents for Admission to Ph.D Programme(Law)",
            "Department of Law",
        )
        self.assertEqual(metadata.programme, "Ph.D. Programme (Law)")
        self.assertEqual(metadata.department, "Law")
        self.assertIsNone(metadata.institute_name)
        self.assertEqual(metadata.institute_scope, "unknown")

    def test_metadata_leaves_unknown_values_unassigned(self):
        metadata = NoticeClassifier.extract_metadata("A notice with no institute or programme")
        self.assertIsNone(metadata.institute_name)
        self.assertIsNone(metadata.department)
        self.assertIsNone(metadata.programme)
        self.assertEqual(metadata.institute_scope, "unknown")

    def test_metadata_marks_university_wide_only_when_explicit(self):
        explicit = NoticeClassifier.extract_metadata("Notice applicable university-wide")
        absent = NoticeClassifier.extract_metadata("Notice with no institute mentioned")
        self.assertEqual(explicit.institute_scope, "university_wide")
        self.assertEqual(absent.institute_scope, "unknown")

    def test_metadata_extraction_does_not_change_the_25_reviewed_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "notices.db"
            notice_store.initialize_database(db_path)
            self._assert_reviewed_labels_unchanged(db_path)

    def _assert_reviewed_labels_unchanged(self, db_path):
        classifier = NoticeClassifier()
        with (Path(__file__).resolve().parent / "data" / "notice_review.csv").open(
            encoding="utf-8-sig", newline="") as handle:
            review_rows = list(csv.DictReader(handle))
        with notice_store.database(db_path) as db:
            for index, (normalized, (category, audiences)) in enumerate(classifier.reviewed_examples.items()):
                title = next(row["Original notice title"] for row in review_rows
                             if normalize_title(row["Original notice title"]) == normalized)
                db.execute("""INSERT INTO notices (original_title, normalized_pdf_url, predicted_category,
                    audience_labels, classification_confidence, classification_status, classification_source,
                    created_at, updated_at) VALUES (?, ?, ?, ?, NULL, 'classified', 'human_reviewed_exact', 'now', 'now')""",
                    (title, f"https://ipu/review-{index}.pdf", category, json.dumps(audiences)))
        with notice_store.database(db_path) as db:
            original = [tuple(row) for row in db.execute(
                "SELECT original_title, predicted_category, audience_labels, classification_confidence, classification_status, classification_source FROM notices ORDER BY id")]
        notice_store.classify_notices(db_path, classifier)
        with notice_store.database(db_path) as db:
            after = [tuple(row) for row in db.execute(
                "SELECT original_title, predicted_category, audience_labels, classification_confidence, classification_status, classification_source FROM notices ORDER BY id")]
        self.assertEqual(len(after), 25)
        self.assertEqual(after, original)


if __name__ == "__main__":
    unittest.main()
