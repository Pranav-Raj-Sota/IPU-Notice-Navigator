"""Offline tests for transactional PostgreSQL snapshot import semantics."""
import json
import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import notice_store
import postgres_storage
import sqlite_migration


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.rowcount = -1

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def executemany(self, _query, rows):
        self.rowcount = 0
        for values in rows:
            row = dict(zip(sqlite_migration.NOTICE_COLUMNS, values))
            if any(existing["id"] == row["id"] or
                   existing["normalized_pdf_url"] == row["normalized_pdf_url"]
                   for existing in self.connection.rows):
                continue
            self.connection.rows.append(row)
            self.rowcount += 1

    def execute(self, query, params=None):
        result = self.connection.execute(query, params)
        self.rowcount = getattr(result, "rowcount", -1)
        return result


class FakeResult:
    def __init__(self, rows=(), rowcount=-1):
        self.rows = rows
        self.rowcount = rowcount

    def fetchall(self):
        return [dict(row) for row in self.rows]

    def fetchone(self):
        return None if not self.rows else dict(self.rows[0])


class FakeConnection:
    def __init__(self, rows=()):
        self.rows = [dict(row) for row in rows]
        self._before = None
        self.statements = []

    def __enter__(self):
        self._before = [dict(row) for row in self.rows]
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        if exc_type is not None:
            self.rows = self._before
        return False

    def cursor(self):
        return FakeCursor(self)

    def execute(self, query, params=None):
        self.statements.append(query)
        normalized = " ".join(query.casefold().split())
        upper = normalized.upper()
        if upper.startswith("SELECT"):
            if "WHERE NORMALIZED_PDF_URL=%S" in upper:
                rows = [row for row in self.rows if row["normalized_pdf_url"] == params[0]]
            elif "WHERE CLASSIFICATION_STATUS='PENDING'" in upper:
                rows = [row for row in self.rows if row["classification_status"] == "pending"]
            else:
                rows = list(self.rows)
            if "ORDER BY ID" in upper:
                rows.sort(key=lambda row: row["id"])
            columns_part = normalized.split(" from ", 1)[0].removeprefix("select ")
            columns = [column.strip() for column in columns_part.split(",") if "(" not in column]
            if columns and all(column in row for row in rows for column in columns):
                rows = [{column: row[column] for column in columns} for row in rows]
            return FakeResult(rows)
        if upper.startswith("UPDATE"):
            if "SET EXTRACTED_TEXT=" in upper:
                url = params[-1]
                target = next((row for row in self.rows if row["normalized_pdf_url"] == url), None)
                if target is None or (target["extracted_text"] or "").strip():
                    return FakeResult(rowcount=0)
                for column, value in zip(("extracted_text", "extraction_method", "processing_status", "processing_error", "updated_at"), params[:-1]):
                    target[column] = value
                return FakeResult(rowcount=1)
            notice_id = params[-1] if params else None
            target = next((row for row in self.rows if row["id"] == notice_id), None)
            if target is None:
                return FakeResult(rowcount=0)
            if "SET PREDICTED_CATEGORY=" in upper:
                if target["classification_status"] != "pending":
                    return FakeResult(rowcount=0)
                for column, value in zip(("predicted_category", "audience_labels", "classification_confidence", "classification_status", "classification_source", "updated_at"), params[:-1]):
                    target[column] = value
                return FakeResult(rowcount=1)
            for column, value in zip(("institute_name", "department", "programme", "institute_scope"), params[:-1]):
                target[column] = value
            return FakeResult(rowcount=1)
        if upper.startswith("INSERT INTO PUBLIC.NOTICES"):
            columns = normalized.split("(", 1)[1].split(")", 1)[0].split(",")
            row = {column.strip(): value for column, value in zip(columns, params)}
            if any(existing["id"] == row.get("id") or
                   existing["normalized_pdf_url"] == row["normalized_pdf_url"] for existing in self.rows):
                return FakeResult(rowcount=0)
            row.update({"id": max((existing["id"] for existing in self.rows), default=0) + 1,
                        "institute_name": None, "department": None, "programme": None,
                        "institute_scope": "unknown", "predicted_category": None,
                        "audience_labels": "[]", "classification_confidence": None,
                        "classification_status": "pending", "classification_source": "unknown"})
            self.rows.append(row)
            return FakeResult(rowcount=1)
        return FakeResult()


class PostgresSnapshotImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent / "data")
        self.root = Path(self.temp.name)
        self.sqlite_path = self.root / "source.db"
        self.snapshot_path = self.root / "snapshot.json"
        notice_store.initialize_database(self.sqlite_path)
        with notice_store.database(self.sqlite_path) as db:
            db.executemany("""INSERT INTO notices
                (id, original_title, normalized_pdf_url, predicted_category, audience_labels,
                 classification_status, classification_source, extracted_text, processing_status,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", [
                    (3, "Human reviewed notice", "https://ipu/reviewed.pdf", "Academic Information",
                     '["Students"]', "classified", "human_reviewed_exact", "reviewed body", "success", "c", "u"),
                    (9, "Rule notice", "https://ipu/rule.pdf", "Events & Activities",
                     '["Faculty"]', "classified", "rule", "rule body", "success", "c", "u"),
                ])
        sqlite_migration.write_snapshot(self.sqlite_path, self.snapshot_path,
                                        expected_count=2, expected_reviewed_count=1)

    def tearDown(self):
        self.temp.cleanup()

    def test_import_preserves_ids_and_reviewed_values_and_is_retry_safe(self):
        source, _manifest = postgres_storage.load_snapshot(
            self.snapshot_path, expected_count=2, expected_reviewed_count=1)
        target = FakeConnection()
        with patch.object(postgres_storage, "_connection", return_value=target):
            first = postgres_storage.migrate_snapshot(self.snapshot_path, database_url="postgresql://not-a-real-secret",
                                                       expected_count=2, expected_reviewed_count=1)
            second = postgres_storage.migrate_snapshot(self.snapshot_path, database_url="postgresql://not-a-real-secret",
                                                        expected_count=2, expected_reviewed_count=1)
        self.assertEqual([row["id"] for row in target.rows], [3, 9])
        self.assertEqual(first["all_notice_rows_sha256"], second["all_notice_rows_sha256"])
        self.assertEqual(first["human_reviewed_exact_count"], 1)
        self.assertEqual(target.rows[0]["classification_source"], "human_reviewed_exact")
        self.assertEqual(target.rows[0]["predicted_category"], "Academic Information")
        self.assertEqual(sqlite_migration.verify_migrated_records(source, target.rows), first)

    def test_nonidentical_conflict_rolls_back_the_import(self):
        source, _manifest = postgres_storage.load_snapshot(
            self.snapshot_path, expected_count=2, expected_reviewed_count=1)
        conflicting = dict(source[0], original_title="Changed existing title")
        target = FakeConnection([conflicting])
        before = [dict(row) for row in target.rows]
        with patch.object(postgres_storage, "_connection", return_value=target):
            with self.assertRaisesRegex(ValueError, "all_notice_rows_sha256"):
                postgres_storage.migrate_snapshot(self.snapshot_path, database_url="postgresql://not-a-real-secret",
                                                  expected_count=2, expected_reviewed_count=1)
        self.assertEqual(target.rows, before)

    def test_snapshot_tampering_is_rejected_before_database_connection(self):
        payload = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        payload["notices"][0]["predicted_category"] = "Holidays & Vacations"
        self.snapshot_path.write_text(json.dumps(payload), encoding="utf-8")
        with patch.object(postgres_storage, "_connection") as connect:
            with self.assertRaisesRegex(ValueError, "manifest validation"):
                postgres_storage.migrate_snapshot(self.snapshot_path, expected_count=2, expected_reviewed_count=1)
        connect.assert_not_called()

    def test_database_url_must_come_from_environment_or_explicit_runtime_input(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, postgres_storage.DATABASE_URL_ENV):
                postgres_storage._connection()

    def test_schema_initialization_runs_local_idempotent_ddl(self):
        target = FakeConnection()
        with patch.object(postgres_storage, "_connection", return_value=target):
            postgres_storage.initialize_database(database_url="postgresql://not-a-real-secret")
        self.assertEqual(len(target.statements), 2)
        self.assertIn("CREATE TABLE IF NOT EXISTS public.notices", target.statements[0])

    def test_new_notice_import_is_idempotent_and_never_replaces_reviewed_title(self):
        csv_path = self.root / "notices.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["title", "publication_date", "pdf_url", "source_page_url", "source_section"])
            writer.writeheader()
            writer.writerow({"title": "New title", "publication_date": "12-12-2026",
                "pdf_url": "https://www.ipu.ac.in/new.pdf", "source_page_url": "https://www.ipu.ac.in/notices.php",
                "source_section": "Notices/Circulars"})
        target = FakeConnection()
        processed = notice_store.pdf_processor.ProcessingResult("https://www.ipu.ac.in/new.pdf", "digital text here", "digital_text", 1, "success")
        with patch.object(postgres_storage, "_connection", return_value=target), \
             patch.object(postgres_storage.pdf_processor, "process_pdfs", return_value=[processed]) as process:
            first = postgres_storage.import_csv(csv_path, database_url="postgresql://not-a-real-secret")
            second = postgres_storage.import_csv(csv_path, database_url="postgresql://not-a-real-secret")
        process.assert_called_once()
        self.assertEqual(first["imported"], 1)
        self.assertEqual(second["already_existed"], 1)
        self.assertEqual(len(target.rows), 1)

        target.rows[0].update({"original_title": "Reviewed title", "predicted_category": "Holidays & Vacations",
                               "audience_labels": '["Faculty"]', "classification_status": "classified",
                               "classification_source": "human_reviewed_exact"})
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["title", "publication_date", "pdf_url", "source_page_url", "source_section"])
            writer.writeheader()
            writer.writerow({"title": "Changed scrape title", "publication_date": "13-12-2026",
                "pdf_url": "https://www.ipu.ac.in/new.pdf", "source_page_url": "https://www.ipu.ac.in/notices.php",
                "source_section": "Notices/Circulars"})
        with patch.object(postgres_storage, "_connection", return_value=target), \
             patch.object(postgres_storage.pdf_processor, "process_pdfs") as process:
            postgres_storage.import_csv(csv_path, database_url="postgresql://not-a-real-secret")
        process.assert_not_called()
        self.assertEqual(target.rows[0]["original_title"], "Reviewed title")
        self.assertEqual(target.rows[0]["predicted_category"], "Holidays & Vacations")
        self.assertEqual(target.rows[0]["audience_labels"], '["Faculty"]')

    def test_classifier_only_updates_pending_rows(self):
        def notice_row(notice_id, status, source):
            row = {column: None for column in sqlite_migration.NOTICE_COLUMNS}
            row.update({"id": notice_id, "original_title": "New title", "extracted_text": "body",
                "normalized_pdf_url": f"https://ipu/{notice_id}.pdf", "classification_status": status,
                "classification_source": source, "audience_labels": '["Faculty"]',
                "predicted_category": "Holidays & Vacations", "institute_scope": "unknown"})
            return row

        class Classifier:
            def predict(self, _title, _body):
                return type("Prediction", (), {"category": "Academic Information", "audience_labels": ("Students",),
                    "confidence": 0.7, "review_required": False, "source": "rule"})()

            def extract_metadata(self, _title, _body):
                return type("Metadata", (), {"institute_name": None, "department": "Engineering",
                    "programme": "B.Tech", "institute_scope": "unknown"})()

        reviewed = notice_row(1, "classified", "human_reviewed_exact")
        pending = notice_row(2, "pending", "unknown")
        target = FakeConnection([reviewed, pending])
        with patch.object(postgres_storage, "_connection", return_value=target):
            counts = postgres_storage.classify_notices(database_url="postgresql://not-a-real-secret", classifier=Classifier())
        self.assertEqual(counts, {"classified": 1, "review": 0})
        self.assertEqual(target.rows[0]["classification_source"], "human_reviewed_exact")
        self.assertEqual(target.rows[0]["predicted_category"], "Holidays & Vacations")
        self.assertEqual(target.rows[1]["classification_status"], "classified")
        self.assertEqual(target.rows[1]["predicted_category"], "Academic Information")
        self.assertEqual(target.rows[1]["programme"], "B.Tech")


if __name__ == "__main__":
    unittest.main()
