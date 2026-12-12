"""Read-only integrity snapshot tests for the local-to-Postgres migration."""
import json
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import notice_store
import sqlite_migration


class SQLiteMigrationSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent / "data")
        self.root = Path(self.temp.name)
        self.db_path = self.root / "notices.db"
        notice_store.initialize_database(self.db_path)

    def tearDown(self):
        self.temp.cleanup()

    def insert(self, notice_id, url, title, *, source="rule", category="Academic Information"):
        with notice_store.database(self.db_path) as db:
            db.execute("""INSERT INTO notices
                (id, original_title, publication_date, pdf_url, normalized_pdf_url,
                 source_page_url, source_section, extracted_text, extraction_method,
                 processing_status, predicted_category, audience_labels,
                 classification_confidence, classification_status, classification_source,
                 institute_name, department, programme, institute_scope, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (notice_id, title, "12-12-2026", url, url, "https://www.ipu.ac.in/notices.php",
                 "Notices/Circulars", "real extracted content", "digital_text", "success",
                 category, '["Students"]', None, "classified", source,
                 None, "Engineering", "B.Tech", "unknown", "created", "updated"))

    def test_snapshot_preserves_all_fields_ids_and_reviewed_classification_manifest(self):
        self.insert(7, "https://www.ipu.ac.in/reviewed.pdf", "Reviewed notice", source="human_reviewed_exact")
        self.insert(12, "https://www.ipu.ac.in/rule.pdf", "Rule notice")
        before_size = self.db_path.stat().st_size
        rows = sqlite_migration.load_sqlite_rows(self.db_path)
        manifest = sqlite_migration.build_manifest(rows)
        self.assertEqual([row["id"] for row in rows], [7, 12])
        self.assertEqual(rows[0]["audience_labels"], '["Students"]')
        self.assertEqual(rows[0]["extracted_text"], "real extracted content")
        self.assertEqual(manifest["human_reviewed_exact_count"], 1)
        self.assertEqual(len(manifest["reviewed_classifications_sha256"]), 64)
        verified = sqlite_migration.verify_migrated_records(rows, rows)
        self.assertEqual(verified["all_notice_rows_sha256"], manifest["all_notice_rows_sha256"])
        corrupted = [dict(row) for row in rows]
        corrupted[0]["predicted_category"] = "Events & Activities"
        with self.assertRaisesRegex(ValueError, "all_notice_rows_sha256"):
            sqlite_migration.verify_migrated_records(rows, corrupted)
        self.assertEqual(self.db_path.stat().st_size, before_size)

    def test_export_requires_explicit_expected_invariants_and_is_atomic(self):
        self.insert(4, "https://www.ipu.ac.in/one.pdf", "Reviewed", source="human_reviewed_exact")
        out = self.root / "private" / "snapshot.json"
        with self.assertRaises(ValueError):
            sqlite_migration.write_snapshot(self.db_path, out, expected_count=575)
        self.assertFalse(out.exists())
        manifest = sqlite_migration.write_snapshot(self.db_path, out, expected_count=1, expected_reviewed_count=1)
        saved = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(saved["manifest"]["all_notice_rows_sha256"], manifest["all_notice_rows_sha256"])
        self.assertEqual(saved["notices"][0]["id"], 4)
        self.assertFalse(out.with_name(out.name + ".tmp").exists())

    def test_snapshot_rejects_missing_required_schema_columns(self):
        with closing(sqlite3.connect(self.db_path)) as db:
            db.execute("ALTER TABLE notices DROP COLUMN classification_source")
        with self.assertRaisesRegex(ValueError, "classification_source"):
            sqlite_migration.load_sqlite_rows(self.db_path)

    def test_postgres_schema_contains_every_sqlite_notice_column_and_unique_url(self):
        sql = (Path(__file__).parent / "supabase" / "migrations" / "202612120001_create_notices.sql").read_text(encoding="utf-8")
        declared = set(re.findall(r"^\s{4}([a-z_]+)\s+(?:BIGINT|TEXT|DOUBLE PRECISION)", sql, re.MULTILINE))
        self.assertEqual(declared, set(sqlite_migration.NOTICE_COLUMNS))
        self.assertRegex(sql, r"normalized_pdf_url\s+TEXT NOT NULL UNIQUE")
        finalizer = (Path(__file__).parent / "supabase" / "finalize_notice_import.sql").read_text(encoding="utf-8")
        self.assertIn("imported_count <> 575", finalizer)
        self.assertIn("reviewed_count <> 28", finalizer)

    def test_current_database_inventory_matches_migration_cutover_counts_read_only(self):
        rows = sqlite_migration.load_sqlite_rows(sqlite_migration.DEFAULT_DB)
        manifest = sqlite_migration.build_manifest(rows)
        self.assertEqual(manifest["notice_count"], 575)
        self.assertEqual(manifest["human_reviewed_exact_count"], 28)


if __name__ == "__main__":
    unittest.main()
