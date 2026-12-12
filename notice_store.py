"""SQLite persistence and CSV/PDF import for IPU notices."""
from __future__ import annotations

import csv
from contextlib import contextmanager
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pdf_processor
from notice_classifier import NoticeClassifier

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "notices.db"
DEFAULT_CSV = ROOT / "data" / "notices.csv"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_pdf_url(url: str) -> str:
    """Normalize host/scheme and fragment while preserving path and query."""
    value = (url or "").strip()
    try:
        parts = urlsplit(value)
        if not parts.scheme or not parts.netloc:
            return value
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, ""))
    except ValueError:
        return value


def connect(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def database(db_path: Path = DEFAULT_DB):
    connection = connect(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(db_path: Path = DEFAULT_DB) -> None:
    with database(db_path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS notices (
            id INTEGER PRIMARY KEY,
            original_title TEXT NOT NULL,
            publication_date TEXT NOT NULL DEFAULT '',
            pdf_url TEXT NOT NULL DEFAULT '',
            normalized_pdf_url TEXT NOT NULL UNIQUE,
            source_page_url TEXT NOT NULL DEFAULT '',
            source_section TEXT NOT NULL DEFAULT '',
            extracted_text TEXT NOT NULL DEFAULT '',
            extraction_method TEXT,
            processing_status TEXT NOT NULL DEFAULT 'pending',
            processing_error TEXT,
            predicted_category TEXT,
            audience_labels TEXT NOT NULL DEFAULT '[]',
            classification_confidence REAL,
            classification_status TEXT NOT NULL DEFAULT 'pending',
            classification_source TEXT NOT NULL DEFAULT 'unknown',
            institute_name TEXT,
            department TEXT,
            programme TEXT,
            institute_scope TEXT NOT NULL DEFAULT 'unknown',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""")
        columns = {row[1] for row in db.execute("PRAGMA table_info(notices)")}
        if "classification_source" not in columns:
            db.execute("ALTER TABLE notices ADD COLUMN classification_source TEXT NOT NULL DEFAULT 'unknown'")
        # Additive migration: leave existing classifications and source fields untouched.
        if "institute_name" not in columns:
            db.execute("ALTER TABLE notices ADD COLUMN institute_name TEXT")
        if "department" not in columns:
            db.execute("ALTER TABLE notices ADD COLUMN department TEXT")
        if "programme" not in columns:
            db.execute("ALTER TABLE notices ADD COLUMN programme TEXT")
        if "institute_scope" not in columns:
            db.execute("ALTER TABLE notices ADD COLUMN institute_scope TEXT NOT NULL DEFAULT 'unknown'")
        db.execute("CREATE INDEX IF NOT EXISTS idx_notices_status ON notices(processing_status)")


def import_csv(csv_path: Path = DEFAULT_CSV, db_path: Path = DEFAULT_DB, timeout: int = 30,
               ocr_timeout: int = 30, ocr_page_limit: int = 20) -> dict[str, int]:
    """Import CSV rows incrementally, committing each distinct notice URL."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    valid_rows = rows
    summary = {"rows": len(valid_rows), "imported": 0, "already_existed": 0,
               "processed": 0, "successfully_processed": 0, "skipped": 0, "failed": 0,
               "duplicates": 0, "processed_unique_urls": 0}
    total = len(valid_rows)
    seen: set[str] = set()
    for index, row in enumerate(valid_rows, 1):
            original_url = row["pdf_url"].strip()
            normalized = normalize_pdf_url(original_url)
            title = row.get("title", "")
            print(f"Processing PDF {index}/{total}: {title or original_url or '(no title or URL)'}", flush=True)
            if original_url and normalized in seen:
                summary["duplicates"] += 1
                continue
            if original_url:
                seen.add(normalized)
                with database(db_path) as db:
                    existing = db.execute("SELECT extracted_text, processing_status FROM notices WHERE normalized_pdf_url=?", (normalized,)).fetchone()
                if existing and existing["extracted_text"].strip():
                    summary["already_existed"] += 1
                    summary["skipped"] += 1
                    continue
                try:
                    result = pdf_processor.process_pdfs([normalized], timeout=timeout,
                        ocr_timeout=ocr_timeout, ocr_page_limit=ocr_page_limit)[0]
                except Exception as error:
                    result = pdf_processor.ProcessingResult(normalized, "", None, None, "failed", str(error))
                summary["processed"] += 1
                summary["processed_unique_urls"] += 1
                if result.status == "success":
                    summary["successfully_processed"] += 1
                else:
                    summary["failed"] += 1
                if result.warning:
                    print(f"  {result.warning}", flush=True)
                if result.error:
                    print(f"  Error: {result.error}", flush=True)
            else:
                result = pdf_processor.ProcessingResult("", "", None, None, "no_pdf_url")
                normalized = "missing:" + json.dumps(
                    [row.get("title", ""), row.get("publication_date", ""), row.get("source_page_url", ""), row.get("source_section", "")],
                    ensure_ascii=False, separators=(",", ":"))
                summary["skipped"] += 1
            now = utc_now()
            with database(db_path) as db:
                cursor = db.execute("""INSERT OR IGNORE INTO notices
                (original_title, publication_date, pdf_url, normalized_pdf_url, source_page_url,
                 source_section, extracted_text, extraction_method, processing_status,
                 processing_error, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (title, row.get("publication_date", ""), original_url,
                 normalized, row.get("source_page_url", ""), row.get("source_section", ""),
                 result.extracted_text, result.extraction_method, result.status, result.error, now, now))
                if cursor.rowcount:
                    summary["imported"] += 1
                elif original_url:
                    # Retry previously failed/pending rows without touching classification fields.
                    db.execute("""UPDATE notices SET extracted_text=?, extraction_method=?, processing_status=?,
                        processing_error=?, updated_at=? WHERE normalized_pdf_url=? AND TRIM(extracted_text)=''""",
                        (result.extracted_text, result.extraction_method, result.status, result.error, now, normalized))
                    summary["already_existed"] += 1
                else:
                    summary["duplicates"] += 1
    return summary


def classify_notices(db_path: Path = DEFAULT_DB, classifier: NoticeClassifier | None = None) -> dict[str, int]:
    classifier = classifier or NoticeClassifier()
    counts = {"classified": 0, "review": 0}
    with database(db_path) as db:
        # Newly imported rows are pending. Reviewed and previously classified
        # records are immutable under routine update runs.
        rows = db.execute("SELECT id, original_title, extracted_text FROM notices WHERE classification_status='pending'").fetchall()
        for row in rows:
            prediction = classifier.predict(row["original_title"], row["extracted_text"])
            metadata = classifier.extract_metadata(row["original_title"], row["extracted_text"])
            status = "review" if prediction.review_required else "classified"
            db.execute("""UPDATE notices SET predicted_category=?, audience_labels=?,
                classification_confidence=?, classification_status=?, classification_source=?, updated_at=? WHERE id=?""",
                (prediction.category, json.dumps(prediction.audience_labels), prediction.confidence,
                 status, prediction.source, utc_now(), row["id"]))
            # Metadata is derived independently; it never participates in the
            # category/audience prediction or reviewed-title lookup.
            db.execute("""UPDATE notices SET institute_name=?, department=?, programme=?,
                institute_scope=? WHERE id=?""",
                (metadata.institute_name, metadata.department, metadata.programme,
                 metadata.institute_scope, row["id"]))
            counts[status] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Store and classify official IPU notices locally.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "import", "classify", "run"):
        command = commands.add_parser(name)
        command.add_argument("--db", type=Path, default=DEFAULT_DB)
        if name in {"import", "run"}:
            command.add_argument("--csv", type=Path, default=DEFAULT_CSV)
            command.add_argument("--download-timeout", type=int, default=30)
            command.add_argument("--ocr-timeout", type=int, default=30)
            command.add_argument("--ocr-page-limit", type=int, default=20)
    args = parser.parse_args(argv)
    initialize_database(args.db)
    if args.command in {"import", "run"}:
        print("Import:", import_csv(args.csv, args.db, timeout=args.download_timeout,
            ocr_timeout=args.ocr_timeout, ocr_page_limit=args.ocr_page_limit), flush=True)
    if args.command in {"classify", "run"}:
        print("Classification:", classify_notices(args.db))
    else:
        print(f"Database initialized: {args.db.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
