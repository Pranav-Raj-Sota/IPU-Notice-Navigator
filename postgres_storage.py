"""PostgreSQL snapshot import and verification; never selected by the live app yet."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
from typing import Any

import pdf_processor
from notice_classifier import NoticeClassifier
from scrape_notices import normalize_pdf_url as normalize_scraped_pdf_url

from sqlite_migration import (
    NOTICE_COLUMNS,
    SNAPSHOT_FORMAT,
    build_manifest,
    verify_migrated_records,
)

DATABASE_URL_ENV = "IPU_NOTICE_DATABASE_URL"
EXPECTED_NOTICE_COUNT = 575
EXPECTED_REVIEWED_COUNT = 28
SCHEMA_SQL = Path(__file__).resolve().parent / "supabase" / "migrations" / "202612120001_create_notices.sql"
DEFAULT_CSV = Path(__file__).resolve().parent / "data" / "notices.csv"
INSERT_SQL = (
    f"INSERT INTO public.notices ({', '.join(NOTICE_COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * len(NOTICE_COLUMNS))}) "
    "ON CONFLICT DO NOTHING"
)
SELECT_SQL = f"SELECT {', '.join(NOTICE_COLUMNS)} FROM public.notices ORDER BY id"
RESEED_IDENTITY_SQL = """SELECT setval(
    pg_get_serial_sequence('public.notices', 'id'),
    COALESCE(MAX(id), 1),
    MAX(id) IS NOT NULL
) FROM public.notices"""


def _connection(database_url: str | None = None):
    """Connect using an environment secret, importing the driver only on demand."""
    dsn = database_url or os.environ.get(DATABASE_URL_ENV)
    if not dsn:
        raise RuntimeError(f"Set {DATABASE_URL_ENV} in the process environment before connecting.")
    if not dsn.startswith(("postgresql://", "postgres://")):
        raise ValueError(f"{DATABASE_URL_ENV} must be a PostgreSQL connection URL.")
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as error:
        raise RuntimeError("PostgreSQL support requires the project dependency psycopg[binary].") from error
    return psycopg.connect(dsn, row_factory=dict_row, connect_timeout=15)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize_database(*, database_url: str | None = None) -> None:
    """Apply the idempotent local schema to the selected PostgreSQL database."""
    statements = [statement.strip() for statement in SCHEMA_SQL.read_text(encoding="utf-8").split(";")
                  if statement.strip()]
    with _connection(database_url) as db:
        for statement in statements:
            db.execute(statement)


def read_notices(*, database_url: str | None = None) -> list[dict[str, Any]]:
    """Read the fields used by the current notice interface."""
    columns = ("id", "original_title", "publication_date", "pdf_url", "source_page_url",
               "source_section", "extracted_text", "predicted_category", "audience_labels",
               "classification_confidence", "classification_status", "classification_source",
               "programme", "institute_scope")
    query = f"SELECT {', '.join(columns)} FROM public.notices"
    with _connection(database_url) as db:
        return list(db.execute(query).fetchall())


def import_csv(csv_path: Path = DEFAULT_CSV, *, database_url: str | None = None,
               timeout: int = 30, ocr_timeout: int = 30, ocr_page_limit: int = 20) -> dict[str, int]:
    """Idempotently import scraped rows and retry extraction without changing reviewed labels."""
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = {"rows": len(rows), "imported": 0, "already_existed": 0,
               "processed": 0, "successfully_processed": 0, "skipped": 0, "failed": 0,
               "duplicates": 0, "processed_unique_urls": 0}
    seen: set[str] = set()
    insert_sql = """INSERT INTO public.notices
        (original_title, publication_date, pdf_url, normalized_pdf_url, source_page_url,
         source_section, extracted_text, extraction_method, processing_status,
         processing_error, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT DO NOTHING"""
    for index, row in enumerate(rows, 1):
        original_url = row.get("pdf_url", "").strip()
        normalized = normalize_scraped_pdf_url(original_url)
        title = row.get("title", "")
        print(f"Processing PDF {index}/{len(rows)}: {title or original_url or '(no title or URL)'}", flush=True)
        if original_url and normalized in seen:
            summary["duplicates"] += 1
            continue
        if original_url:
            seen.add(normalized)
            with _connection(database_url) as db:
                existing = db.execute("SELECT extracted_text FROM public.notices WHERE normalized_pdf_url=%s",
                                      (normalized,)).fetchone()
            if existing and (existing["extracted_text"] or "").strip():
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
            if result.status == "success": summary["successfully_processed"] += 1
            else: summary["failed"] += 1
            if result.warning:
                print(f"  {result.warning}", flush=True)
            if result.error:
                print(f"  Error: {result.error}", flush=True)
        else:
            result = pdf_processor.ProcessingResult("", "", None, None, "no_pdf_url")
            normalized = "missing:" + json.dumps(
                [title, row.get("publication_date", ""), row.get("source_page_url", ""), row.get("source_section", "")],
                ensure_ascii=False, separators=(",", ":"))
            summary["skipped"] += 1

        now = utc_now()
        values = (title, row.get("publication_date", ""), original_url, normalized,
                  row.get("source_page_url", ""), row.get("source_section", ""), result.extracted_text,
                  result.extraction_method, result.status, result.error, now, now)
        with _connection(database_url) as db:
            inserted = db.execute(insert_sql, values).rowcount
            if inserted:
                summary["imported"] += 1
            elif original_url:
                # A retry may refresh processing fields only; title and all labels stay intact.
                db.execute("""UPDATE public.notices SET extracted_text=%s, extraction_method=%s,
                    processing_status=%s, processing_error=%s, updated_at=%s
                    WHERE normalized_pdf_url=%s AND BTRIM(extracted_text)=''""",
                    (result.extracted_text, result.extraction_method, result.status,
                     result.error, now, normalized))
                summary["already_existed"] += 1
            else:
                summary["duplicates"] += 1
    return summary


def classify_notices(*, database_url: str | None = None,
                     classifier: NoticeClassifier | None = None) -> dict[str, int]:
    """Classify pending rows only; locks protect against overlapping scheduled runs."""
    classifier = classifier or NoticeClassifier()
    counts = {"classified": 0, "review": 0}
    with _connection(database_url) as db:
        rows = db.execute("""SELECT id, original_title, extracted_text FROM public.notices
            WHERE classification_status='pending' ORDER BY id FOR UPDATE SKIP LOCKED""").fetchall()
        for row in rows:
            prediction = classifier.predict(row["original_title"], row["extracted_text"])
            metadata = classifier.extract_metadata(row["original_title"], row["extracted_text"])
            status = "review" if prediction.review_required else "classified"
            updated = db.execute("""UPDATE public.notices SET predicted_category=%s, audience_labels=%s,
                classification_confidence=%s, classification_status=%s, classification_source=%s,
                updated_at=%s WHERE id=%s AND classification_status='pending'""",
                (prediction.category, json.dumps(prediction.audience_labels), prediction.confidence,
                 status, prediction.source, utc_now(), row["id"]))
            if not updated.rowcount:
                continue
            db.execute("""UPDATE public.notices SET institute_name=%s, department=%s,
                programme=%s, institute_scope=%s WHERE id=%s""",
                (metadata.institute_name, metadata.department, metadata.programme,
                 metadata.institute_scope, row["id"]))
            counts[status] += 1
    return counts


def load_snapshot(snapshot_path: Path, *, expected_count: int | None = EXPECTED_NOTICE_COUNT,
                  expected_reviewed_count: int | None = EXPECTED_REVIEWED_COUNT) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and validate the complete snapshot and its SQLite-side hashes."""
    payload = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("manifest", {}).get("format") != SNAPSHOT_FORMAT:
        raise ValueError("Unrecognized SQLite migration snapshot format.")
    records = payload.get("notices")
    manifest = payload.get("manifest")
    if not isinstance(records, list) or not isinstance(manifest, dict):
        raise ValueError("Snapshot must contain a manifest and notices list.")
    calculated = build_manifest(records)
    for key in ("notice_count", "human_reviewed_exact_count", "all_notice_rows_sha256",
                "reviewed_classifications_sha256"):
        if calculated[key] != manifest.get(key):
            raise ValueError(f"Snapshot manifest validation failed for {key}.")
    if expected_count is not None and calculated["notice_count"] != expected_count:
        raise ValueError(f"Expected {expected_count} snapshot notices, found {calculated['notice_count']}.")
    if (expected_reviewed_count is not None and
            calculated["human_reviewed_exact_count"] != expected_reviewed_count):
        raise ValueError(
            f"Expected {expected_reviewed_count} reviewed notices, "
            f"found {calculated['human_reviewed_exact_count']}."
        )
    for row in records:
        if set(NOTICE_COLUMNS) - set(row):
            raise ValueError("Snapshot row is missing one or more notices columns.")
    return records, manifest


def migrate_snapshot(snapshot_path: Path, *, database_url: str | None = None,
                     expected_count: int | None = EXPECTED_NOTICE_COUNT,
                     expected_reviewed_count: int | None = EXPECTED_REVIEWED_COUNT) -> dict[str, Any]:
    """Insert missing records transactionally, then verify exact row preservation.

    This function requires the PostgreSQL schema to have been applied separately.
    Conflicts are never overwritten; a non-identical or extra target dataset fails
    verification and rolls back the transaction.
    """
    source_records, _ = load_snapshot(
        snapshot_path, expected_count=expected_count,
        expected_reviewed_count=expected_reviewed_count,
    )
    with _connection(database_url) as db:
        with db.cursor() as cursor:
            cursor.executemany(INSERT_SQL, [tuple(row[column] for column in NOTICE_COLUMNS) for row in source_records])
        db.execute(RESEED_IDENTITY_SQL)
        target_records = db.execute(SELECT_SQL).fetchall()
        verified = verify_migrated_records(source_records, target_records)
    return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import and verify a SQLite notices snapshot in PostgreSQL.")
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=EXPECTED_NOTICE_COUNT)
    parser.add_argument("--expected-reviewed-count", type=int, default=EXPECTED_REVIEWED_COUNT)
    args = parser.parse_args(argv)
    try:
        result = migrate_snapshot(args.snapshot,
            expected_count=args.expected_count,
            expected_reviewed_count=args.expected_reviewed_count)
    except Exception as error:
        # Do not include connection URLs or credential-bearing exception details.
        print(f"Migration failed ({type(error).__name__}). Check the secret and target schema; details were suppressed to protect credentials.", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
