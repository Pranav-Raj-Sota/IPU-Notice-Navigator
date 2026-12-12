"""Read-only SQLite snapshot and integrity manifest for the PostgreSQL migration."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "notices.db"
SNAPSHOT_FORMAT = "ipu-notice-sqlite-snapshot-v1"
NOTICE_COLUMNS = (
    "id", "original_title", "publication_date", "pdf_url", "normalized_pdf_url",
    "source_page_url", "source_section", "extracted_text", "extraction_method",
    "processing_status", "processing_error", "predicted_category", "audience_labels",
    "classification_confidence", "classification_status", "classification_source",
    "institute_name", "department", "programme", "institute_scope", "created_at", "updated_at",
)
REVIEWED_CLASSIFICATION_COLUMNS = (
    "id", "original_title", "predicted_category", "audience_labels",
    "classification_confidence", "classification_status", "classification_source",
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(_canonical_json(row))
        digest.update(b"\n")
    return digest.hexdigest()


def load_sqlite_rows(db_path: Path = DEFAULT_DB) -> list[dict[str, Any]]:
    """Read all notice columns in ID order without opening SQLite for writes."""
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    with closing(sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        found = tuple(row[1] for row in db.execute("PRAGMA table_info(notices)"))
        missing = set(NOTICE_COLUMNS) - set(found)
        if missing:
            raise ValueError(f"SQLite notices table is missing columns: {', '.join(sorted(missing))}")
        records = [dict(row) for row in db.execute(
            f"SELECT {', '.join(NOTICE_COLUMNS)} FROM notices ORDER BY id"
        )]
        duplicate_urls = db.execute(
            "SELECT normalized_pdf_url FROM notices GROUP BY normalized_pdf_url HAVING COUNT(*) > 1 LIMIT 1"
        ).fetchone()
        if duplicate_urls:
            raise ValueError("SQLite source contains duplicate normalized_pdf_url values.")
        missing_ids = db.execute("SELECT COUNT(*) FROM notices WHERE id IS NULL").fetchone()[0]
        if missing_ids:
            raise ValueError("SQLite source contains notices without IDs.")
    return records


def build_manifest(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build stable hashes for all data and reviewed classification fields."""
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Snapshot contains duplicate notice IDs.")
    if any(not record["normalized_pdf_url"] for record in records):
        raise ValueError("Snapshot contains an empty normalized_pdf_url.")
    normalized_urls = [record["normalized_pdf_url"] for record in records]
    if len(normalized_urls) != len(set(normalized_urls)):
        raise ValueError("Snapshot contains duplicate normalized_pdf_url values.")
    missing_columns = set().union(*(set(NOTICE_COLUMNS) - set(record) for record in records)) if records else set()
    if missing_columns:
        raise ValueError(f"Snapshot rows are missing columns: {', '.join(sorted(missing_columns))}")

    reviewed = [record for record in records if record["classification_source"] == "human_reviewed_exact"]
    reviewed_fields = [
        {column: record[column] for column in REVIEWED_CLASSIFICATION_COLUMNS}
        for record in reviewed
    ]
    return {
        "format": SNAPSHOT_FORMAT,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notice_count": len(records),
        "human_reviewed_exact_count": len(reviewed),
        "all_notice_rows_sha256": _digest(records),
        "reviewed_classifications_sha256": _digest(reviewed_fields),
    }


def verify_migrated_records(source_records: list[dict[str, Any]],
                            target_records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare canonical full-row and reviewed-classification hashes after import."""
    source = sorted(source_records, key=lambda row: row["id"])
    target = sorted(
        [{column: row[column] for column in NOTICE_COLUMNS} for row in target_records],
        key=lambda row: row["id"],
    )
    expected = build_manifest(source)
    actual = build_manifest(target)
    for key in ("notice_count", "human_reviewed_exact_count", "all_notice_rows_sha256",
                "reviewed_classifications_sha256"):
        if expected[key] != actual[key]:
            raise ValueError(f"Migrated PostgreSQL data does not match SQLite for {key}.")
    return {"notice_count": actual["notice_count"],
            "human_reviewed_exact_count": actual["human_reviewed_exact_count"],
            "all_notice_rows_sha256": actual["all_notice_rows_sha256"],
            "reviewed_classifications_sha256": actual["reviewed_classifications_sha256"]}


def write_snapshot(db_path: Path, output_path: Path, *,
                   expected_count: int | None = None,
                   expected_reviewed_count: int | None = None) -> dict[str, Any]:
    """Write a portable JSON snapshot only to an explicitly selected path."""
    records = load_sqlite_rows(db_path)
    manifest = build_manifest(records)
    if expected_count is not None and manifest["notice_count"] != expected_count:
        raise ValueError(f"Expected {expected_count} notices, found {manifest['notice_count']}.")
    if (expected_reviewed_count is not None and
            manifest["human_reviewed_exact_count"] != expected_reviewed_count):
        raise ValueError(
            f"Expected {expected_reviewed_count} reviewed notices, "
            f"found {manifest['human_reviewed_exact_count']}."
        )

    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=target.parent,
                                         prefix=target.name + ".", suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump({"manifest": manifest, "notices": records}, handle,
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a read-only SQLite migration snapshot and integrity manifest.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, required=True,
                        help="Output JSON file. Contains extracted notice text; keep it private.")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--expected-reviewed-count", type=int)
    args = parser.parse_args(argv)
    print(json.dumps(write_snapshot(args.db, args.output,
        expected_count=args.expected_count,
        expected_reviewed_count=args.expected_reviewed_count), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
