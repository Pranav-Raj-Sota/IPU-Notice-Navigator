"""Read and validate the source-backed institute/programme directory."""
from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DIRECTORY = ROOT / "data" / "institute_programme_directory.csv"
REQUIRED_FIELDS = (
    "institution_type",
    "institute_name",
    "programme",
    "academic_session",
    "source_document",
    "source_pdf_page",
    "source_printed_page",
)
INSTITUTION_TYPES = {
    "self_financing_affiliated",
    "government_affiliated",
    "university_school_or_center",
}


def load_directory(path: Path = DEFAULT_DIRECTORY) -> list[dict[str, str]]:
    """Load rows, reject missing required data, and collapse exact duplicates."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = set(REQUIRED_FIELDS) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"Directory is missing columns: {', '.join(sorted(missing_columns))}")

        rows: list[dict[str, str]] = []
        seen: set[tuple[str, ...]] = set()
        for line_number, row in enumerate(reader, start=2):
            clean = {field: (row.get(field) or "").strip() for field in REQUIRED_FIELDS}
            empty = [field for field, value in clean.items() if not value]
            if empty:
                raise ValueError(f"Row {line_number} has missing values: {', '.join(empty)}")
            if clean["institution_type"] not in INSTITUTION_TYPES:
                raise ValueError(f"Row {line_number} has an unknown institution_type")
            if clean["academic_session"] != "2025-26":
                raise ValueError(f"Row {line_number} has an unexpected academic_session")
            try:
                int(clean["source_pdf_page"])
                int(clean["source_printed_page"])
            except ValueError as error:
                raise ValueError(f"Row {line_number} has an invalid source page") from error

            key = tuple(clean[field] for field in REQUIRED_FIELDS)
            if key not in seen:
                seen.add(key)
                rows.append(clean)
        return rows


def programmes_for(
    rows: list[dict[str, str]], institute_name: str, institution_type: str
) -> list[str]:
    """Return programmes for an exact institute/type pair, preserving source order."""
    return [
        row["programme"]
        for row in rows
        if row["institute_name"] == institute_name
        and row["institution_type"] == institution_type
    ]
