"""Check the PDF processor against up to three distinct IPU notices."""

from __future__ import annotations

import csv
import argparse
from pathlib import Path
from urllib.parse import urlsplit

from pdf_processor import process_pdf


CSV_PATH = Path(__file__).resolve().parent / "data" / "notices.csv"
MAX_NOTICES = 3


def is_valid_ipu_pdf_url(value: str) -> bool:
    """Accept absolute HTTPS links to PDF paths on the official IPU host."""
    try:
        parts = urlsplit(value.strip())
        return (
            parts.scheme.lower() == "https"
            and parts.hostname is not None
            and parts.hostname.lower() == "www.ipu.ac.in"
            and parts.path.lower().endswith(".pdf")
        )
    except ValueError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-text",
        action="store_true",
        help="print a preview of extracted text for each processed notice",
    )
    args = parser.parse_args()

    if not CSV_PATH.is_file():
        print(f"CSV not found: {CSV_PATH}")
        return 1

    selected: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            title = (row.get("title") or "").strip()
            pdf_url = (row.get("pdf_url") or "").strip()
            title_key = title.casefold()
            if (
                not title
                or not is_valid_ipu_pdf_url(pdf_url)
                or pdf_url in seen_urls
                or title_key in seen_titles
            ):
                continue
            selected.append({"title": title, "pdf_url": pdf_url})
            seen_urls.add(pdf_url)
            seen_titles.add(title_key)
            if len(selected) == MAX_NOTICES:
                break

    if not selected:
        print("No valid, distinct IPU PDF URLs found in notices.csv.")
        return 1

    if len(selected) < MAX_NOTICES:
        print(f"Found only {len(selected)} valid, distinct IPU PDF URL(s); processing those.")

    for index, notice in enumerate(selected, start=1):
        print(f"\n[{index}/{len(selected)}] {notice['title']}")
        try:
            result = process_pdf(notice["pdf_url"])
            extracted_text = result.extracted_text or ""
            # Report the processor's status and the length of text actually returned.
            print(f"  Method: {result.extraction_method or 'none'}")
            print(f"  Pages: {result.page_count if result.page_count is not None else 'unknown'}")
            print(f"  Extracted characters: {len(extracted_text)}")
            if args.show_text:
                print(f"  Text preview — {notice['title']}:")
                print(f"    {extracted_text[:500] if extracted_text else '[No text extracted]'}")
            print(f"  Status: {result.status}")
            if result.status == "ocr_unavailable":
                print(f"  OCR unavailable: {result.error or 'reason not provided'}")
            elif result.error:
                print(f"  Error: {result.error}")
            if result.warning:
                print(f"  Note: {result.warning}")
        except Exception as error:
            # A failure for one notice must not prevent attempts on the others.
            print("  Method: none")
            print("  Pages: unknown")
            print("  Extracted characters: 0")
            print("  Status: failed")
            print(f"  Error: {type(error).__name__}: {error}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
