"""Daily offline-first orchestration for official IPU notice updates."""
from __future__ import annotations

import argparse
import csv
import io
import tempfile
import traceback
from contextlib import redirect_stdout
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import notice_store
from scrape_notices import FIELDS, ScrapeResult, scrape_archive
from storage_backend import selected_backend

ROOT = Path(__file__).resolve().parent
DEFAULT_LOG = ROOT / "data" / "notice_update.log"


def _write_log(message: str, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{date.today().isoformat()} {message}\n")


def run_daily_update(*, db_path: Path = notice_store.DEFAULT_DB,
                     log_path: Path = DEFAULT_LOG,
                     today: date | None = None,
                     scraper=scrape_archive) -> dict:
    """Scrape, import and classify; retain all existing rows on total scrape failure."""
    today = today or date.today()
    since = today - timedelta(days=14)
    try:
        backend = selected_backend()
    except Exception as error:
        _write_log(f"FAIL invalid storage selection ({type(error).__name__})", log_path)
        return {"ok": False, "scraped": 0, "import": {}, "classification": {}, "errors": [str(error)]}
    try:
        result: ScrapeResult = scraper(since)
    except Exception as error:
        message = f"FAIL scraper raised {type(error).__name__}: {error}; database left unchanged"
        _write_log(message, log_path)
        return {"ok": False, "scraped": 0, "import": {}, "classification": {}, "errors": [str(error)]}
    if not result.pages_fetched:
        message = "FAIL no official notice pages could be read; database left unchanged"
        for error in result.errors:
            _write_log(f"SCRAPE ERROR {error}", log_path)
        _write_log(message, log_path)
        return {"ok": False, "scraped": 0, "import": {}, "classification": {}, "errors": result.errors}

    imported: dict = {}
    import_output = io.StringIO()
    stage = "storage initialization"
    try:
        if backend == "sqlite":
            notice_store.initialize_database(Path(db_path))
            importer = lambda csv_path: notice_store.import_csv(csv_path, Path(db_path))
            classifier = lambda: notice_store.classify_notices(Path(db_path))
        else:
            import postgres_storage
            postgres_storage.initialize_database()
            importer = postgres_storage.import_csv
            classifier = postgres_storage.classify_notices
        # The data directory is ignored by Git and may not exist in a fresh
        # checkout (including an offline CI run).
        (ROOT / "data").mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="notice-update-", dir=ROOT / "data") as temp_dir:
            csv_path = Path(temp_dir) / "new_notices.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(asdict(notice) for notice in result.notices)
            import_output = io.StringIO()
            stage = "CSV import"
            with redirect_stdout(import_output):
                imported = importer(csv_path)
        stage = "classification"
        classified = classifier()
    except Exception as error:
        detail = ("details suppressed to protect the database credential" if backend == "postgres" else str(error))
        frames = "".join(traceback.format_tb(error.__traceback__)).strip()
        message = (f"FAIL {stage} raised {type(error).__name__}: {detail}; "
                   f"traceback frames: {frames}; existing notice rows were retained")
        _write_log(message, log_path)
        return {"ok": False, "scraped": len(result.notices), "import": imported, "classification": {},
                "errors": [*result.errors, detail]}

    for line in import_output.getvalue().splitlines():
        if "Error:" in line or "Warning:" in line:
            _write_log(f"PDF PROCESSING {line.strip()}", log_path)
    for error in result.errors:
        _write_log(f"SCRAPE ERROR {error}", log_path)
    failed_pdfs = imported.get("failed", 0)
    _write_log(f"OK pages={result.pages_fetched} scraped={len(result.notices)} imported={imported.get('imported', 0)} "
               f"already_existed={imported.get('already_existed', 0)} failed_pdfs={failed_pdfs} "
               f"classified={classified['classified']} review={classified['review']}", log_path)
    return {"ok": not result.errors and failed_pdfs == 0, "scraped": len(result.notices), "import": imported,
            "classification": classified, "errors": result.errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Update the local IPU notice database from official pages.")
    parser.add_argument("--db", type=Path, default=notice_store.DEFAULT_DB)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = parser.parse_args(argv)
    summary = run_daily_update(db_path=args.db, log_path=args.log)
    print(summary)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
