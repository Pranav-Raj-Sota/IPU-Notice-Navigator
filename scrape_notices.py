"""Collect dated notices from the official GGSIPU notice sections."""
from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import Request, urlopen

BASE_URL = "https://www.ipu.ac.in/notices.php"
SOURCES = (
    ("https://www.ipu.ac.in/notices.php", "Notices/Circulars"),
    ("https://www.ipu.ac.in/exam_notices.php", "Examination Notices"),
    ("https://www.ipu.ac.in/exam_datesheet.php", "Examination Datesheets"),
)
DEFAULT_CUTOFF = date(2026, 10, 1)
DEFAULT_COUNT = 25  # retained for scrape_recent compatibility
DEFAULT_OUTPUT = Path(__file__).parent / "data" / "notices.csv"
DATE_RE = re.compile(r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b")
FIELDS = ["title", "publication_date", "pdf_url", "source_page_url", "source_section"]


@dataclass(frozen=True)
class Notice:
    title: str
    publication_date: str
    pdf_url: str
    source_page_url: str
    source_section: str


@dataclass(frozen=True)
class ScrapeResult:
    notices: list[Notice]
    errors: list[str]
    pages_fetched: int


class NoticeTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows = []
        self._row = self._cell = self._anchor = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tr": self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = {"text": [], "links": []}; self._row.append(self._cell)
        elif tag == "a" and self._cell is not None:
            self._anchor = {"href": attrs.get("href"), "text": []}; self._cell["links"].append(self._anchor)

    def handle_endtag(self, tag):
        if tag == "a": self._anchor = None
        elif tag in {"td", "th"}: self._cell = None
        elif tag == "tr":
            if self._row is not None: self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None: self._cell["text"].append(data)
        if self._anchor is not None: self._anchor["text"].append(data)


def _text(value):
    return " ".join("".join(value).split()) if isinstance(value, list) else ""


def parse_notices(html: str, source_page_url: str, source_section: str = "Notices/Circulars") -> list[Notice]:
    parser = NoticeTableParser(); parser.feed(html)
    notices, seen = [], set()
    for row in parser.rows:
        if len(row) < 2: continue
        link = next((x for x in row[0]["links"] if isinstance(x.get("href"), str)), None)
        title, href = (_text(link.get("text")), link.get("href")) if link else ("", None)
        if not title or not isinstance(href, str): continue
        cells = [_text(cell["text"]) for cell in row]
        match = next((DATE_RE.search(cell) for cell in cells[1:] if DATE_RE.search(cell)), None)
        published = match.group(1) if match else ""
        pdf = urljoin(source_page_url, href)
        parts = urlsplit(pdf)
        if parts.scheme not in {"http", "https"} or not parts.path.lower().endswith(".pdf"): pdf = ""
        key = ("pdf", normalize_pdf_url(pdf)) if pdf else ("title-date", " ".join(title.casefold().split()), published)
        if key in seen: continue
        seen.add(key); notices.append(Notice(title, published, pdf, source_page_url, source_section))
    return notices


def normalize_pdf_url(url: str) -> str:
    parts = urlsplit((url or "").strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, "")) if parts.netloc else (url or "").strip()


def page_url(page: int, limit: int, base_url: str = BASE_URL) -> str:
    parts = urlsplit(base_url); query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.update({"limit": str(limit), "page": str(page)})
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def fetch_html(url: str, timeout: int = 20) -> str:
    request = Request(url, headers={"User-Agent": "IPU-Notice-Navigator/0.1 (notice index)"})
    with urlopen(request, timeout=timeout) as response:
        if response.status < 200 or response.status >= 300: raise URLError(f"HTTP status {response.status}")
        return response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")


def _publication_date(value: str) -> date | None:
    try: return datetime.strptime(value, "%d-%m-%Y").date() if "-" in value else datetime.strptime(value, "%d/%m/%Y").date()
    except ValueError: return None


def scrape_archive(cutoff: date = DEFAULT_CUTOFF, limit: int = 100, max_pages: int = 100) -> ScrapeResult:
    """Fetch each source until its dated rows fall before cutoff; keep partial results on failures."""
    found: dict[str, Notice] = {}; errors = []; pages_fetched = 0
    for base, section in SOURCES:
        page = 1; empty_pages = 0; page_signatures = set()
        while page <= max_pages:
            url = page_url(page, limit, base)
            try: html = fetch_html(url)
            except (URLError, TimeoutError, OSError, ValueError) as exc:
                errors.append(f"{section}, page {page}: {exc}"); break
            pages_fetched += 1
            batch = parse_notices(html, base, section)
            signature = tuple(sorted(normalize_pdf_url(n.pdf_url) or f"{n.title}|{n.publication_date}" for n in batch))
            if signature and signature in page_signatures: break
            if signature: page_signatures.add(signature)
            if not batch: empty_pages += 1
            else: empty_pages = 0
            for notice in batch:
                published = _publication_date(notice.publication_date)
                if published is not None and published < cutoff: continue
                key = normalize_pdf_url(notice.pdf_url) if notice.pdf_url else f"{notice.title.casefold()}|{notice.publication_date}"
                previous = found.get(key)
                if previous:
                    # Retain the original fields while recording every section where a duplicate appeared.
                    sections = previous.source_section.split("; ")
                    if section not in sections: found[key] = Notice(previous.title, previous.publication_date, previous.pdf_url, previous.source_page_url, "; ".join([*sections, section]))
                else: found[key] = notice
            # An empty result page marks the end of the listing.
            if empty_pages >= 1: break
            # Once the full page is older than cutoff, later pages are older on these newest-first listings.
            valid_dates = [_publication_date(n.publication_date) for n in batch]
            if valid_dates and all(d is not None and d < cutoff for d in valid_dates): break
            page += 1
    return ScrapeResult(list(found.values()), errors, pages_fetched)


def scrape_recent(count: int = DEFAULT_COUNT) -> list[Notice]:
    if count < 1: raise ValueError("count must be at least 1")
    return scrape_archive(date.min, max_pages=5).notices[:count]


def save_csv(notices: list[Notice], output: Path, append: bool = False) -> None:
    """Merge by normalized PDF URL while preserving prior rows and unknown classifications in the DB."""
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if append and output.exists():
        with output.open(encoding="utf-8-sig", newline="") as f: existing = list(csv.DictReader(f))
    merged = {};
    for row in existing:
        key = normalize_pdf_url(row.get("pdf_url", "")) or f"{row.get('title','').casefold()}|{row.get('publication_date','')}"
        merged[key] = {field: row.get(field, "") for field in FIELDS}
    for notice in notices:
        row = asdict(notice); key = normalize_pdf_url(notice.pdf_url) or f"{notice.title.casefold()}|{notice.publication_date}"
        if key not in merged: merged[key] = row
        else:
            sections = list(dict.fromkeys((merged[key]["source_section"] + "; " + notice.source_section).split("; ")))
            merged[key]["source_section"] = "; ".join(filter(None, sections))
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS); writer.writeheader(); writer.writerows(merged.values())


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description="Collect official GGSIPU notices from a configurable publication date.")
    cli.add_argument("--since", type=date.fromisoformat, default=DEFAULT_CUTOFF, help="inclusive YYYY-MM-DD cutoff")
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT); cli.add_argument("--limit", type=int, default=100)
    args = cli.parse_args(argv)
    result = scrape_archive(args.since, args.limit)
    if result.pages_fetched or result.notices:
        save_csv(result.notices, args.output, append=True)
    elif result.errors:
        print("No source pages could be read; existing archive file was left untouched.", file=sys.stderr)
    print(f"Retrieved {len(result.notices)} unique dated notices since {args.since}; fetched {result.pages_fetched} pages.")
    print(f"CSV merged at: {args.output.resolve()}")
    for error in result.errors: print(f"Partial scrape: {error}", file=sys.stderr)
    return 1 if result.errors and not result.notices else 0


if __name__ == "__main__": raise SystemExit(main())
