"""Read-only GGSIPU notice portal with session-only audience/programme preferences."""
from __future__ import annotations
import json
import hashlib
import re
import sqlite3
from difflib import SequenceMatcher
from datetime import date, datetime
from pathlib import Path
import pandas as pd
import streamlit as st
from notice_store import DEFAULT_DB
from storage_backend import selected_backend
APP_TITLE = "IPU Notice Navigator"
AUDIENCES = ("Student", "Faculty", "Administration")
AUDIENCE_LABELS = {"Student": "Students", "Faculty": "Faculty", "Administration": "Administration"}
CATEGORIES = ("All Notices", "Examinations & Datesheets", "Academic Information", "Holidays & Vacations", "Events & Activities", "Internships & Placements", "Faculty & Administrative Notices", "Admissions & Counselling", "Campus & University Operations", "Other / Unclassified")
EXAM_CATEGORY = "Examinations & Datesheets"
UNCLASSIFIED = "Other / Unclassified"
PROGRAMME_CATALOGUE_FILE = Path(__file__).parent / "data" / "programme_catalogue.json"
OTHER_PROGRAMME = "Other / Programme not listed"
SKIP_PROGRAMME = "Skip programme selection"
SYLLABUS_FILE = Path(__file__).parent / "data" / "syllabus_directory.json"
MONTHS = {name.casefold(): number for number, names in enumerate(((), ("January", "Jan"), ("February", "Feb"), ("March", "Mar"), ("April", "Apr"), ("May",), ("June",), ("July",), ("August",), ("September", "Sep", "Sept"), ("October", "Oct"), ("November", "Nov"), ("December", "Dec")), start=0) for name in names}
DATE_PATTERNS = (re.compile(r"\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s*,?\s*(20\d{2})\b", re.I), re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),?\s+(20\d{2})\b", re.I), re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b"))
def load_programme_catalogue(path: Path = PROGRAMME_CATALOGUE_FILE) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("selectable_programmes") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("Programme catalogue must contain selectable_programmes.")
    for entry in entries:
        if not isinstance(entry.get("canonical_name"), str) or not entry["canonical_name"].strip():
            raise ValueError("Each selectable programme needs a canonical_name.")
        if not isinstance(entry.get("aliases"), list) or not all(isinstance(alias, str) for alias in entry["aliases"]):
            raise ValueError("Each selectable programme needs an aliases list of strings.")
        if not isinstance(entry.get("specialisations"), list):
            raise ValueError("Each selectable programme needs a specialisations list.")
    return entries

PROGRAMME_ENTRIES = load_programme_catalogue()
PROGRAMMES = tuple(entry["canonical_name"] for entry in PROGRAMME_ENTRIES)
PROGRAMME_ALIASES = {
    entry["canonical_name"].casefold(): entry["canonical_name"] for entry in PROGRAMME_ENTRIES
}
for _entry in PROGRAMME_ENTRIES:
    for _alias in _entry["aliases"]:
        PROGRAMME_ALIASES[_alias.casefold()] = _entry["canonical_name"]
PROGRAMME_TERMS = sorted(PROGRAMME_ALIASES, key=len, reverse=True)
PROGRAMME_TERM_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(term) for term in PROGRAMME_TERMS if term) + r")(?!\w)",
    re.I,
)


def canonical_programme(value: str) -> str | None:
    return PROGRAMME_ALIASES.get((value or "").strip().casefold())


def programme_search_matches(entry: dict, query: str) -> bool:
    query = (query or "").strip().casefold()
    if not query:
        return True
    searchable = (entry["canonical_name"], *entry["aliases"], *entry["specialisations"])
    return any(query in str(value).casefold() for value in searchable)


def programme_options_for_query(query: str) -> list[str]:
    """Return searchable programme choices; the skip choice disappears while typing."""
    query = (query or "").strip()
    matches = [entry["canonical_name"] for entry in PROGRAMME_ENTRIES if programme_search_matches(entry, query)]
    if query:
        return matches or [OTHER_PROGRAMME]
    return [SKIP_PROGRAMME, *matches, OTHER_PROGRAMME]


def programme_selector_options() -> list[str]:
    """Native selectbox choices; Streamlit provides type-to-search in this control."""
    return [SKIP_PROGRAMME, *PROGRAMMES, OTHER_PROGRAMME]


def _programmes_mentioned(text: str) -> set[str]:
    return {
        PROGRAMME_ALIASES[match.group().casefold()].casefold()
        for match in PROGRAMME_TERM_PATTERN.finditer(text)
        if match.group().casefold() in PROGRAMME_ALIASES
    }


def read_notices(db_path: Path | None = None) -> pd.DataFrame:
    """Read the selected backend; SQLite remains default and explicit paths stay local."""
    if db_path is None and selected_backend() == "postgres":
        from postgres_storage import read_notices as read_postgres_notices
        return sort_latest_first(pd.DataFrame(read_postgres_notices()))
    db_path = Path(db_path or DEFAULT_DB)
    if not Path(db_path).is_file(): return pd.DataFrame()
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute("SELECT id, original_title, publication_date, pdf_url, source_page_url, source_section, extracted_text, predicted_category, audience_labels, classification_confidence, classification_status, classification_source, programme, institute_scope FROM notices")]
    return sort_latest_first(pd.DataFrame(rows))
@st.cache_data(show_spinner=False)
def _load_syllabus_directory_cached(path: str, content_digest: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list): raise ValueError("Syllabus directory must contain an entries list.")
    for entry in data["entries"]:
        if not all(isinstance(entry.get(key), str) and entry[key].strip() for key in ("programme", "title", "academic_session", "source_url")):
            raise ValueError("Each syllabus entry needs programme, title, academic_session and source_url.")
        if not _official_syllabus_url(entry["source_url"], university_only=True): raise ValueError("Syllabus source URLs must be verified HTTPS URLs on the official GGSIPU site.")
        if not isinstance(entry.get("listing_url"), str) or not _official_syllabus_url(entry["listing_url"], university_only=True): raise ValueError("Each syllabus entry must identify its official GGSIPU listing page.")
        for field in ("mait_mirror_url", "mait_department_page_url", "mait_applicability_source_url"):
            if field in entry and not _official_syllabus_url(entry[field]): raise ValueError(f"{field} must be an HTTPS URL on an official GGSIPU or MAIT site.")
    return data["entries"]


def _official_syllabus_url(value: object, *, university_only: bool = False) -> bool:
    from urllib.parse import urlsplit
    if not isinstance(value, str): return False
    parts = urlsplit(value)
    host = (parts.hostname or "").casefold()
    return parts.scheme == "https" and (host in {"ipu.ac.in", "www.ipu.ac.in"} or
        (not university_only and (host == "mait.ac.in" or host.endswith(".mait.ac.in"))))
def load_syllabus_directory(path: Path = SYLLABUS_FILE) -> list[dict]:
    resolved = Path(path).resolve()
    return _load_syllabus_directory_cached(str(resolved), hashlib.sha256(resolved.read_bytes()).hexdigest())
def parse_audiences(value: object) -> list[str]:
    try: result = json.loads(value) if isinstance(value, str) else []
    except (json.JSONDecodeError, TypeError): return []
    return [str(x) for x in result] if isinstance(result, list) else []
def parse_publication_date(value: object) -> date | None:
    if value is None or (not isinstance(value, (date, datetime)) and pd.isna(value)): return None
    if isinstance(value, datetime): return value.date()
    if isinstance(value, date): return value
    raw = str(value).strip()
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d %b %Y", "%d %B %Y"):
        try: return datetime.strptime(raw, fmt).date()
        except ValueError: pass
    try:
        parsed = pd.to_datetime(raw, errors="coerce", dayfirst=True)
        return None if pd.isna(parsed) else parsed.date()
    except (TypeError, ValueError): return None
def sort_latest_first(notices: pd.DataFrame) -> pd.DataFrame:
    if notices.empty: return notices.copy()
    out = notices.copy(); out["_publication_date"] = out["publication_date"].map(parse_publication_date)
    if "id" not in out: out["id"] = range(len(out))
    return out.sort_values(["_publication_date", "id"], ascending=[False, False], na_position="last", kind="stable").reset_index(drop=True)
def audience_matches(labels: list[str], audience: str) -> bool:
    if audience == "Student": return "Students" in labels or "Both" in labels
    if audience == "Faculty": return "Faculty" in labels or "Both" in labels
    if audience == "Administration": return "Administration" in labels
    return True
def _text(value: object) -> str:
    if value is None: return ""
    try:
        if pd.isna(value): return ""
    except (TypeError, ValueError): pass
    return str(value).strip()
def clear_search(session_state: object) -> None:
    """Reset the Streamlit search key; call before rendering its widget."""
    session_state["notice_keyword"] = ""
def relevance_status(row: object, programme: str) -> str:
    """Classify programme applicability only from explicit programme text/metadata."""
    if not programme: return "general"
    if _text(row.get("institute_scope")).casefold() == "university_wide": return "general"
    selected = (canonical_programme(programme) or programme).casefold()
    stored = _text(row.get("programme"))
    title = _text(row.get("original_title")); body = _text(row.get("extracted_text"))
    if stored:
        stored_canonical = canonical_programme(stored)
        if stored_canonical:
            return "match" if stored_canonical.casefold() == selected else "other_programme"
    content = f"{title}\n{body}"
    # Only explicit catalogue names and aliases establish programme relevance.
    found = _programmes_mentioned(content)
    if selected in found: return "match"
    if found: return "other_programme"
    if re.search(r"\b(university[- ]wide|all (?:students|programmes|programs)|all programmes|common to all|all affiliated institutes|students of all programmes|for all students)\b", content, re.I): return "general"
    return "unknown"
def filter_notices(notices: pd.DataFrame, audience: str, category: str = "All Notices", keyword: str = "", start_date: date | None = None, end_date: date | None = None, department: str = "", programme: str = "", *, relevance_bucket: str = "main") -> pd.DataFrame:
    if notices.empty:
        empty = notices.copy()
        if _text(keyword): empty.attrs["close_search_match"] = False
        return empty
    result = notices.copy()
    labels_present = {label for value in result.get("audience_labels", []) for label in parse_audiences(value)}
    if labels_present:
        # Missing audience labels are unverified, not evidence that a notice is
        # irrelevant to the selected audience. Keep them visible and label them
        # as unspecified in the notice card; explicit other audiences stay out.
        result = result[result["audience_labels"].map(
            lambda value: not parse_audiences(value) or audience_matches(parse_audiences(value), audience)
        )]
    if _text(category).casefold() != "all notices":
        selected_category = _text(category).casefold()
        result = result[result["predicted_category"].map(lambda value: (_text(value) or UNCLASSIFIED).casefold() == selected_category)]
    if start_date is not None or end_date is not None:
        dates = result["publication_date"].map(parse_publication_date)
        result = result[[d is not None and (start_date is None or d >= start_date) and (end_date is None or d <= end_date) for d in dates]]
    result = result.copy()
    if programme:
        result["_relevance"] = result.apply(lambda row: relevance_status(row, programme), axis=1)
        if relevance_bucket == "other": result = result[result["_relevance"] == "unknown"]
        else: result = result[result["_relevance"].isin({"match", "general"})]
        result["_profile_score"] = result["_relevance"].map({"match": 1, "general": 0})
    else:
        result["_relevance"] = "general"; result["_profile_score"] = 0
    if result.empty:
        result["_publication_date"] = pd.Series(dtype="object")
        if _text(keyword): result.attrs["close_search_match"] = False
        return result.reset_index(drop=True)
    result = sort_latest_first(result).sort_values(["_profile_score", "_publication_date", "id"], ascending=[False, False, False], na_position="last", kind="stable").reset_index(drop=True)
    query = str(keyword or "").strip()
    if query:
        ranked, close_match = rank_title_search(result, query)
        # Preserve nearest results when no sufficiently close title exists. The
        # UI labels this fallback explicitly and the category/date filters have
        # already been applied above.
        if not close_match:
            ranked = ranked.head(10)
        result = ranked
        result.attrs["close_search_match"] = close_match
    return result.reset_index(drop=True)


def _search_tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.casefold())


def title_search_score(title: str, query: str) -> float:
    """Offline lexical/fuzzy score; synonyms cover common notice phrasing."""
    title = _text(title).casefold()
    query = _text(query).casefold()
    if not title or not query:
        return 0.0
    if query in title:
        return 1.0
    query_tokens = _search_tokens(query)
    title_tokens = _search_tokens(title)
    if not query_tokens or not title_tokens:
        return 0.0
    synonym_groups = (
        {"exam", "exams", "examination", "examinations", "test", "tests", "paper", "papers"},
        {"datesheet", "datesheets", "timetable", "schedule", "schedules"},
        {"holiday", "holidays", "vacation", "vacations"},
        {"internship", "internships", "placement", "placements", "recruitment"},
        {"event", "events", "programme", "programmes", "activity", "activities", "function"},
        {"circular", "circulars", "notice", "notices", "notification", "notifications", "order", "orders"},
        {"admission", "admissions", "counselling", "enrollment", "entrance"},
    )
    def similarity(token: str, candidate: str) -> float:
        if token == candidate:
            return 1.0
        if any(token in group and candidate in group for group in synonym_groups):
            return 0.95
        return SequenceMatcher(None, token, candidate).ratio()
    token_scores = [max((similarity(token, candidate) for candidate in title_tokens), default=0.0)
                    for token in query_tokens]
    token_coverage = sum(score for score in token_scores if score >= 0.68) / max(1, len(token_scores))
    expanded_coverage = sum(any(token == candidate or SequenceMatcher(None, token, candidate).ratio() >= 0.82
                                for candidate in title_tokens) for token in query_tokens) / len(query_tokens)
    phrase_score = SequenceMatcher(None, query, title).ratio()
    return max(token_coverage * 0.78 + phrase_score * 0.22, expanded_coverage * 0.55)


def rank_title_search(notices: pd.DataFrame, query: str, *, threshold: float = 0.38) -> tuple[pd.DataFrame, bool]:
    """Return relevance-ranked notices and whether a close title match exists."""
    if notices.empty or not _text(query):
        return notices.copy(), True
    ranked = notices.copy()
    ranked["_search_score"] = ranked["original_title"].map(lambda title: title_search_score(_text(title), query))
    ranked = ranked.sort_values(["_search_score", "_publication_date", "id"],
                                ascending=[False, False, False], na_position="last", kind="stable")
    close_match = bool((ranked["_search_score"] >= threshold).any())
    if close_match:
        ranked = ranked[ranked["_search_score"] >= threshold]
    return ranked.drop(columns=["_search_score"], errors="ignore").reset_index(drop=True), close_match
def parse_notice_dates(text: object, today: date | None = None) -> list[tuple[date, str]]:
    today = today or date.today(); found = {}
    for line in str(text or "").splitlines():
        if not re.search(r"\b(exam(?:ination)?|datesheet|date sheet|schedule|test|paper|commence|held|last date)\b", line, re.I): continue
        for i, pat in enumerate(DATE_PATTERNS):
            for m in pat.finditer(line):
                try:
                    if i == 0: day, month, year = m.groups(); month_num = MONTHS[month[:3].casefold()]
                    elif i == 1: month, day, year = m.groups(); month_num = MONTHS[month[:3].casefold()]
                    else: day, month_num, year = m.groups(); day, month_num = int(day), int(month_num)
                    parsed = date(int(year), int(month_num), int(day))
                    if parsed >= today: found.setdefault(parsed, line.strip())
                except (ValueError, KeyError): pass
    return sorted(found.items())
def classification_label(row: object) -> tuple[str, bool]:
    source = _text(row.get("classification_source")) or "unknown"; status = _text(row.get("classification_status")) or "unknown"
    if source == "human_reviewed_exact": return "Human reviewed", status == "review"
    if source == "rule": return "Rule suggestion", True
    if source == "ml":
        confidence = row.get("classification_confidence"); score = f" ({float(confidence):.0%} model score)" if pd.notna(confidence) else ""
        return f"ML prediction{score}", status == "review"
    return "Classification source unknown", True
def render_notice(row: object) -> None:
    st.markdown(f"#### {_text(row.get('original_title')) or 'Untitled notice'}")
    cols = st.columns([1.2, 1.7, 1.1])
    cols[0].caption("PUBLISHED · " + (_text(row.get("publication_date")) or "Date not provided"))
    cols[1].caption("CATEGORY · " + (_text(row.get("predicted_category")) or UNCLASSIFIED))
    labels = parse_audiences(row.get("audience_labels"))
    labels = [label for label in labels if label != "Both"] + (["Students", "Faculty"] if "Both" in labels else [])
    cols[2].caption("AUDIENCE · " + (", ".join(labels) if labels else "Not specified"))
    badge, review = classification_label(row)
    cols[2].caption("CLASSIFICATION · " + badge)
    url = _text(row.get("pdf_url"))
    if url.startswith("https://"): st.link_button("Open PDF", url)
    else: st.caption("Official PDF unavailable")
    if review: st.caption("Classification is uncertain and should be checked.")
    st.markdown('<div class="notice-rule"></div>', unsafe_allow_html=True)

def _render_upcoming_dates(notices: pd.DataFrame) -> None:
    exams = notices[notices["predicted_category"].map(_text) == EXAM_CATEGORY]; upcoming = []
    for _, row in exams.iterrows(): upcoming.extend((day, row) for day, _ in parse_notice_dates(row.get("extracted_text")))
    if upcoming:
        with st.expander("Upcoming examination dates", expanded=False):
            st.caption("Dates below come from notice text. Publication dates remain separate.")
            for day, row in sorted(upcoming, key=lambda pair: pair[0]):
                st.write(f"**{day:%d %b %Y}** · {_text(row.get('original_title'))}")
                if _text(row.get("pdf_url")).startswith("https://"): st.link_button("Open official PDF", _text(row.get("pdf_url")), key=f"exam-{row['id']}-{day.isoformat()}")
def reset_profile(session_state: object) -> None:
    """Clear the session-only profile and return to the landing page."""
    for key in ("selected_audience", "programme_choice", "programme_search", "portal_page", "programme_setup"):
        session_state.pop(key, None)
    session_state["home_page"] = True


def begin_audience(session_state: object, audience: str) -> None:
    if audience not in AUDIENCES:
        raise ValueError("Choose a listed audience.")
    session_state["selected_audience"] = audience
    session_state["home_page"] = False
    session_state["programme_setup"] = audience == "Student"
    session_state["programme_choice"] = ""


def skip_programme(session_state: object) -> None:
    """Complete the student programme step from a pre-render widget callback."""
    session_state["programme_choice"] = SKIP_PROGRAMME
    session_state["programme_setup"] = False


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.markdown("""<style>
    :root{--ink:#192f40;--muted:#526777;--line:#d7e0e5;--blue:#123f5b;--paper:#fff;--canvas:#f2f5f6}
    .stApp{background:var(--canvas);color:var(--ink);font-family:'Segoe UI',Arial,sans-serif}
    [data-testid="stHeader"],#MainMenu,footer{display:none!important}
    .block-container{max-width:1180px;padding:1.15rem 2.25rem 4rem}
    h1,h2,h3,h4{color:#17384f;font-family:'Segoe UI',Arial,sans-serif;letter-spacing:-.025em;font-weight:650}h1{font-size:2.35rem!important}
    p,[data-testid="stCaptionContainer"]{color:var(--muted)}
    .masthead{display:flex;gap:.9rem;align-items:center;padding:.45rem 0 1rem;border-bottom:3px solid #b68a42;margin-bottom:1.35rem}
    .identity-mark{width:38px;height:38px;background:var(--blue);display:grid;place-items:center;font-weight:750;font-size:.74rem;color:#fff}.kicker{font-size:.69rem;text-transform:uppercase;letter-spacing:.13em;color:#536b79;font-weight:700}
    .stButton>button,.stLinkButton>a{border-radius:3px!important;font-weight:650!important;min-height:2.65rem}
    .stButton>button[kind="primary"],.stLinkButton>a{background:#123f5b!important;color:#fff!important;border:1px solid #123f5b!important}
    .stButton>button[kind="primary"] p,.stButton>button[kind="primary"] span,.stLinkButton>a p,.stLinkButton>a span{color:#fff!important}
    .stButton>button[kind="primary"]:hover,.stLinkButton>a:hover{background:#0b3047!important;border-color:#0b3047!important}
    [data-testid="stVerticalBlockBorderWrapper"]{background:var(--paper);border:1px solid var(--line)!important;border-radius:3px!important;box-shadow:none;padding:.35rem .8rem}
    [data-testid="stVerticalBlockBorderWrapper"]:hover{border-color:#9aabb5!important}
    div[data-baseweb="select"]>div,input{border-color:#bccbd3!important;border-radius:3px!important;background:#fff!important}
    .stExpander{border-color:var(--line)!important;border-radius:3px!important;background:#fff}
    [role="radiogroup"]{background:#e5ebee;padding:.3rem .55rem}
    @media(max-width:640px){.block-container{padding:1rem .8rem 2rem}h1{font-size:1.9rem!important}}
    </style>""", unsafe_allow_html=True)
    if "home_page" not in st.session_state:
        st.session_state.home_page = "selected_audience" not in st.session_state
    st.markdown('<div class="masthead"><span class="identity-mark">GGS</span><span class="kicker">Guru Gobind Singh Indraprastha University</span></div>', unsafe_allow_html=True)

    if st.session_state.home_page:
        st.markdown('<div class="kicker">UNIVERSITY COMMUNITY</div>', unsafe_allow_html=True)
        st.title("IPU Notice Navigator")
        st.write("Official university notices, gathered in one place.")
        st.markdown("### Choose your audience")
        cols = st.columns(3)
        for col, audience in zip(cols, AUDIENCES):
            label = AUDIENCE_LABELS[audience]
            col.markdown(f"**{label}**")
            if col.button(f"Continue as {label}", key=f"choose-{audience}", use_container_width=True):
                begin_audience(st.session_state, audience)
                st.rerun()
        return

    audience = st.session_state.get("selected_audience")
    if audience not in AUDIENCES:
        reset_profile(st.session_state); st.rerun()
    if st.button("Home / Change audience", key="return_home"):
        reset_profile(st.session_state); st.rerun()
    if audience == "Student" and st.session_state.get("programme_setup", False):
        st.markdown('<div class="kicker">STUDENT PORTAL</div>', unsafe_allow_html=True)
        st.title("Choose your programme")
        st.caption("This helps sort notices by relevance. You can skip this step.")
        options = [*PROGRAMMES, OTHER_PROGRAMME]
        current = st.session_state.get("programme_choice") or None
        if current not in options: current = None
        st.selectbox("Programme · type to search", options, index=None if current is None else options.index(current), placeholder="Search programmes", key="programme_choice", help="Start typing a programme name or abbreviation.")
        skip_col, continue_col = st.columns([1, 2])
        skip_col.button("Skip programme selection", key="skip_programme", on_click=skip_programme, args=(st.session_state,))
        if continue_col.button("Continue", type="primary", disabled=not st.session_state.get("programme_choice"), use_container_width=True):
            st.session_state["programme_setup"] = False
            st.rerun()
        return

    audience = st.session_state.selected_audience
    page = st.radio("Explore", ("Notices", "Syllabus"), horizontal=True, key="portal_page")
    st.markdown(f'<div class="kicker">VIEWING FOR · {AUDIENCE_LABELS[audience].upper()}</div><h1>{AUDIENCE_LABELS[audience]}</h1>', unsafe_allow_html=True)
    if page == "Syllabus":
        st.title("Syllabus directory")
        st.caption("Curated links to official GGSIPU syllabus documents. Unlisted programmes have no verified entry here.")
        entries = load_syllabus_directory(); syllabus_programmes = sorted({entry["programme"] for entry in entries}, key=str.casefold); options = ["All programmes", *syllabus_programmes]; selected = st.selectbox("Programme", options, key="syllabus_programme")
        query = st.text_input("Search syllabus documents", key="syllabus_search")
        visible = [e for e in entries if (selected == "All programmes" or e["programme"] == selected) and query.casefold() in (e["programme"]+" "+e["title"]+" "+e["academic_session"]).casefold()]
        if visible:
            st.caption(f"{len(visible)} verified syllabus documents")
            for index, entry in enumerate(visible):
                detail, action = st.columns([5, 1])
                detail.markdown(f"**{entry['title']}**")
                detail.caption(f"{entry['programme']} · {entry.get('branch', entry['programme'])} · {entry.get('scheme_label', 'Scheme')} · Session {entry['academic_session']}")
                if entry.get('availability'): detail.caption(entry['availability'])
                action.link_button("Open PDF", entry["source_url"], key=f"syllabus-pdf-{index}", use_container_width=True)
                st.markdown("<hr style='border:0;border-top:1px solid #d7e0e5;margin:.35rem 0 .8rem'>", unsafe_allow_html=True)
        else: st.info("No verified syllabus document is listed for this selection yet.")
        return

    st.markdown("### University notices")
    notices = read_notices()
    programme = ""
    if audience == "Student":
        pick = st.session_state.get("programme_choice", SKIP_PROGRAMME)
        programme = "" if pick in {SKIP_PROGRAMME, OTHER_PROGRAMME} else (canonical_programme(pick) or "")
        with st.expander("Student programme", expanded=False):
            options = programme_selector_options()
            selected = canonical_programme(pick) or pick
            if selected not in options: selected = SKIP_PROGRAMME
            st.selectbox("Programme \u00b7 type to search", options, index=options.index(selected), key="programme_choice", help="Start typing a programme name or abbreviation.")
    clear_col, left, right = st.columns([.7, 2, 1])
    if clear_col.button("Clear search", key="clear_notice_search"):
        clear_search(st.session_state); st.rerun()
    keyword = left.text_input("Search notices", placeholder="Search notice titles", key="notice_keyword", help="Results update as you type or press Enter. Search is processed locally.")
    category = right.selectbox("Category", CATEGORIES, key="notice_category")
    start_date = end_date = None
    with st.expander("Publication date", expanded=False):
        use_dates = st.checkbox("Filter by publication date", value=False)
        if use_dates:
            if st.button("Clear dates", key="clear_publication_dates"):
                st.session_state["publication_from"] = None
                st.session_state["publication_to"] = None
                st.rerun()
            cols = st.columns(2)
            start_date = cols[0].date_input("From", value=None, min_value=date(2000,1,1), max_value=date(2100,12,31), key="publication_from")
            end_date = cols[1].date_input("To", value=None, min_value=date(2000,1,1), max_value=date(2100,12,31), key="publication_to")
    if notices.empty:
        st.info("No notices are available in the local database yet.")
        return
    filtered = filter_notices(notices, audience, category, keyword, start_date, end_date, programme=programme)
    with st.container(key="notice-feed"):
        st.markdown("### Notice feed")
        st.caption(f"{len(filtered)} notices shown from {len(notices)} collected notices")
        _render_upcoming_dates(filtered)
        st.subheader("Relevant notices" if programme else "Latest notices")
        if keyword and not filtered.attrs.get("close_search_match", True):
            st.warning("No exact match found. Showing the most relevant available notices.")
        if filtered.empty:
            st.info("No notices match these filters.")
        else:
            for _, row in filtered.iterrows():
                with st.container(border=True, key=f"notice-{row['id']}"):
                    render_notice(row)
        if programme:
            other = filter_notices(notices, audience, category, keyword, start_date, end_date, programme=programme, relevance_bucket="other")
            with st.expander("Other notices ? relevance not established"):
                st.caption("Programme applicability is unknown; these notices remain accessible for review.")
                for _, row in other.iterrows():
                    with st.container(border=True, key=f"other-notice-{row['id']}"):
                        render_notice(row)

if __name__ == "__main__": main()
