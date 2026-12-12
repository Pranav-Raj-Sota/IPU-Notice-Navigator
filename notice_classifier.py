"""Small local TF-IDF classifiers; seed examples are illustrative, not evaluated."""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer

CATEGORIES = (
    "Examinations & Datesheets", "Admissions & Counselling", "Academic Information", "Holidays & Vacations",
    "Events & Activities", "Internships & Placements", "Faculty & Administrative Notices",
    "Campus & University Operations", "Other / Unclassified",
)
FALLBACK = "Other / Unclassified"
AUDIENCES = ("Students", "Faculty", "Both", "Administration")
SEED_PATH = Path(__file__).resolve().parent / "classification_seed.csv"
REVIEW_PATH = Path(__file__).resolve().parent / "data" / "notice_review.csv"
RULE_CATEGORIES = (
    (FALLBACK, re.compile(
        r"\b(usict grcc report\s*&\s*data|"
        r"report on dbt agricultural research project: potato disease survey)\b", re.I,
    )),
    # These content patterns require explicit research project reporting or
    # student aid scheme context, avoiding generic finance/admin mentions.
    ("Admissions & Counselling", re.compile(
        r"\b(?:student.{0,50}(?:financial assistance|scholarship).{0,100}(?:application|scheme|ews|economically weaker)|"
        r"(?:financial assistance|scholarship).{0,100}(?:student|application|ews|economically weaker)|"
        r"ews.{0,80}(?:scheme|scholarship|financial assistance)|"
        r"economically weaker section.{0,80}(?:scheme|scholarship|financial assistance))\b", re.I,
    )),
    ("Academic Information", re.compile(
        r"\b(?:research project.{0,80}(?:report|progress report)|"
        r"(?:report|progress report).{0,80}research project)\b", re.I,
    )),
    # Specific title patterns derived from the remaining review set. Keep these
    # ahead of the older broad vocabulary rules so context controls the result.
    ("Admissions & Counselling", re.compile(
        r"\b(PET.{0,60}exemption|exemption.{0,60}PET|documents? for claiming exemption from .*entrance test|"
        r"post[- ]graduate (?:ayurveda|homeopathy) courses?|refund order|"
        r"cut[- ]?off report|cutoff report|cuttoff report|merit(?: list| in)|vacant[- ]seat (?:status|application|applications)|"
        r"vacant seats? (?:status|application|applications)|(?:round|round[- ]?0?\d+)\s*0?\d{1,2}.*(?:admission|seat|code)|"
        r"(?:admission|seat|code).*\bround\s*0?\d{1,2}\b|inviting (?:physical )?applications? for .* seats?)\b", re.I,
    )),
    ("Faculty & Administrative Notices", re.compile(
        r"\b(extend the period of empanelment of .*diagnostic cent(?:re|er)s?|"
        r"(?:university|dhe) share payable by .* colleges|"
        r"result of non[- ]teaching post|"
        r"pleased to constitute a mental health and well[- ]being (?:monitoring )?(?:centre|center|committee)|"
        r"(?:re[- ]?constitute|reconstitute) the student grievance redressal committee|"
        r"pwd scholarship committee|acceptance of gifts|"
        r"annual performance appraisal|\bapar\b|career advancement scheme|\bcas\b.{0,30}\bpromotion|"
        r"result of post[- ]doctoral fellow|interview for the selection of post[- ]doctoral fellow|"
        r"promotion.{0,30}\bcas\b|result of (?:non[- ]teaching|teaching) post|"
        r"(?:document verification|interview|recruitment|appointment|selection) for the post of|"
        r"order to (?:prof\.|dr\.|assign the charge|hold the charge)|charge of .* campus|"
        r"constitution of .*\b(?:committee|committees|squad|squads)\b|reconstitut(?:e|ion).*committee|"
        r"committee.{0,30}(?:constitution|reconstitution)|list of employees .* completed .* years of service)", re.I,
    )),
    ("Examinations & Datesheets", re.compile(
        r"\b(result of ph\.d\.?\s*\(course work|result of (?:md|ms|b\.|bsc|m\.|ph\.d\.?)[\w./()& -]{0,80}"
        r"(?:examinations?|exam\b|annual|semester|part[- ]?[ivx0-9]+|\d+(?:st|nd|rd|th) annual)|"
        r"result of (?!.*\b(?:post[- ]doctoral fellow|office bearers?|student'?s council)\b)[\w./()& -]{1,80}\b(?:examinations?|exam\b)\b|"
        r"result for (?:md|ms|b\.|bsc|m\.|ph\.d\.?)\b|"
        r"rechecking|re[- ]?evaluation|certified cop(?:y|ies)|inspection and certified copy|"
        r"(?:revised |rescheduled |re-scheduled )?(?:schedule|datesheet|date sheet) of .*\b(?:exam|examination)\b|"
        r"minor exam at|postponement and revised schedule of .*examinations?)\b", re.I,
    )),
    ("Academic Information", re.compile(
        r"\b(ph\.?d\.? notification|notification of .*ph\.?d|award(?:ing)? (?:of )?(?:doctor of philosophy|ph\.?d)|"
        r"award degree of ph\.?d|award of doctor of philosophy|"
        r"award of ph\.?d degree|to award (?:of )?ph\.?d|ph\.?d degree|"
        r"intellectual property|academic polic(?:y|ies)|guidelines? for .*academic|"
        r"cancellation of registration in ph\.?d|withdrawal from ph\.?d programme|"
        r"notice of viva voce)", re.I,
    )),
    ("Events & Activities", re.compile(
        r"\b(call for papers|scifinder training|sci finder training|"
        r"tie talks|alumni entrepreneurial talk|ctsm poster|"
        r"invitation of applications from students .* joining the .*functional teams|"
        r"recruitment for .*club|special intensive revision .*electoral roll|"
        r"guest lecture|technical fest|annual technical fest|call for participation|"
        r"student'?s? clubs?|literary club|office bearers of .*club|student'?s council|"
        r"alumni (?:activities|association|cell|coordinators?|guest lecture)|"
        r"university alumni cell.*(?:meeting|activities|roadmap)|interaction meeting with .*alumni|"
        r"awareness (?:week|drive|campaign)|vigilance awareness|walkathon|sports meet|"
        r"e[- ]waste collection drive|session on adopt healthy lifestyles|invitation for student members|"
        r"group photograph|scheduled of group photograph|group photograph for)", re.I,
    )),
    ("Holidays & Vacations", re.compile(
        r"\b(advisory .* on occasion of (?:diwali|holi|eid|christmas)|"
        r"on occasion of (?:diwali|holi|eid|christmas).{0,40}advisory)\b", re.I,
    )),
    ("Campus & University Operations", re.compile(
        r"\b(suspension of .*classes|suspension of classes|suspended classes|classes during .*sport meet|"
        r"launch of .*portal|portal launch|change in nomenclature|establishment of .*centre|"
        r"centralised routing|routing of .*application|advisory for .*employees.*residents|"
        r"extension of .*portal|extension of .*last date for submission of online application on .*portal)", re.I,
    )),
    ("Admissions & Counselling", re.compile(
        r"\b(admissions?|counselling|counseling|neet(?:\s+ug)?|cut[- ]?off report|cutoff report|"
        r"allotment of (?:a )?(?:candidate|seat)|merit list|seat matrix|vacant seats|seat status|"
        r"choice filling|spot round|stray round|sliding round|admitted during|admission schedule|"
        r"schedule of activities)\b", re.I,
    )),
    ("Campus & University Operations", re.compile(
        r"\b(security services?|parking space|parking instructions|vehicle parking|monthly services? of lifts?|"
        r"internet services? (?:will remain )?temporarily unavailable|power shutdown|water supply|"
        r"shutdown of (?:electrical )?supply|(?:interruption|interruption for .* minutes?) of .*power supply|"
        r"repair and maintenance|maintenance of .* (?:lift|elevator|furniture)|maintenance|photocopier machines|"
        r"psychologist on|availability of .*psychologist|gynecologist|ambulance|entry\s*(?:&|and)\s*exit instructions|"
        r"safety and security in and around)\b", re.I,
    )),
    ("Examinations & Datesheets", re.compile(
        r"\b(examinations?|datesheet|date sheet|admit card|practical exam|result(?:s)? of (?:the )?(?:exam|examination)|"
        r"rechecking|re[- ]?evaluation|supplementary|mercy chance|revised (?:exam(?:ination)?|schedule|time table)|"
        r"instructions? for students appearing|end[- ]term|oral examination|certified copy of .* exam)\b", re.I,
    )),
    ("Faculty & Administrative Notices", re.compile(
        r"\b(ordinance|policy(?: framework| guidelines)?|constitution of (?:the )?.{0,50}(?:committee|board|council|squad)|"
        r"committee reconstitution|administrative order|office order|governance|board of management|"
        r"agenda item|result of (?:teaching|non[- ]teaching) post|result of .* recruitment|employment result)\b", re.I,
    )),
    ("Academic Information", re.compile(
        r"\b(research journal|research project|research through .* journals|frgst project|"
        r"fellowships?|fellowship guidelines|research scholars?)\b", re.I,
    )),
    ("Holidays & Vacations", re.compile(r"\b(public holiday|holiday|vacation|winter break|summer break|university shall remain closed)\b", re.I)),
    ("Events & Activities", re.compile(
        r"\b(university teams?|university team|selection trials?|inter[- ]university|inter[- ]collegiate|"
        r"championships?|sports cup|sports meet|athletics|badminton|basketball|kabaddi|cricket|chess|"
        r"volleyball|table tennis|tug of war|gatka|cross country|conference|seminar|workshop|webinar|"
        r"festival|cultural|inauguration|convocation|celebration)\b", re.I,
    )),
    ("Academic Information", re.compile(r"\b(syllabus|academic calendar|academic session|curriculum|course registration|teaching schedule|semester registration|research)\b", re.I)),
    ("Internships & Placements", re.compile(r"\b(placement|campus recruitment|internship|job fair|recruitment drive|employment opportunity)\b", re.I)),
    ("Faculty & Administrative Notices", re.compile(r"\b(faculty|staff|administrative|recruitment of|recruitment process|employment|office order|meeting of|pay scale|service rules)\b", re.I)),
)

CATALOGUE_PATH = Path(__file__).resolve().parent / "data" / "programme_catalogue.json"


def _programme_patterns(path: Path = CATALOGUE_PATH):
    """Load explicit canonical names and aliases; longest mentions win."""
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("selectable_programmes", []) + data.get("pending_verification", [])
    found = []
    for item in items:
        canonical = item.get("canonical_name", "")
        for name in [canonical, *item.get("aliases", [])]:
            if name.strip():
                words = re.escape(name.strip()).replace(r"\ ", r"\s+")
                found.append((re.compile(r"(?<!\w)" + words + r"(?!\w)", re.I), canonical, len(name)))
    return sorted(found, key=lambda x: x[2], reverse=True)


_PROGRAMME_PATTERNS = _programme_patterns()


class _LocalAudienceModel:
    """Independent local binary models; constant labels need no fabricated rows."""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.models = []
        self.constants = []

    def fit(self, texts, targets):
        matrix = self.vectorizer.fit_transform(texts)
        self.models, self.constants = [], []
        for index in range(targets.shape[1]):
            values = targets[:, index]
            classes = set(values.tolist())
            if len(classes) == 1:
                self.models.append(None)
                self.constants.append(float(next(iter(classes))))
            else:
                model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
                model.fit(matrix, values)
                self.models.append(model)
                self.constants.append(None)
        return self

    def predict_proba(self, texts):
        matrix = self.vectorizer.transform(texts)
        columns = []
        for model, constant in zip(self.models, self.constants):
            if model is None:
                columns.append([constant] * matrix.shape[0])
            else:
                positive_column = list(model.classes_).index(1)
                columns.append(model.predict_proba(matrix)[:, positive_column])
        return list(map(list, zip(*columns)))


@dataclass(frozen=True)
class Prediction:
    category: str
    audience_labels: tuple[str, ...]
    confidence: float | None
    review_required: bool
    source: str


@dataclass(frozen=True)
class NoticeMetadata:
    institute_name: str | None = None
    department: str | None = None
    programme: str | None = None
    institute_scope: str = "unknown"


# These programme names are present explicitly in the project's existing
# reviewed notice titles/text. Keep this small until a verified catalogue exists.
_GENERAL_NOTICE = re.compile(
    r"\b(university[- ]wide|all (?:students|faculty|employees|affiliated colleges|affiliated institutes)|"
    r"across all affiliated (?:colleges|institutes)|entire university|general notice)\b", re.I,
)

# A recruitment result is administrative even when its title also uses the
# word "result". Keep this distinct from academic examination results.
_NON_TEACHING_RECRUITMENT_RESULT = re.compile(
    r"\b(?:(?:result|results|selection result|selected candidates?)\b.{0,100}"
    r"\b(?:non[- ]teaching|assistant librarian)\b|"
    r"\b(?:non[- ]teaching|assistant librarian)\b.{0,100}"
    r"\b(?:recruitment|appointment|selection|result|results|post)\b)", re.I,
)

# Generic report titles can be classified from extracted content when it
# explicitly identifies a research project. Keep the title signal broad only
# for report-style notices, and require the project wording in the body.
_RESEARCH_PROJECT_REPORT = re.compile(r"\b(?:report|data)\b", re.I)
_EXPLICIT_RESEARCH_PROJECT = re.compile(r"\bresearch project\b", re.I)


def _audience_labels(title: str, body: str) -> tuple[str, ...]:
    text = f"{title}\n{body}"
    students = re.search(r"\b(students?|pupils?|candidates?)\b", text, re.I) is not None
    faculty = re.search(r"\b(faculty|faculties|teachers?|teaching staff|professors?)\b", text, re.I) is not None
    administration = re.search(r"\b(administration|administrative staff|registrar|deans?|principals?|officials?)\b", text, re.I) is not None
    if re.search(r"\b(all stakeholders|students? and (?:faculty|staff)|faculty and students?)\b", text, re.I):
        return ("Both",)
    labels = []
    if students: labels.append("Students")
    if faculty: labels.append("Faculty")
    if administration: labels.append("Administration")
    return tuple(labels)


def normalize_title(title: str) -> str:
    """Normalize harmless title differences without changing punctuation or words."""
    normalized = unicodedata.normalize("NFC", title or "")
    return " ".join(normalized.split()).casefold()


def load_seed(path: Path = SEED_PATH):
    """Read the small, hand-authored seed; it is not a measured training corpus."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(row["category"] not in CATEGORIES for row in rows):
        raise ValueError("Seed data must contain examples for the agreed categories.")
    texts = [row["text"] for row in rows]
    categories = [row["category"] for row in rows]
    audiences = [tuple(label.strip() for label in row["audience_labels"].split(";") if label.strip()) for row in rows]
    if any(label not in AUDIENCES for labels in audiences for label in labels):
        raise ValueError("Seed data contains an unknown audience label.")
    return texts, categories, audiences


def load_reviewed_examples(seed_path: Path = SEED_PATH, review_path: Path = REVIEW_PATH):
    """Join human-reviewed labels to seed titles; only exact normalized titles qualify."""
    seed_texts, seed_categories, _ = load_seed(seed_path)
    seed_by_title: dict[str, tuple[str, str]] = {}
    for title, category in zip(seed_texts, seed_categories):
        key = normalize_title(title)
        previous = seed_by_title.get(key)
        if previous and previous != (title, category):
            raise ValueError(f"Seed contains colliding normalized titles: {title!r}")
        seed_by_title[key] = (title, category)

    try:
        with review_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required_columns = {"Original notice title", "Final category", "Final audience"}
            if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
                raise ValueError("Review data is missing required columns.")
            rows = list(reader)
    except FileNotFoundError:
        return {}

    if any(None in row for row in rows):
        raise ValueError("Review data contains a row with more fields than its header.")
    lookup: dict[str, tuple[str, tuple[str, ...]]] = {}
    for row in rows:
        title = row.get("Original notice title", "")
        category = (row.get("Final category") or "").strip()
        audience_text = (row.get("Final audience") or "").strip()
        if not title or not category or not audience_text:
            continue
        key = normalize_title(title)
        seed_match = seed_by_title.get(key)
        if seed_match is None:
            continue
        if category not in CATEGORIES or category != seed_match[1]:
            raise ValueError(f"Reviewed category does not match seed category for {title!r}")
        labels = tuple(label.strip() for label in audience_text.split(";") if label.strip())
        if not labels or any(label not in AUDIENCES for label in labels):
            raise ValueError(f"Invalid reviewed audience labels for {title!r}")
        previous = lookup.get(key)
        value = (category, labels)
        if previous is not None and previous != value:
            raise ValueError(f"Conflicting reviewed labels for normalized title {title!r}")
        lookup[key] = value
    return lookup


class NoticeClassifier:
    def __init__(self, seed_path: Path = SEED_PATH, review_path: Path = REVIEW_PATH):
        texts, categories, audiences = load_seed(seed_path)
        self.reviewed_examples = load_reviewed_examples(seed_path, review_path)
        self.category_model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0),
        ).fit(texts, categories)
        self.audience_binarizer = MultiLabelBinarizer(classes=AUDIENCES)
        targets = self.audience_binarizer.fit_transform(audiences)
        self.audience_model = _LocalAudienceModel().fit(texts, targets)

    @staticmethod
    def extract_metadata(title: str, extracted_text: str = "") -> NoticeMetadata:
        """Extract only explicit metadata; this does not use the ML models.

        The local project data does not establish a complete, reliable institute
        catalogue, so institute matching is intentionally left unimplemented.
        Department values are copied only from an explicit “Department of …”
        phrase; no department aliases or names are guessed.
        """
        text = f"{title or ''}\n{extracted_text or ''}"
        scope = "unknown"
        if _GENERAL_NOTICE.search(text):
            scope = "university_wide"

        department = None
        department_match = re.search(
            r"\bDepartment\s+of\s+([A-Z][A-Za-z&().'/-]*(?:\s+[A-Z][A-Za-z&().'/-]*){0,5})",
            text,
        )
        if department_match:
            department = department_match.group(1).strip()

        programme = None
        for pattern, canonical_name, _length in _PROGRAMME_PATTERNS:
            if pattern.search(text):
                programme = canonical_name
                break
        return NoticeMetadata(department=department, programme=programme, institute_scope=scope)

    def predict(self, title: str, extracted_text: str = "") -> Prediction:
        text = (title or "").strip()
        if not text:
            return Prediction(FALLBACK, (), 0.0, True, "rule_fallback")
        reviewed = self.reviewed_examples.get(normalize_title(text))
        if reviewed is not None:
            category, labels = reviewed
            return Prediction(category, labels, None, False, "human_reviewed_exact")
        body = " ".join((extracted_text or "").split())[:5000]
        combined = f"{text}\n{text}\n{text}\n{text}\n{body}"
        # Require both a result/selection signal and an explicit non-teaching
        # or Assistant Librarian context. Check title and extracted PDF text.
        # A student examination result alone cannot satisfy this rule.
        if (_NON_TEACHING_RECRUITMENT_RESULT.search(text)
                or _NON_TEACHING_RECRUITMENT_RESULT.search(body)):
            labels = _audience_labels(text, body)
            return Prediction("Faculty & Administrative Notices", labels, 0.92, False, "rule")
        if _RESEARCH_PROJECT_REPORT.search(text) and _EXPLICIT_RESEARCH_PROJECT.search(body):
            labels = _audience_labels(text, body)
            return Prediction("Academic Information", labels, 0.78, False, "rule")
        # Explicit content rules can be corroborated across title and PDF text.
        # Evaluate them together so generic mentions (for example, "research")
        # do not make a clear project report appear ambiguous.
        fallback_pattern = RULE_CATEGORIES[0][1]
        if fallback_pattern.search(text) or fallback_pattern.search(body):
            labels = _audience_labels(text, body)
            return Prediction(FALLBACK, labels, 0.92 if fallback_pattern.search(text) else 0.78, False, "rule")
        for category, pattern in RULE_CATEGORIES[1:3]:
            if pattern.search(text) or pattern.search(body):
                labels = _audience_labels(text, body)
                return Prediction(category, labels, 0.92 if pattern.search(text) else 0.78, False, "rule")
        for category, pattern in RULE_CATEGORIES:
            # A title signal is decisive; body-only signals need corroboration.
            if pattern.search(text):
                labels = _audience_labels(text, body)
                return Prediction(category, labels, 0.92, False, "rule")
        body_hits = [category for category, pattern in RULE_CATEGORIES if pattern.search(body)]
        if len(body_hits) == 1:
            labels = _audience_labels(text, body)
            return Prediction(body_hits[0], labels, 0.78, False, "rule")
        probabilities = self.category_model.predict_proba([combined])[0]
        order = probabilities.argsort()[::-1]
        confidence = float(probabilities[order[0]])
        margin = confidence - float(probabilities[order[1]]) if len(order) > 1 else confidence
        predicted = str(self.category_model.classes_[order[0]])
        uncertain = confidence < 0.70 or margin < 0.20
        category = FALLBACK if uncertain else predicted
        labels = _audience_labels(text, body)
        if not labels:
            audience_probabilities = self.audience_model.predict_proba([combined])[0]
            labels = tuple(label for label, probability in zip(self.audience_binarizer.classes_, audience_probabilities)
                           if float(probability) >= 0.68)
        return Prediction(category, labels, confidence, uncertain, "ml")
