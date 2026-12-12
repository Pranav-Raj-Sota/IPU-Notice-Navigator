# Project Instructions

## Project goals
Build a functional, polished application that collects and organises official GGSIPU notices, circulars, examination information, datesheets, holidays and events.

## Technology
Use Python. Planned libraries include Streamlit, SQLite, scikit-learn, PyMuPDF, Tesseract OCR and FastAPI only if needed later. Prefer free and open-source tools.

## Final categories
1. Examinations & Datesheets
2. Academic Information
3. Holidays & Vacations
4. Events & Activities
5. Internships & Placements
6. Faculty & Administrative Notices

Include an internal fallback: Other / Unclassified.

Audience is a separate multi-label field: Students, Faculty, Both, Administration.

Do not create assignment or homework categories.

## Important requirements
- Preserve original official notice titles and source links.
- Never fabricate notices, dates, deadlines, extracted text or classification results.
- Distinguish publication dates from event dates and deadlines.
- Preserve links to original official PDFs.
- Handle duplicate notices.
- Support scanned PDFs through OCR in a later development stage.
- Show uncertainty when classification is unreliable.
- Do not claim unverified model accuracy.
- Keep student and faculty experiences separate in the eventual interface.

## Working rules
- Work only inside this project directory.
- Never inspect unrelated folders or personal files.
- Never access or modify GitHub.
- Never push, publish, deploy or upload anything without explicit permission.
- Never add Codex branding, AI-generated badges, watermarks or unnecessary attribution.
- Do not use paid APIs, paid services or API keys.
- Do not introduce external LLM APIs into the application.
- Do not install software globally.
- Ask before actions requiring elevated permissions or network access.
- Explain any required approval before asking for it.
- Prefer simple, maintainable code.
- Do not build features that have not been requested.
- Test every important component and report actual results honestly.

## Current development priority
Build and verify the scraper first. Do not build the complete application until the scraper has been tested against real IPU website data.
