# Milestone 3: storage and initial classification

## Local workflow

From the project folder, run these commands when you want to fetch and process current official notices:

```powershell
python scrape_notices.py
python notice_store.py init
python notice_store.py import
python notice_store.py classify
```

`scrape_notices.py` fetches the official notice listing and updates `data/notices.csv`. The import step reads that CSV and downloads PDFs only into memory through `pdf_processor.process_pdfs`; no PDF files are saved. Import also keeps rows whose PDF URL or publication date was absent in the CSV. Rows without URLs are stored with `no_pdf_url` status and are not fetched. `data/notices.db` stores the notice metadata, extracted text, processing result and classification fields. A normalized official PDF URL is the deduplication key; rows with no URL use their unchanged CSV title/date/source values as an internal identity.

For an offline run using the CSV already present, omit the scrape command:

```powershell
python notice_store.py init
python notice_store.py import
python notice_store.py classify
```

`python notice_store.py run` performs import and classification together. `python notice_store.py import --help` and the equivalent command help show path overrides.

## Classifier limits

`classification_seed.csv` is a small, manually written set of 21 examples (three per category). It exists only to exercise the initial TF-IDF and logistic-regression pipeline and provide a starting point for review. It is not a representative dataset and has not been evaluated; no accuracy claim is made. The reported confidence is the classifier's top class probability, not a calibrated measure of correctness. Low confidence, a close top-two category score, and empty text use `Other / Unclassified` and set `classification_status` to `review`. Audience labels are stored separately as a JSON multi-label list. Add reviewed, representative examples and evaluate on held-out labelled notices before relying on these predictions.

The scraper was left unchanged. No OCR changes were made; the existing PDF processor's current digital-text/OCR behavior and statuses are stored as returned.
