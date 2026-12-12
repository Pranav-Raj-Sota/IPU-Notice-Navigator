# Manual notice annotation guide

`notice_review.csv` is a review worksheet built from notices already processed successfully and stored in the local database. The two suggested-label columns are **unverified classifier suggestions**; do not copy a suggestion into a final-label column without checking the notice title and extracted text. The extracted text is only a preview and may be incomplete, especially for OCR results. Use the linked official PDF when needed.

## Fill in the final labels

- Fill `Final category` with exactly one of: `Examinations & Datesheets`, `Academic Information`, `Holidays & Vacations`, `Events & Activities`, `Internships & Placements`, `Faculty & Administrative Notices`, or `Other / Unclassified`.
- Fill `Final audience` with one or more of `Students`, `Faculty`, `Both`, and `Administration`, separated by semicolons (for example, `Both; Administration`). Leave it blank only when the audience cannot be determined from the notice; explain uncertainty in `Review notes`.
- `Both` means the notice is intended for **both Students and Faculty**. When using `Both`, do not also include `Students` or `Faculty` for that same notice. `Administration` can be combined with any one audience choice, including `Both`.
- Record ambiguity, poor OCR, missing context, or other reasoning in `Review notes`. Keep original titles, dates, URLs, and suggestions intact so the review source remains traceable.

## Later use for training

After human review, validate that every non-empty final category is one of the allowed values and that final audience entries follow the rules above. Use only rows with completed, reviewed final labels as training examples; do not use the suggested columns as ground truth. Keep this annotated file as the reviewed source dataset, then deliberately convert its final labels into the classifier's training format. Before relying on a model trained from it, evaluate on a separate held-out set of reviewed notices and keep uncertain predictions in review. Annotation alone does not establish model accuracy.
