# Daily notice updates

The updater reads the official GGSIPU general notices, examination notices and datesheet pages, then imports new PDFs and classifies only rows that are still pending. Existing notice URLs are deduplicated in SQLite. Reviewed and already classified records are not reclassified. Scrape failures and individual PDF processing errors are appended to `data/notice_update.log`.

## Set up on Windows

1. Open PowerShell in this project directory.
2. Run `.\setup_daily_update_task.ps1` (optionally pass `-StartTime "08:30"`).
3. Confirm the task in Task Scheduler under **Task Scheduler Library**. It runs as the current Windows user and uses the project's `.venv` Python.

To test a run manually, use `.venv\Scripts\python.exe -m daily_update`. The computer must be on and connected to the network for a scheduled run; a missed run starts when the computer becomes available. The app itself does not need to be open.
