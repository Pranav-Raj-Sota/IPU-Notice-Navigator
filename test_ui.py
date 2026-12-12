"""Offline tests for audience, programme relevance, dates and syllabus data."""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd
import app
from streamlit.testing.v1 import AppTest


def notice(i, title, program=None, category="Academic Information", published="09-12-2026", labels=("Students",)):
    return {"id": i, "original_title": title, "publication_date": published,
            "pdf_url": "https://www.ipu.ac.in/example.pdf", "extracted_text": title,
            "predicted_category": category, "audience_labels": json.dumps(labels),
            "classification_status": "classified", "classification_source": "human_reviewed_exact",
            "classification_confidence": None, "programme": program}


class NoticePortalTests(unittest.TestCase):
    def test_homepage_has_only_three_audience_choices(self):
        ui = AppTest.from_file("app.py").run()
        self.assertEqual(len(ui.button), 3)
        labels = [button.label for button in ui.button]
        self.assertEqual(labels, ["Continue as Students", "Continue as Faculty", "Continue as Administration"])
        self.assertFalse(any("Both" in text for text in labels))
        self.assertEqual([x.label for x in ui.button], ["Continue as Students", "Continue as Faculty", "Continue as Administration"])

    def test_programme_step_only_follows_student_choice(self):
        student = AppTest.from_file("app.py").run()
        student.button[0].click().run()
        self.assertFalse(any("Find a programme" in item.label for item in student.text_input))
        self.assertTrue(any("type to search" in item.label for item in student.selectbox))
        self.assertNotIn(app.SKIP_PROGRAMME, student.selectbox[0].options)
        self.assertEqual(student.selectbox[0].value, None)
        self.assertTrue(any(button.label == "Skip programme selection" for button in student.button))
        self.assertIn(app.canonical_programme("B.Tech"), {app.canonical_programme(x) for x in student.selectbox[0].options})
        for choice in ("Faculty", "Administration"):
            ui = AppTest.from_file("app.py").run()
            next(button for button in ui.button if button.label == f"Continue as {choice}").click().run()
            self.assertFalse(any("Find a programme" in item.label for item in ui.text_input))
            self.assertTrue(any(item.label == "Home / Change audience" for item in ui.button))

    def test_return_home_clears_profile_and_allows_another_audience(self):
        ui = AppTest.from_file("app.py").run()
        ui.button[0].click().run()
        ui.selectbox[0].select("Bachelor of Technology").run()
        next(button for button in ui.button if button.label == "Continue").click().run()
        self.assertEqual(ui.session_state["programme_choice"], "Bachelor of Technology")
        next(button for button in ui.button if button.label == "Home / Change audience").click().run()
        self.assertNotIn("selected_audience", ui.session_state)
        self.assertNotIn("programme_choice", ui.session_state)
        next(button for button in ui.button if button.label == "Continue as Faculty").click().run()
        self.assertEqual(ui.session_state["selected_audience"], "Faculty")
        self.assertFalse(any("Find a programme" in item.label for item in ui.text_input))

    def setUp(self):
        self.data = pd.DataFrame([
            notice(1, "B.Tech examination notice", "B.Tech"),
            notice(2, "Ph.D. examination schedule"),
            notice(3, "University-wide academic calendar"),
            notice(4, "Student notice, programme unknown"),
            notice(5, "MBA examination", "MBA"),
        ])

    def test_programme_match_general_and_unknown_are_partitioned(self):
        main = app.filter_notices(self.data, "Student", programme="B.Tech")
        self.assertEqual(set(main.id), {1, 3})
        other = app.filter_notices(self.data, "Student", programme="B.Tech", relevance_bucket="other")
        self.assertEqual(set(other.id), {4})
        self.assertNotIn(5, set(main.id) | set(other.id))

    def test_explicit_phd_notice_is_excluded_from_btech_main_feed(self):
        row = pd.DataFrame([notice(8, "Ph.D. course work examination schedule")])
        self.assertTrue(app.filter_notices(row, "Student", programme="B.Tech").empty)

    def test_unverified_stored_programme_remains_in_other_notices(self):
        row = pd.DataFrame([notice(9, "Student circular", "Unverified programme label")])
        main = app.filter_notices(row, "Student", programme="B.Tech")
        other = app.filter_notices(row, "Student", programme="B.Tech", relevance_bucket="other")
        self.assertTrue(main.empty)
        self.assertEqual(list(other.id), [9])

    def test_explicit_university_wide_notice_is_general(self):
        row = pd.DataFrame([notice(10, "University-wide student notice")])
        self.assertEqual(list(app.filter_notices(row, "Student", programme="B.Tech").id), [10])

    def test_audience_and_category_filters_apply_to_both_relevance_buckets(self):
        rows = pd.DataFrame([
            notice(11, "B.Tech student circular", "B.Tech", labels=("Students",)),
            notice(12, "Unknown student circular", labels=("Students",)),
            notice(13, "Unknown faculty circular", labels=("Faculty",)),
        ])
        main = app.filter_notices(rows, "Student", category="Academic Information", programme="B.Tech")
        other = app.filter_notices(rows, "Student", category="Academic Information", programme="B.Tech", relevance_bucket="other")
        self.assertEqual(list(main.id), [11])
        self.assertEqual(list(other.id), [12])

    def test_category_and_title_search_filters_combine_and_synonyms_rank_titles(self):
        rows = pd.DataFrame([
            notice(21, "Examination schedule for first semester", category="Examinations & Datesheets"),
            notice(22, "Academic calendar", category="Academic Information"),
            notice(23, "Holiday list for winter break", category="Holidays & Vacations"),
        ])
        result = app.filter_notices(rows, "Student", category="Examinations & Datesheets", keyword="exam dates")
        self.assertEqual(list(result.id), [21])
        self.assertTrue(result.attrs["close_search_match"])
        casefolded = app.filter_notices(rows, "Student", category="examinations & datesheets")
        self.assertEqual(list(casefolded.id), [21])
        synonym = app.filter_notices(rows, "Student", keyword="vacations")
        self.assertEqual(list(synonym.id), [23])
        missing = app.filter_notices(rows, "Student", category="Events & Activities", keyword="exam dates")
        self.assertTrue(missing.empty)
        self.assertFalse(missing.attrs["close_search_match"])

    def test_fuzzy_title_search_handles_typos_and_returns_ranked_fallback(self):
        rows = pd.DataFrame([
            notice(24, "Examination datesheet for winter semester", category="Examinations & Datesheets"),
            notice(25, "Holiday list for winter vacation", category="Holidays & Vacations"),
            notice(26, "Staff recruitment circular", category="Faculty & Administrative Notices"),
        ])
        fuzzy = app.filter_notices(rows, "Student", keyword="examinaton date shet")
        self.assertEqual(list(fuzzy.id), [24])
        fallback = app.filter_notices(rows, "Student", keyword="quantum banana")
        self.assertFalse(fallback.attrs["close_search_match"])
        self.assertLessEqual(len(fallback), 3)
        scores = [app.title_search_score(title, "quantum banana") for title in fallback.original_title]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_results_render_title_and_metadata_without_extracted_body(self):
        from unittest.mock import patch
        row = pd.Series(notice(27, "A notice title"))
        row["extracted_text"] = "SECRET EXTRACTED TEXT"
        with patch.object(app.st, "markdown") as markdown, patch.object(app.st, "columns", return_value=[type("C", (), {"caption": lambda self, value: None})() for _ in range(3)]), patch.object(app.st, "link_button"):
            app.render_notice(row)
        self.assertTrue(any("A notice title" in call.args[0] for call in markdown.call_args_list))
        self.assertFalse(any("SECRET EXTRACTED TEXT" in str(call) for call in markdown.call_args_list))

    def test_audience_heading_is_rendered_once_for_notices(self):
        ui = AppTest.from_file("app.py").run()
        ui.button[0].click().run()
        next(button for button in ui.button if button.label == "Skip programme selection").click().run()
        labels = [item.value for item in ui.markdown if "VIEWING FOR" in item.value]
        self.assertEqual(len(labels), 1)

    def test_notice_title_search_updates_live_and_shows_no_close_match_message(self):
        ui = AppTest.from_file("app.py").run()
        next(button for button in ui.button if button.label == "Continue as Faculty").click().run()
        search = next(widget for widget in ui.text_input if widget.label == "Search notices")
        search.set_value("quantum banana").run()
        self.assertTrue(any("No exact match found" in item.value for item in ui.warning))

    def test_unlabelled_audience_is_retained_but_explicit_other_audience_is_filtered(self):
        rows = pd.DataFrame([
            notice(14, "B.Tech datesheet", "B.Tech", labels=()),
            notice(15, "B.Tech faculty duty chart", "B.Tech", labels=("Faculty",)),
        ])
        result = app.filter_notices(rows, "Student", programme="B.Tech")
        self.assertEqual(list(result.id), [14])

    def test_skip_programme_keeps_general_audience_feed(self):
        result = app.filter_notices(self.data, "Student")
        self.assertEqual(set(result.id), {1, 2, 3, 4, 5})

    def test_search_and_optional_open_date_filters(self):
        all_rows = app.filter_notices(self.data, "Student", keyword="calendar")
        self.assertEqual(list(all_rows.id), [3])
        early = app.filter_notices(self.data, "Student", start_date=date(2026, 12, 1), end_date=date(2026, 12, 4))
        self.assertTrue(early.empty)
        later = app.filter_notices(self.data, "Student", start_date=date(2026, 12, 5), end_date=date(2026, 12, 12))
        self.assertEqual(len(later), 5)

    def test_search_clear_resets_session_value(self):
        state = {"notice_keyword": "physics"}; app.clear_search(state)
        self.assertEqual(state["notice_keyword"], "")

    def test_native_programme_selector_keeps_skip_optional_and_aliases(self):
        initial = app.programme_options_for_query("")
        self.assertEqual(initial[0], app.SKIP_PROGRAMME)
        self.assertIn(app.SKIP_PROGRAMME, app.programme_selector_options())
        self.assertTrue(any(app.canonical_programme(option) == app.canonical_programme("B.Tech") for option in app.programme_selector_options()))
        self.assertEqual(app.canonical_programme("BTech"), app.canonical_programme("B.Tech"))

    def test_all_nine_category_choices_remain_available(self):
        self.assertEqual(len(app.CATEGORIES) - 1, 9)  # Exclude the All Notices filter entry.
        self.assertIn("Admissions & Counselling", app.CATEGORIES)
        self.assertIn("Campus & University Operations", app.CATEGORIES)

    def test_database_notices_are_all_readable(self):
        notices = app.read_notices()
        self.assertEqual(len(notices), 575)

    def test_postgres_read_is_opt_in_and_does_not_replace_sqlite_default(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {"IPU_NOTICE_STORAGE": "postgres"}), patch(
            "postgres_storage.read_notices", return_value=[]
        ) as read_postgres:
            self.assertTrue(app.read_notices().empty)
        read_postgres.assert_called_once_with()

    def test_reviewed_provenance_is_preserved(self):
        self.assertEqual(app.classification_label(pd.Series(notice(1, "title"))), ("Human reviewed", False))

    def test_syllabus_directory_load_and_url_validation(self):
        entries = app.load_syllabus_directory()
        self.assertEqual(len(entries), 29)
        self.assertTrue(all(entry["source_url"].startswith(("https://www.ipu.ac.in/", "https://ipu.ac.in/")) for entry in entries))
        old = [entry for entry in entries if entry.get("scheme_label") == "Older scheme" and entry.get("branch", "").startswith("Computer Science")]
        self.assertTrue(old)
        self.assertTrue(all(entry.get("applicable_batches") and entry.get("available_semesters") for entry in old))
        self.assertTrue(any("except Computer Science" in entry.get("branch", "") and "2021-22" in entry["academic_session"] for entry in entries))
        self.assertTrue(any(entry.get("scheme_label") == "Revised scheme" for entry in entries))
        mait_btech = [entry for entry in entries if entry.get("mait_applicability_source_url")]
        self.assertEqual(len(mait_btech), 1)
        self.assertIn("2025-26", mait_btech[0]["applicable_batches"])
        self.assertIn("affiliated", mait_btech[0]["branch"].casefold())
        mait_mirrors = [entry for entry in entries if entry.get("mait_mirror_url")]
        self.assertTrue(any("AI__DS" in entry["mait_mirror_url"] for entry in mait_mirrors))
        self.assertTrue(all(app._official_syllabus_url(entry["mait_mirror_url"]) for entry in mait_mirrors))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "syllabus.json"
            valid = {"entries": [{"programme": "B.Tech", "title": "Syllabus", "academic_session": "2025-26", "source_url": "https://www.ipu.ac.in/example.pdf", "listing_url": "https://www.ipu.ac.in/syllabus.php"}]}
            path.write_text(json.dumps(valid), encoding="utf-8")
            self.assertEqual(len(app.load_syllabus_directory(path)), 1)
            path.write_text(json.dumps({"entries": [{"programme": "B.Tech", "title": "Syllabus", "academic_session": "2025-26", "source_url": "https://example.org/file.pdf", "listing_url": "https://www.ipu.ac.in/syllabus.php"}]}), encoding="utf-8")
            with self.assertRaises(ValueError): app.load_syllabus_directory(path)

    def test_syllabus_navigation_opens_directory_and_can_return_to_notices(self):
        ui = AppTest.from_file("app.py").run()
        ui.button[1].click().run()
        ui.radio[0].set_value("Syllabus").run()
        self.assertTrue(any("Syllabus directory" in item.value for item in ui.title))
        self.assertEqual(len(app.load_syllabus_directory()), 29)
        self.assertTrue(all(entry["source_url"].startswith("https://") for entry in app.load_syllabus_directory()))
        ui.radio[0].set_value("Notices").run()
        self.assertTrue(any("Notice feed" in item.value for item in ui.markdown))


if __name__ == "__main__": unittest.main()
