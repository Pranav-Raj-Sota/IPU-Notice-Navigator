import csv
import tempfile
import unittest
from pathlib import Path

from notice_classifier import CATEGORIES, FALLBACK, NoticeClassifier, load_seed


class DeterministicClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = NoticeClassifier()

    def test_missing_review_csv_is_optional(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_review = Path(directory) / "notice_review.csv"
            classifier = NoticeClassifier(review_path=missing_review)
        self.assertEqual(classifier.reviewed_examples, {})

    def test_existing_review_csv_is_loaded(self):
        seed_texts, seed_categories, _ = load_seed()
        title, category = seed_texts[0], seed_categories[0]
        with tempfile.TemporaryDirectory() as directory:
            review_path = Path(directory) / "notice_review.csv"
            with review_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=("Original notice title", "Final category", "Final audience"))
                writer.writeheader()
                writer.writerow({"Original notice title": title, "Final category": category, "Final audience": "Students"})
            classifier = NoticeClassifier(review_path=review_path)
        self.assertEqual(classifier.reviewed_examples[title.casefold()], (category, ("Students",)))

    def test_malformed_existing_review_csv_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            review_path = Path(directory) / "notice_review.csv"
            review_path.write_text("wrong,columns\nvalue,value\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                NoticeClassifier(review_path=review_path)

    def test_rules_cover_each_category(self):
        examples = {
            "Examinations & Datesheets": "Revised datesheet for semester examination",
            "Academic Information": "Academic calendar for the new session",
            "Holidays & Vacations": "University holiday on Monday",
            "Events & Activities": "Workshop on research methods",
            "Internships & Placements": "Campus placement recruitment drive",
            "Faculty & Administrative Notices": "Faculty meeting notice",
            "Admissions & Counselling": "Admission counselling schedule",
            "Campus & University Operations": "Power shutdown in campus",
        }
        self.assertEqual(CATEGORIES, (
            "Examinations & Datesheets", "Admissions & Counselling", "Academic Information",
            "Holidays & Vacations", "Events & Activities", "Internships & Placements",
            "Faculty & Administrative Notices", "Campus & University Operations", "Other / Unclassified",
        ))
        for expected, title in examples.items():
            with self.subTest(category=expected):
                result = self.classifier.predict(title)
                self.assertEqual(result.category, expected)
                self.assertFalse(result.review_required)
        self.assertEqual(self.classifier.predict("Unrecognisable title qzxv").category, FALLBACK)

    def test_audience_requires_explicit_signal(self):
        self.assertEqual(self.classifier.predict("Examination schedule for students").audience_labels, ("Students",))
        self.assertEqual(self.classifier.predict("Faculty workshop").audience_labels, ("Faculty",))
        self.assertEqual(self.classifier.predict("Students and faculty workshop").audience_labels, ("Both",))
        self.assertEqual(self.classifier.predict("Workshop announced").audience_labels, ())

    def test_catalogue_alias_and_unrelated_mention(self):
        metadata = self.classifier.extract_metadata("B.Tech. students: examination schedule")
        self.assertEqual(metadata.programme, "Bachelor of Technology")
        unrelated = self.classifier.extract_metadata("The word technology appears in this notice")
        self.assertIsNone(unrelated.programme)

    def test_university_wide_signal(self):
        metadata = self.classifier.extract_metadata("General notice applicable university-wide")
        self.assertEqual(metadata.institute_scope, "university_wide")

    def test_ambiguous_notice_is_flagged_for_review(self):
        result = self.classifier.predict("Important notice regarding arrangements")
        self.assertTrue(result.review_required)

    def test_title_outweighs_long_noisy_pdf_body(self):
        body = ("OCR qzxv random noise unrelated paragraph. " * 800) + "Workshop registration details"
        result = self.classifier.predict("Workshop on research methods", body)
        self.assertEqual(result.category, "Events & Activities")
        self.assertEqual(result.audience_labels, ())

    def test_remaining_review_patterns(self):
        examples = {
            "Events & Activities": [
                "GGSIP University Team for AIU North Zone Inter-University Women's Basketball Championship",
                "Selection Trials for GGSIP University Men's Table Tennis Team",
                "Schedule and Instructions for Participation in 21st GGSIPU Inter-Collegiate Chess Championship",
            ],
            "Admissions & Counselling": [
                "Cutoff Report of MBBS (NEET) Round-3",
                "NEET UG 2026 Schedule of Activities for Round 03",
                "MBBS Tentative Vacant Seat Status for Special Stray Round",
                "CUET Merit List for B.Ed Special Education",
            ],
            "Examinations & Datesheets": [
                "Instructions for students appearing in end-term examinations",
                "Rechecking of Result of MBA End Term Exam with NO CHANGE",
                "Result of M.Pharm supplementary examinations",
                "Grant of Mercy chance to students under Ordinance 10",
                "Postponement and Revised Schedule of End Term Theory Examinations",
            ],
            "Faculty & Administrative Notices": [
                "Notification regarding new Ordinance 39 of the University",
                "Constitution of Anti Ragging Committee for the University",
                "Policy Framework for Recognition of Distinguished Alumni",
                "Result of Teaching post of Assistant Professor",
            ],
            "Academic Information": [
                "Enhancing Research through IOP Science Journals",
                "Purchase of Equipment under FRGST Project",
                "Arrears of Fellowship given to Ph.D. research scholars",
            ],
            "Campus & University Operations": [
                "Shutdown of electrical supply and Centralised Air Conditioners",
                "Notice regarding a short period of interruption of power supply",
                "Repair and maintenance of furniture items at Dwarka Campus",
            ],
        }
        self.assertEqual(len(CATEGORIES), 9)
        for expected, titles in examples.items():
            for title in titles:
                with self.subTest(category=expected, title=title):
                    result = self.classifier.predict(title)
                    self.assertEqual(result.category, expected)
                    self.assertEqual(result.source, "rule")
                    self.assertFalse(result.review_required)

    def test_genuinely_ambiguous_review_title_keeps_fallback(self):
        result = self.classifier.predict("Notice regarding important matter for information")
        self.assertEqual(result.category, FALLBACK)
        self.assertTrue(result.review_required)

    def test_remaining_notice_content_rules(self):
        examples = [
            ("Admissions & Counselling", "Notice regarding submission of documents for exemption from PET, USE",
             "Supporting documents for claiming exemption from Ph.D. Entrance Test for admission."),
            ("Admissions & Counselling", "Important notice for Post Graduate Ayurveda Courses and Post Graduate Homeopathy Courses",
             "Roster point and counselling for admission on institutional quota seats."),
            ("Faculty & Administrative Notices", "Regarding extension of empanelment",
             "Extend the period of empanelment of the diagnostic centres on existing terms."),
            ("Faculty & Administrative Notices", "University/DHE share payable by affiliated colleges",
             "University/DHE Share for the academic year is due from affiliated colleges."),
            ("Faculty & Administrative Notices", "Result of Non-Teaching Post of Assistant Librarian",
             "Result of non-teaching post; date of interview and selected candidate."),
            ("Faculty & Administrative Notices", "Order constituting Mental Health and Well-Being Centre",
             "Competent Authority is pleased to constitute a Mental Health and Well-Being Centre."),
            ("Faculty & Administrative Notices", "Notification for PwD Scholarship committee meeting",
             "Persons with Disability Scholarship Committee has been constituted."),
            ("Faculty & Administrative Notices", "Re-constitute the Student Grievance Redressal Committee",
             "Order to re-constitute the Student Grievance Redressal Committee."),
            ("Events & Activities", "Call for Papers - Winter 2026",
             "Indraprastha Law Review invites submissions for its forthcoming issue."),
            ("Events & Activities", "Onsite CAS SciFinder Training at UIRC",
             "Invites faculty members, research scholars and students to join onsite CAS SciFinder Training."),
            ("Admissions & Counselling", "BMS Refund Order",
             "Refund Order with CET application numbers and amounts to be refunded."),
            ("Admissions & Counselling", "Inviting applications for financial assistance under EWS Scheme",
             "Students may apply for financial assistance under the Economically Weaker Section scheme."),
            ("Other / Unclassified", "USICT GRCC Report & Data",
             "Administrative report with survey and resource data."),
            ("Events & Activities", "Invitation to TiE Talks Alumni Entrepreneurial Talk Series",
             "The University Alumni Cell is organizing an entrepreneurial talk with an invited speaker."),
            ("Events & Activities", "CTSM POSTER 13th October",
             "The seminar explores climate responsive buildings and sustainable construction."),
            ("Events & Activities", "Invitation of Applications from Students for Joining UAC Functional Teams",
             "Invitation of applications from students for joining the UAC Functional Teams."),
            ("Events & Activities", "Special Intensive Revision of Electoral Roll",
             "Special camps are being organised for enrolment of young electors."),
        ]
        for category, title, body in examples:
            with self.subTest(category=category, title=title):
                result = self.classifier.predict(title, body)
                self.assertEqual(result.category, category)
                self.assertEqual(result.source, "rule")

    def test_non_teaching_recruitment_results_are_administrative(self):
        positive = [
            ("Result of Non-Teaching Recruitment", ""),
            ("Recruitment Result for Assistant Librarian", ""),
            ("Notice regarding result", "Result of recruitment to the non-teaching post of Assistant Librarian."),
            ("Result of Assistant Librarian", "The result of recruitment for the non-teaching post is declared."),
        ]
        for title, body in positive:
            with self.subTest(title=title):
                result = self.classifier.predict(title, body)
                self.assertEqual(result.category, "Faculty & Administrative Notices")
                self.assertEqual(result.source, "rule")
                self.assertFalse(result.review_required)

    def test_student_examination_results_do_not_match_recruitment_rule(self):
        for title in (
            "Result of B.Tech. Semester Examination",
            "Result of Assistant Professor's student examination",
        ):
            with self.subTest(title=title):
                result = self.classifier.predict(title)
                self.assertEqual(result.category, "Examinations & Datesheets")

    def test_new_rules_reject_unrelated_mentions(self):
        examples = [
            ("Training on library catalogue use", "The training does not cover SciFinder or research databases.", "Academic Information"),
            ("Research report on financial assistance", "This report describes a research project, not a scholarship scheme.", "Academic Information"),
            ("Notice about electoral studies seminar", "The seminar discusses electoral systems; no electoral roll or revision camps.", "Events & Activities"),
            ("Research on diagnostic imaging", "A research paper about diagnostic centres, with no empanelment order.", "Academic Information"),
            ("Academic paper submission format", "Instructions for formatting citations in research papers.", "Academic Information"),
        ]
        for title, body, expected in examples:
            with self.subTest(title=title):
                result = self.classifier.predict(title, body)
                self.assertEqual(result.category, expected)

    def test_research_project_reports_are_academic(self):
        positive = [
            ("University Research Project Report", ""),
            ("Progress Report of the University Funded Research Project", ""),
            ("Notice", "The principal investigator submitted a progress report for the funded research project."),
            ("USICT GRCC Report & Data",
             "This report describes a DBT-funded agricultural research project using machine learning, "
             "hyperspectral imaging and remote sensing for potato disease detection."),
        ]
        for title, body in positive:
            with self.subTest(title=title):
                result = self.classifier.predict(title, body)
                self.assertEqual(result.category, "Academic Information")
                self.assertEqual(result.source, "rule")

        negative = [
            ("Project progress report", "Administrative update on campus renovation milestones."),
            ("Annual financial report", "The report summarizes university accounts and expenditure."),
            ("USICT GRCC Report & Data", "The report contains administrative meeting and resource data."),
        ]
        for title, body in negative:
            with self.subTest(title=title):
                result = self.classifier.predict(title, body)
                self.assertNotEqual(result.category, "Academic Information")

    def test_student_financial_assistance_schemes_are_admissions(self):
        positive = [
            ("Student Scholarship Application Scheme", "Applications are invited from eligible students."),
            ("EWS Financial Assistance Scheme", "Eligible students may submit an application for assistance."),
            ("Notice", "The university invites applications for a student scholarship scheme."),
        ]
        for title, body in positive:
            with self.subTest(title=title):
                result = self.classifier.predict(title, body)
                self.assertEqual(result.category, "Admissions & Counselling")
                self.assertEqual(result.source, "rule")

        negative = [
            ("University budget and financial statement", "Annual accounts and expenditure report."),
            ("Administrative order for payment processing", "Finance office to process vendor invoices."),
            ("Scholarship Committee constitution", "Order constituting a committee to review policy."),
        ]
        for title, body in negative:
            with self.subTest(title=title):
                result = self.classifier.predict(title, body)
                self.assertNotEqual(result.category, "Admissions & Counselling")


    def test_remaining_review_title_rules_and_false_match_guards(self):
        expected = {
            "Examinations & Datesheets": [
                "Result of Ph.D.(Course Work in ECE/CA/CSE) II Semester, Batch 2025",
                "Result of MD (Homeopathy) Part-I for Aug2026 Exminations",
                "Inspection And certified copy of MBBS 2ND PROF",
                "Notice for re-scheduled of minor exam at USIC&T",
                "Result of BPO 1st & 2nd Annual exam held in August 2026",
            ],
            "Admissions & Counselling": [
                "Cuttoff Report GGSIPU Bachelor of Homeopathy Medicine and Surgery 2026 ROUND-03",
                "CUET MERIT IN B.ED (SPECIAL EDUCATION) FOR A.S:2026-27",
                "PGMC CODE-102 INVITING PHYSICAL APPLICATIONS FOR 04 SEATS OF MD",
            ],
            "Faculty & Administrative Notices": [
                "Order regarding Annual Performance Appraisal (APAR)",
                "Notification Promotion of Teachers under Career Advancement Scheme (CAS)",
                "Order - Constitution of Committees for Anugoonj 2027",
                "Order to reconstitute the Student Grievance Redresal Committee,GGSIPU",
                "Schedule of Document Verification for the Post of Assistant Librarian",
                "List of employees (Non-Teaching) who have completed 20 Years of services",
            ],
            "Academic Information": [
                "Ph.D Notification Ms. Pooja Tyagi",
                "Notice regarding to Award Degree of Ph.D : Ms. Gunisha Wadhawan",
                "Centralised Routing of Intellectual Property Application through IPU-IPR Cell",
                "Notice of Viva Voce Ms. Tahira Mazhumdar",
            ],
            "Events & Activities": [
                "Guest Lecture on Sustainability, Climate Change and Emerging Career Opportunities",
                "Call for Participation- Elysian 2026 (Annual Technical Fest of USAR)",
                "Office Bearers of Abhivyakti (Literary) Club 2026-27",
                "INTERACTION MEETING WITH DIRECTORS AND DESIGNATED ALUMNI COORDINATORS",
                "E-Waste Collection Drive under Mission LiFE",
                "Result of Office Bearers and Executive members of the Student's Council",
            ],
            "Campus & University Operations": [
                "Suspension of Music and Dance Classes at Dwarka and East Campus",
                "Launch of University Notice Publication Portal",
            ],
            "Holidays & Vacations": [
                "Advisory for Students, Employees & Residents on Occasion of Diwali",
            ],
        }
        for category, titles in expected.items():
            for title in titles:
                with self.subTest(category=category, title=title):
                    self.assertEqual(self.classifier.predict(title).category, category)

        guards = {
            "Notice regarding Award of Doctor of Philosophy: Ms. Shailja Pandey": "Academic Information",
            "Order - Constitution of Committees for Anugoonj 2027": "Faculty & Administrative Notices",
            "Result of Post-Doctoral Fellow under the Visvesvaraya Ph.D. Scheme": "Faculty & Administrative Notices",
        }
        for title, category in guards.items():
            with self.subTest(guard=title):
                self.assertEqual(self.classifier.predict(title).category, category)
        ambiguous = self.classifier.predict("Notice regarding important arrangements")
        self.assertEqual(ambiguous.category, FALLBACK)
        self.assertTrue(ambiguous.review_required)


if __name__ == "__main__":
    unittest.main()
