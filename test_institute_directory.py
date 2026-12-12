"""Offline checks for the verified institute directory reader."""
import csv
import tempfile
import unittest
from pathlib import Path

from institute_directory import load_directory, programmes_for


FIELDS = [
    "institution_type", "institute_name", "programme", "academic_session",
    "source_document", "source_pdf_page", "source_printed_page",
]


class InstituteDirectoryTests(unittest.TestCase):
    def write_rows(self, rows):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "directory.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    @staticmethod
    def row(kind="self_financing_affiliated", institute="Example Institute", programme="BBA"):
        return {
            "institution_type": kind,
            "institute_name": institute,
            "programme": programme,
            "academic_session": "2025-26",
            "source_document": "ggsipu_institutes_2025_26.pdf",
            "source_pdf_page": "2",
            "source_printed_page": "130",
        }

    def test_exact_duplicate_rows_are_collapsed(self):
        path = self.write_rows([self.row(), self.row()])
        self.assertEqual(len(load_directory(path)), 1)

    def test_programme_associations_are_scoped_to_exact_institute_and_type(self):
        rows = [
            self.row(programme="BBA"),
            self.row(programme="MCA"),
            self.row(kind="university_school_or_center", programme="MBA"),
            self.row(institute="Different Institute", programme="BBA"),
        ]
        path = self.write_rows(rows)
        loaded = load_directory(path)
        self.assertEqual(
            programmes_for(loaded, "Example Institute", "self_financing_affiliated"),
            ["BBA", "MCA"],
        )
        self.assertEqual(
            programmes_for(loaded, "Example Institute", "university_school_or_center"),
            ["MBA"],
        )

    def test_missing_values_are_rejected(self):
        row = self.row()
        row["programme"] = ""
        path = self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "programme"):
            load_directory(path)


if __name__ == "__main__":
    unittest.main()
