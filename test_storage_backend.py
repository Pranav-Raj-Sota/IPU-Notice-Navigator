"""Offline tests for safe, explicit storage selection."""
import os
import unittest
from unittest.mock import patch

import storage_backend


class StorageBackendTests(unittest.TestCase):
    def test_sqlite_remains_the_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(storage_backend.selected_backend(), "sqlite")

    def test_postgres_requires_an_explicit_selection(self):
        with patch.dict(os.environ, {"IPU_NOTICE_STORAGE": "postgres"}, clear=True):
            self.assertEqual(storage_backend.selected_backend(), "postgres")

    def test_unknown_backend_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "IPU_NOTICE_STORAGE"):
            storage_backend.selected_backend("remote")


if __name__ == "__main__":
    unittest.main()
