"""Explicit opt-in backend selection; SQLite remains the default and rollback path."""
from __future__ import annotations

import os

STORAGE_ENV = "IPU_NOTICE_STORAGE"
DEFAULT_BACKEND = "sqlite"
SUPPORTED_BACKENDS = {"sqlite", "postgres"}


def selected_backend(value: str | None = None) -> str:
    backend = (value if value is not None else os.environ.get(STORAGE_ENV, DEFAULT_BACKEND)).strip().casefold()
    if backend not in SUPPORTED_BACKENDS:
        choices = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise ValueError(f"{STORAGE_ENV} must be one of: {choices}.")
    return backend
