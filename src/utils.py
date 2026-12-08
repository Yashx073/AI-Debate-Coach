"""Temporary path and environment helpers for standalone scripts."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def named_tempfile(suffix: str = ""):
    with NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        name = handle.name
    try:
        yield name
    finally:
        Path(name).unlink(missing_ok=True)


def safe_get_env(key: str, default: str = ""):
    return os.getenv(key, default)
