from __future__ import annotations

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent


def repository_file(path: str) -> str:
    """Return ``path``, or the file of that name in the repository when ``path`` is relative and missing.

    Entry points use it for their default config file, so that they can be started from any directory. A path
    that exists in the working directory is returned unchanged.
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return str(path)
    file_in_repository = REPOSITORY_ROOT / candidate
    return str(file_in_repository) if file_in_repository.exists() else str(path)
