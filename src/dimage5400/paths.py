"""Where the driver keeps per-scanner data: the film-path profile and the last calibration.

A packaged build can also ship copies in `dimage5400/data/`. The driver reads those only when the
user's own file does not exist yet, and always writes to the user's directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

BUNDLED_DIR = Path(__file__).resolve().parent / "data"


def data_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "dimage5400"
    return Path.home() / ".local" / "share" / "dimage5400"


def readable(path: Path) -> Path | None:
    """`path` if it exists, else the bundled copy of the same file, else None."""
    if path.is_file():
        return path
    bundled = BUNDLED_DIR / path.name
    return bundled if bundled.is_file() else None


def model_file(stem: str, suffix: str, model, grain_dissolver: bool = False) -> Path:
    """`stem` for one scanner model and Grain Dissolver position: `film_profile-5400-gd.npy`.

    The 5400 II keeps the plain names it has always used.
    """
    parts = [stem, *([model.data_stem] if model.data_stem else []), *(["gd"] if grain_dissolver else [])]
    return data_dir() / ("-".join(parts) + suffix)
