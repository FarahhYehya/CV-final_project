"""Dataset path parsing/validation ('s05/03') and resolution inside the dataset folder."""

from __future__ import annotations

import re
from pathlib import Path

from backend.core.errors import InputError, NotFoundError

_DATASET_PATH_RE = re.compile(r"(s\d{1,3})[\\/](\d{1,3})(?:\.jpe?g)?\s*$", re.IGNORECASE)
_SUBJECT_RE = re.compile(r"[sS](\d{1,3})")
PHOTO_EXTENSIONS = (".jpg", ".jpeg")


def normalize_subject(subject: str) -> str:
    """'s5' / 'S05' -> 's05'; raises NotFoundError for anything else."""
    match = _SUBJECT_RE.fullmatch(str(subject).strip())
    if not match:
        raise NotFoundError(f"Unknown subject {subject!r} (expected like 's05')")
    return f"s{int(match.group(1)):02d}"


def photo_key(subject: str, index: int) -> str:
    """('s5', 3) -> 's05/03', the key used everywhere for one photo."""
    return f"{normalize_subject(subject)}/{int(index):02d}"


def parse_dataset_path(text: str) -> tuple[str, int]:
    """'s05/03', 's5/3', 'Georgia dataset/s05/03.jpg' -> ('s05', 3)."""
    match = _DATASET_PATH_RE.search(str(text).strip().strip('"'))
    if not match:
        raise InputError("dataset_path must look like 's05/03' (subject/photo number)")
    return normalize_subject(match.group(1)), int(match.group(2))


def stored_path_to_key(path: str) -> str:
    """Absolute path from another machine ('D:\\...\\Georgia dataset\\s01\\01.jpg') -> 's01/01'."""
    subject, index = parse_dataset_path(str(path))
    return photo_key(subject, index)


def dataset_file(dataset_dir: Path, subject: str, index: int) -> Path:
    """Validated path of one dataset photo; raises NotFoundError if missing or outside."""
    key = photo_key(subject, index)
    root = dataset_dir.resolve()
    path = (root / (key + ".jpg")).resolve()
    if root not in path.parents or not path.is_file():
        raise NotFoundError(f"Dataset image {key} not found")
    return path


def is_subject_dir(path: Path) -> bool:
    """True for folders named like 's05'."""
    return path.is_dir() and re.fullmatch(r"s\d+", path.name) is not None


def photo_indices(subject_dir: Path) -> list[int]:
    """Sorted photo numbers of a subject folder (01.jpg -> 1)."""
    stems = (p.stem for p in subject_dir.iterdir() if p.suffix.lower() in PHOTO_EXTENSIONS)
    return sorted(int(stem) for stem in stems if stem.isdigit())
