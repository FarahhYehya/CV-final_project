"""Georgia Tech dataset: subject catalogue, photos, thumbnails, stored crops, request input."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import detector as face_detector
from core.cache import LockedCache
from core.errors import InputError, NotFoundError
from core.images import (
    decode_image_bytes,
    encode_jpeg,
    encode_png,
    face_vector_to_uint8,
    png_bytes_to_data_url,
    resize_to_side,
)
from core.paths import (
    dataset_file,
    is_subject_dir,
    normalize_subject,
    parse_dataset_path,
    photo_indices,
    photo_key,
)
from schemas import (
    Photo,
    SourceInfo,
    Split,
    Subject,
    SubjectBase,
    SubjectDetail,
    SubjectList,
)
from services.face_store import FaceStore

THUMBNAIL_JPEG_QUALITY = 82
MAX_CACHED_THUMBNAILS = 2000    # any size 32..640 may be requested, so bound the cache
MISSING_INPUT = "Provide an image file (field 'file') or a 'dataset_path' like 's05/03'"


@dataclass(frozen=True)
class InputImage:
    """Decoded RGB image plus where it came from."""

    pixels: np.ndarray
    source: SourceInfo


def image_url(subject: str, index: int) -> str:
    """API URL of the original photo."""
    return f"/api/dataset/image/{subject}/{index}"


def thumbnail_url(subject: str, index: int) -> str:
    """API URL of the photo thumbnail."""
    return f"/api/dataset/thumbnail/{subject}/{index}"


def face_url(subject: str, index: int) -> str:
    """API URL of the stored face crop."""
    return f"/api/dataset/face/{subject}/{index}"


class DatasetService:
    """Answers every dataset question; scans the dataset folder once at start-up."""

    def __init__(self, dataset_dir: Path, store: FaceStore) -> None:
        """Scan the dataset folder and set up the image caches."""
        self._dir = dataset_dir
        self._store = store
        self._thumbnails: LockedCache[bytes] = LockedCache(MAX_CACHED_THUMBNAILS)
        self._face_pngs: LockedCache[bytes] = LockedCache()
        self._subjects = self._scan_subjects()

    # ------------------------------------------------------------ catalogue
    def _scan_subjects(self) -> list[SubjectBase]:
        """One SubjectBase per 'sXX' folder with photos, sorted by name."""
        if not self._dir.is_dir():
            return []
        folders = sorted(p for p in self._dir.iterdir() if is_subject_dir(p))
        return [s for s in map(self._summarize, folders) if s.count]

    def _summarize(self, folder: Path) -> SubjectBase:
        """Counts, label and train share of one subject folder."""
        subject = folder.name
        indices = photo_indices(folder)
        return SubjectBase(subject=subject, label=self._store.label_of_subject(subject), count=len(indices),
                           indices=indices, n_train=self._count_train(subject, indices),
                           cover=indices[0] if indices else None)

    def _count_train(self, subject: str, indices: list[int]) -> int:
        """How many of the subject's photos are in the training split."""
        return sum(1 for i in indices if self._split(subject, i) == "train")

    def _split(self, subject: str, index: int) -> Split:
        """Split of a dataset photo."""
        return self._store.split_of(self._store.stored_index(subject, index))

    @property
    def n_subjects(self) -> int:
        """Number of subject folders."""
        return len(self._subjects)

    def subject_list(self) -> SubjectList:
        """All subjects with a cover thumbnail URL."""
        subjects = [Subject(**s.model_dump(), thumbnail_url=thumbnail_url(s.subject, s.cover))
                    for s in self._subjects]
        return SubjectList(count=len(subjects), total_images=sum(s.count for s in subjects), subjects=subjects)

    def _find_subject(self, subject: str) -> SubjectBase:
        """Subject summary by (normalized) name; NotFoundError if unknown."""
        name = normalize_subject(subject)
        for summary in self._subjects:
            if summary.subject == name:
                return summary
        raise NotFoundError(f"Subject {name} not found")

    def subject_detail(self, subject: str) -> SubjectDetail:
        """One subject with all photos and their split."""
        summary = self._find_subject(subject)
        photos = [self._photo(summary.subject, i) for i in summary.indices]
        return SubjectDetail(**summary.model_dump(), photos=photos)

    def _photo(self, subject: str, index: int) -> Photo:
        """Photo entry with URLs and split."""
        stored = self._store.stored_index(subject, index)
        return Photo(index=index, name=photo_key(subject, index), image_url=image_url(subject, index),
                     thumbnail_url=thumbnail_url(subject, index),
                     face_url=face_url(subject, index) if stored is not None else None,
                     split=self._store.split_of(stored))

    # --------------------------------------------------------------- images
    def photo_file(self, subject: str, index: int) -> Path:
        """Validated file path of a dataset photo."""
        return dataset_file(self._dir, subject, index)

    def load_photo(self, subject: str, index: int) -> np.ndarray:
        """Dataset photo as RGB uint8."""
        return face_detector.load_image(str(self.photo_file(subject, index)))

    def thumbnail_jpeg(self, subject: str, index: int, size: int) -> bytes:
        """JPEG thumbnail whose longer side is `size` (cached)."""
        key = (photo_key(subject, index), size)
        return self._thumbnails.get_or_compute(key, lambda: self._make_thumbnail(subject, index, size))

    def _make_thumbnail(self, subject: str, index: int, size: int) -> bytes:
        """Encode a fresh thumbnail."""
        return encode_jpeg(resize_to_side(self.load_photo(subject, index), size), THUMBNAIL_JPEG_QUALITY)

    def stored_face_png(self, stored: int) -> bytes:
        """PNG of stored crop number `stored` (cached)."""
        return self._face_pngs.get_or_compute(
            stored, lambda: encode_png(face_vector_to_uint8(self._store.faces[stored])))

    def stored_face_data_url(self, stored: int) -> str:
        """Data URL of a stored crop."""
        return png_bytes_to_data_url(self.stored_face_png(stored))

    def require_stored(self, subject: str, index: int) -> int:
        """Stored crop row of a dataset photo; NotFoundError if the photo or its crop is missing."""
        stored = self._store.stored_index(subject, index)
        if stored is not None:
            return stored
        self.photo_file(subject, index)          # 404 for the photo itself if it does not exist
        raise NotFoundError(f"No stored face crop for {photo_key(subject, index)}")

    def face_png(self, subject: str, index: int) -> bytes:
        """PNG of the stored crop of a dataset photo; NotFoundError if it has none."""
        return self.stored_face_png(self.require_stored(subject, index))

    # ---------------------------------------------------------------- input
    def source_info(self, subject: str, index: int) -> SourceInfo:
        """SourceInfo of a dataset photo, with its split flags."""
        stored = self._store.stored_index(subject, index)
        return SourceInfo(source="dataset", dataset_path=photo_key(subject, index), subject=subject,
                          index=index, dataset_index=stored,
                          in_training_set=stored in self._store.train_set,
                          in_test_set=stored in self._store.test_set)

    def resolve_input(self, upload: bytes | None, dataset_path: str | None) -> InputImage:
        """Uploaded bytes win over dataset_path; one of them is required."""
        if upload is not None:
            return InputImage(decode_image_bytes(upload), SourceInfo(source="upload"))
        if not dataset_path:
            raise InputError(MISSING_INPUT)
        subject, index = parse_dataset_path(dataset_path)
        return InputImage(self.load_photo(subject, index), self.source_info(subject, index))
