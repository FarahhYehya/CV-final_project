"""Stored 100x100 face crops (the aligned crops output/pca/faces_aligned.npz, or
faces_dataset.npz when the model is unaligned) and the train/test split (split.npz)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.paths import photo_key, stored_path_to_key
from schemas import Split


@dataclass(frozen=True)
class FaceStore:
    """Read-only arrays of the stored faces, keyed by 'sXX/NN'."""

    faces: np.ndarray
    labels: np.ndarray
    names: tuple[str, ...]
    index_by_name: dict[str, int]
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_set: frozenset[int]
    test_set: frozenset[int]
    label_to_subject: dict[int, str]

    def stored_index(self, subject: str, index: int) -> int | None:
        """Row of a dataset photo in faces_dataset.npz, or None if it has no crop."""
        return self.index_by_name.get(photo_key(subject, index))

    def split_of(self, stored: int | None) -> Split:
        """'train', 'test' or 'excluded' for a stored row (None -> excluded)."""
        if stored in self.train_set:
            return "train"
        if stored in self.test_set:
            return "test"
        return "excluded"

    def label_of_subject(self, subject: str) -> int | None:
        """Class label of a subject folder, or None if it has no training face."""
        return next((label for label, name in self.label_to_subject.items() if name == subject), None)

    def subject_of_label(self, label: int) -> str:
        """Subject folder of a class label (labels come from the training faces)."""
        return self.label_to_subject[label]


def _label_to_subject(labels: np.ndarray, names: tuple[str, ...], train_idx: np.ndarray) -> dict[int, str]:
    """Class label -> subject folder, read from the training faces' paths."""
    return {int(labels[i]): names[i].split("/")[0] for i in train_idx}


def load_face_store(faces_npz: Path, split_npz: Path) -> FaceStore:
    """Load the stored crops and the split; paths are reduced to 'sXX/NN' keys."""
    faces = np.load(faces_npz)
    split = np.load(split_npz)
    names = tuple(stored_path_to_key(p) for p in faces["paths"])
    train_idx, test_idx = split["train_idx"], split["test_idx"]
    return FaceStore(
        faces=faces["faces"].astype(np.float32),
        labels=faces["labels"],
        names=names,
        index_by_name={name: i for i, name in enumerate(names)},
        train_idx=train_idx,
        test_idx=test_idx,
        train_set=frozenset(int(i) for i in train_idx),
        test_set=frozenset(int(i) for i in test_idx),
        label_to_subject=_label_to_subject(faces["labels"], names, train_idx),
    )


def ensure_split_matches(store: FaceStore, train_labels: np.ndarray) -> None:
    """Raise if split.npz train_idx does not describe the model's training faces."""
    same = len(store.train_idx) == len(train_labels) and np.array_equal(
        store.labels[store.train_idx], train_labels)
    if not same:
        raise RuntimeError("split.npz train_idx does not match eigenface_model.npz")
