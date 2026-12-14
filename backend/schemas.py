"""Pydantic response models for every JSON endpoint (typed, documented OpenAPI).

Detection / recognition responses are returned with ``exclude_unset`` so the
optional dataset fields only appear for dataset photos, exactly as before.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

EvalState = Literal["idle", "running", "done", "error"]
Split = Literal["train", "test", "excluded"]
JsonScalar = int | float | str | None


# ----------------------------------------------------------------- evaluation
class EvalStatus(BaseModel):
    """State of the background evaluation job."""

    status: EvalState
    started_at: str | None
    error: str | None


class EvalRunResponse(EvalStatus):
    """Answer to POST /api/performance/run (message is shown as a toast)."""

    message: str


# --------------------------------------------------------------------- health
class Health(BaseModel):
    """Service status ("error" while the models are not loaded, with the reason)."""

    status: Literal["ok", "error"]
    load_error: str | None


# -------------------------------------------------------------------- dataset
class SubjectBase(BaseModel):
    """One person of the dataset."""

    subject: str
    count: int
    n_train: int


class Subject(SubjectBase):
    """Person with a cover thumbnail URL (subject list)."""

    thumbnail_url: str


class SubjectList(BaseModel):
    """All persons of the dataset."""

    count: int
    total_images: int
    subjects: list[Subject]


class Photo(BaseModel):
    """One photo of a person with its URLs and train/test split."""

    index: int
    name: str
    image_url: str
    thumbnail_url: str
    face_url: str | None
    split: Split


class SubjectDetail(SubjectBase):
    """One person with all photos."""

    photos: list[Photo]


# ------------------------------------------------------------------ detection
class Box(BaseModel):
    """Face box in original image pixels."""

    x: int
    y: int
    w: int
    h: int


class ImageSize(BaseModel):
    """Input image size in pixels."""

    width: int
    height: int


class DetectionFields(BaseModel):
    """Result of the face detector on one image."""

    found: bool
    box: Box | None
    score: float | None
    min_score: float
    method: str | None
    hog: float | None
    ncc: float | None
    n_skin_regions: int
    grayscale: bool
    color_input: bool
    image_size: ImageSize
    timing_ms: float
    original: str
    annotated: str
    face: str | None


class SourceInfo(BaseModel):
    """Where the input image came from (dataset fields only for dataset photos)."""

    source: Literal["upload", "dataset"]
    dataset_path: str | None = None
    subject: str | None = None
    index: int | None = None
    in_training_set: bool | None = None


class DetectResult(DetectionFields, SourceInfo):
    """Response of POST /api/detect."""


# ---------------------------------------------------------------- recognition
class Match(BaseModel):
    """One ranked person: nearest training face of that person."""

    rank: int
    subject: str
    distance: float
    match_name: str
    thumbnail: str


class RecognitionFields(BaseModel):
    """Recognition part of POST /api/recognize."""

    k: int
    predicted_subject: str | None
    distance: float | None
    top_matches: list[Match]
    weights: list[float]
    reconstruction: str | None
    reconstruction_error: float | None
    true_subject: str | None = None
    recognition_ms: float | None = None


class RecognizeResult(RecognitionFields, DetectResult):
    """Response of POST /api/recognize (detection + recognition fields)."""


# ---------------------------------------------------------------------- model
class Eigenface(BaseModel):
    """One eigenface image with its share of the variance."""

    index: int
    variance_ratio: float
    image: str


class ModelInfo(BaseModel):
    """Eigenface model summary."""

    k: int
    n_components: int
    n_train: int
    variance_at_k: float
    k_for_variance: dict[str, int]
    explained_variance: list[float]
    cumulative_variance: list[float]
    mean_face: str
    eigenfaces: list[Eigenface]


class ReconstructionStep(BaseModel):
    """Reconstruction with k eigenfaces and its relative error."""

    k: int
    image: str
    error: float


class Reconstruction(BaseModel):
    """Reconstructions of one stored face crop at several k."""

    in_training_set: bool
    original: str
    reconstructions: list[ReconstructionStep]


# ---------------------------------------------------------------- performance
class Metrics(BaseModel):
    """Content of output/eval/metrics.json (free-form sections)."""

    model_config = ConfigDict(extra="allow")

    k: JsonScalar = None
    n_test: JsonScalar = None
    identification: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
