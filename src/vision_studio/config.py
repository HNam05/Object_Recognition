from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .modes import VisionMode
from .security import resolve_outputs_dir, validate_model_reference

DEFAULT_MODEL = "models/yolo11n.pt"
DEFAULT_CONFIDENCE = 0.35
DEFAULT_IGNORED_LABELS = ("remote",)
DEFAULT_CAPTURE_WIDTH = 640
DEFAULT_CAPTURE_HEIGHT = 480
DEFAULT_YOLO_SIZE = 416
DEFAULT_OBJECT_EVERY = 2
MIN_CONFIDENCE = 0.05
MAX_CONFIDENCE = 0.95
CONFIDENCE_STEP = 0.05
MIN_YOLO_SIZE = 256
MAX_YOLO_SIZE = 640
YOLO_SIZE_STEP = 32
MIN_OBJECT_EVERY = 1
MAX_OBJECT_EVERY = 5


def clamp_confidence(value: float) -> float:
    return max(MIN_CONFIDENCE, min(MAX_CONFIDENCE, round(float(value), 2)))


def validate_yolo_size(value: int) -> int:
    yolo_size = int(value)
    if yolo_size < MIN_YOLO_SIZE or yolo_size > MAX_YOLO_SIZE:
        raise ValueError(f"yolo_size must be between {MIN_YOLO_SIZE} and {MAX_YOLO_SIZE}")
    if yolo_size % YOLO_SIZE_STEP != 0:
        raise ValueError(f"yolo_size must be a multiple of {YOLO_SIZE_STEP}")
    return yolo_size


def validate_object_every(value: int) -> int:
    object_every = int(value)
    if object_every < MIN_OBJECT_EVERY or object_every > MAX_OBJECT_EVERY:
        raise ValueError(f"object_every must be between {MIN_OBJECT_EVERY} and {MAX_OBJECT_EVERY}")
    return object_every


def normalize_label_filter(labels: str | Iterable[str] | None) -> tuple[str, ...]:
    if labels is None:
        return ()
    raw_items = labels.split(",") if isinstance(labels, str) else labels
    normalized: list[str] = []
    for item in raw_items:
        for label in str(item).split(","):
            cleaned = label.strip().lower()
            if cleaned and cleaned not in normalized:
                normalized.append(cleaned)
    return tuple(normalized)


@dataclass(frozen=True)
class VisionConfig:
    camera: int = 0
    width: int = DEFAULT_CAPTURE_WIDTH
    height: int = DEFAULT_CAPTURE_HEIGHT
    mode: VisionMode | str = VisionMode.FUSION
    confidence: float = DEFAULT_CONFIDENCE
    model: str = DEFAULT_MODEL
    model_sha256: str | None = None
    ignored_labels: str | Iterable[str] | None = DEFAULT_IGNORED_LABELS
    yolo_size: int = DEFAULT_YOLO_SIZE
    object_every: int = DEFAULT_OBJECT_EVERY
    mirror: bool = False
    outputs_dir: Path = Path("outputs")
    workspace_root: Path = field(default_factory=Path.cwd)

    def __post_init__(self) -> None:
        if int(self.camera) < 0:
            raise ValueError("camera must be 0 or greater")
        if int(self.width) <= 0:
            raise ValueError("width must be greater than 0")
        if int(self.height) <= 0:
            raise ValueError("height must be greater than 0")
        workspace_root = Path(self.workspace_root).resolve()

        object.__setattr__(self, "camera", int(self.camera))
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))
        object.__setattr__(self, "mode", VisionMode.parse(self.mode))
        object.__setattr__(self, "confidence", clamp_confidence(self.confidence))
        object.__setattr__(self, "model", validate_model_reference(self.model))
        object.__setattr__(self, "model_sha256", self.model_sha256.strip() if self.model_sha256 else None)
        object.__setattr__(self, "ignored_labels", normalize_label_filter(self.ignored_labels))
        object.__setattr__(self, "yolo_size", validate_yolo_size(self.yolo_size))
        object.__setattr__(self, "object_every", validate_object_every(self.object_every))
        object.__setattr__(self, "mirror", bool(self.mirror))
        object.__setattr__(self, "workspace_root", workspace_root)
        object.__setattr__(self, "outputs_dir", resolve_outputs_dir(self.outputs_dir, workspace_root))
