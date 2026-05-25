from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .modes import VisionMode
from .security import resolve_outputs_dir, validate_model_reference

DEFAULT_MODEL = "models/yolo26n.pt"
DEFAULT_CONFIDENCE = 0.35
MIN_CONFIDENCE = 0.05
MAX_CONFIDENCE = 0.95
CONFIDENCE_STEP = 0.05


def clamp_confidence(value: float) -> float:
    return max(MIN_CONFIDENCE, min(MAX_CONFIDENCE, round(float(value), 2)))


@dataclass(frozen=True)
class VisionConfig:
    camera: int = 0
    width: int = 1280
    height: int = 720
    mode: VisionMode | str = VisionMode.FUSION
    confidence: float = DEFAULT_CONFIDENCE
    model: str = DEFAULT_MODEL
    model_sha256: str | None = None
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
        object.__setattr__(self, "workspace_root", workspace_root)
        object.__setattr__(self, "outputs_dir", resolve_outputs_dir(self.outputs_dir, workspace_root))
