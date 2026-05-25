from pathlib import Path

import pytest

from vision_studio.config import MAX_CONFIDENCE, MIN_CONFIDENCE, VisionConfig, clamp_confidence
from vision_studio.modes import VisionMode
from vision_studio.security import SecurityError


def test_config_normalizes_values(tmp_path: Path) -> None:
    config = VisionConfig(
        camera="0",
        width="640",
        height="480",
        mode="hands",
        confidence=0.333,
        outputs_dir="outputs/session",
        workspace_root=tmp_path,
    )

    assert config.camera == 0
    assert config.width == 640
    assert config.height == 480
    assert config.mode is VisionMode.HANDS
    assert config.confidence == 0.33
    assert config.outputs_dir == tmp_path / "outputs" / "session"


def test_confidence_is_clamped() -> None:
    assert clamp_confidence(-1) == MIN_CONFIDENCE
    assert clamp_confidence(2) == MAX_CONFIDENCE


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("camera", -1, "camera"),
        ("width", 0, "width"),
        ("height", 0, "height"),
        ("model", "", "model"),
    ],
)
def test_config_rejects_invalid_values(field: str, value, message: str) -> None:
    kwargs = {field: value}
    expected_error = SecurityError if field == "model" else ValueError
    with pytest.raises(expected_error, match=message):
        VisionConfig(**kwargs)


def test_config_rejects_outputs_outside_workspace(tmp_path: Path) -> None:
    with pytest.raises(SecurityError, match="outputs"):
        VisionConfig(outputs_dir=tmp_path.parent / "outside", workspace_root=tmp_path)
