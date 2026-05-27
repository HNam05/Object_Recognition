from pathlib import Path

import pytest

from vision_studio.config import (
    DEFAULT_CAPTURE_HEIGHT,
    DEFAULT_CAPTURE_WIDTH,
    DEFAULT_OBJECT_EVERY,
    DEFAULT_YOLO_SIZE,
    MAX_CONFIDENCE,
    MIN_CONFIDENCE,
    VisionConfig,
    clamp_confidence,
    normalize_label_filter,
)
from vision_studio.modes import VisionMode
from vision_studio.security import SecurityError


def test_config_normalizes_values(tmp_path: Path) -> None:
    config = VisionConfig(
        camera="0",
        width="640",
        height="480",
        mode="hands",
        confidence=0.333,
        ignored_labels="remote, Remote, toothbrush",
        yolo_size="416",
        object_every="2",
        mirror=True,
        outputs_dir="outputs/session",
        workspace_root=tmp_path,
    )

    assert config.camera == 0
    assert config.width == 640
    assert config.height == 480
    assert config.mode is VisionMode.HANDS
    assert config.confidence == 0.33
    assert config.ignored_labels == ("remote", "toothbrush")
    assert config.yolo_size == DEFAULT_YOLO_SIZE
    assert config.object_every == DEFAULT_OBJECT_EVERY
    assert config.mirror is True
    assert config.outputs_dir == tmp_path / "outputs" / "session"


def test_config_defaults_to_fast_webcam_capture_size(tmp_path: Path) -> None:
    config = VisionConfig(workspace_root=tmp_path)

    assert config.width == DEFAULT_CAPTURE_WIDTH == 640
    assert config.height == DEFAULT_CAPTURE_HEIGHT == 480


def test_confidence_is_clamped() -> None:
    assert clamp_confidence(-1) == MIN_CONFIDENCE
    assert clamp_confidence(2) == MAX_CONFIDENCE


def test_label_filter_normalizes_empty_and_iterable_values() -> None:
    assert normalize_label_filter("") == ()
    assert normalize_label_filter([" remote ", "cell phone,REMOTE"]) == ("remote", "cell phone")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("camera", -1, "camera"),
        ("width", 0, "width"),
        ("height", 0, "height"),
        ("model", "", "model"),
        ("yolo_size", 255, "yolo_size"),
        ("yolo_size", 300, "yolo_size"),
        ("object_every", 0, "object_every"),
        ("object_every", 6, "object_every"),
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
