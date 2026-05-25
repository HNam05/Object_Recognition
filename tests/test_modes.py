import pytest

from vision_studio.modes import VisionMode, cycle_mode


def test_parse_mode_case_insensitive() -> None:
    assert VisionMode.parse("FUSION") is VisionMode.FUSION


def test_cycle_mode_wraps() -> None:
    assert cycle_mode(VisionMode.OBJECTS) is VisionMode.HANDS
    assert cycle_mode(VisionMode.HANDS) is VisionMode.FUSION
    assert cycle_mode(VisionMode.FUSION) is VisionMode.OBJECTS


def test_unknown_mode_is_helpful() -> None:
    with pytest.raises(ValueError, match="Expected one of"):
        VisionMode.parse("xray")

