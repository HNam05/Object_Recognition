from datetime import datetime
from pathlib import Path

import pytest

from vision_studio.outputs import timestamped_screenshot_path
from vision_studio.security import SecurityError


def test_timestamped_screenshot_path_is_predictable(tmp_path: Path) -> None:
    path = timestamped_screenshot_path(
        Path("outputs"),
        datetime(2026, 5, 25, 23, 59, 1, 123456),
        workspace_root=tmp_path,
    )

    assert path == tmp_path / "outputs" / "screenshots" / "vision-studio-20260525-235901-123456.jpg"


def test_screenshot_path_cannot_escape_outputs(tmp_path: Path) -> None:
    with pytest.raises(SecurityError, match="outputs"):
        timestamped_screenshot_path(tmp_path / "elsewhere", workspace_root=tmp_path)


def test_screenshot_path_rejects_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(SecurityError, match="traversal"):
        timestamped_screenshot_path(Path("outputs") / ".." / "outputs", workspace_root=tmp_path)


def test_screenshot_path_rejects_linked_outputs_root_outside_workspace(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside-outputs"
    outside.mkdir()
    linked_outputs = tmp_path / "outputs"
    try:
        linked_outputs.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation is not available: {exc}")

    with pytest.raises(SecurityError, match="outputs root"):
        timestamped_screenshot_path(Path("outputs"), workspace_root=tmp_path)
