from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .security import resolve_outputs_dir


def timestamped_screenshot_path(root: Path, now: datetime | None = None, workspace_root: Path | None = None) -> Path:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S-%f")
    return resolve_outputs_dir(root, workspace_root) / "screenshots" / f"vision-studio-{stamp}.jpg"


def save_screenshot(frame, root: Path, workspace_root: Path | None = None) -> Path:
    import cv2

    path = timestamped_screenshot_path(root, workspace_root=workspace_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"OpenCV could not write screenshot to {path}")
    return path
