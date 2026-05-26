from pathlib import Path

from vision_studio.app import VisionStudioApp
from vision_studio.config import VisionConfig


class ResetProbe:
    def __init__(self) -> None:
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1


def test_toggle_mirror_resets_in_memory_tracking_trails(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="hands", outputs_dir="outputs", workspace_root=tmp_path))
    object_tracker = ResetProbe()
    hand_tracker = ResetProbe()
    app._object_tracker = object_tracker
    app._hand_tracker = hand_tracker

    app._toggle_mirror()

    assert app.config.mirror is True
    assert object_tracker.reset_count == 1
    assert hand_tracker.reset_count == 1
