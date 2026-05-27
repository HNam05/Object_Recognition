from collections import Counter

import numpy as np

from vision_studio.detectors import Detection
from vision_studio.drawing import draw_detections, draw_hud
from vision_studio.modes import VisionMode


def test_person_detection_uses_subtle_corner_markers() -> None:
    frame = np.zeros((120, 120, 3), dtype=np.uint8)

    draw_detections(frame, [Detection((10, 10, 100, 100), "person", 0.9)])

    assert frame[10, 10].sum() > 0
    assert frame[55, 10].sum() == 0


def test_non_person_detection_keeps_full_box() -> None:
    frame = np.zeros((120, 120, 3), dtype=np.uint8)

    draw_detections(frame, [Detection((10, 10, 100, 100), "cup", 0.9)])

    assert frame[55, 10].sum() > 0


def test_hud_draws_high_contrast_overlay() -> None:
    frame = np.zeros((240, 640, 3), dtype=np.uint8)

    draw_hud(
        frame,
        mode=VisionMode.FUSION,
        fps=18.2,
        confidence=0.35,
        model_name="models/yolo11n.pt",
        object_counts=Counter({"person": 1}),
        hand_count=2,
        hud_enabled=True,
        mirror_enabled=True,
        ignored_labels=("remote",),
        screenshot_message=None,
        low_fps=False,
    )

    assert frame.sum() > 0
    assert frame[20, 20].sum() > 0
    assert frame[-20, 20].sum() > 0
