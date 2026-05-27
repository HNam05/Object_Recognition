from __future__ import annotations

import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vision_studio.detectors import DependencyError, Detection, HandDetector
from vision_studio.detectors import ObjectDetector
from vision_studio.detectors import _resize_for_hand_tracking


class FakeYoloModel:
    def __init__(self) -> None:
        self.last_kwargs = {}

    def predict(self, *_args, **_kwargs):
        self.last_kwargs = _kwargs
        boxes = SimpleNamespace(
            xyxy=[
                [1.0, 2.0, 30.0, 40.0],
                [5.0, 6.0, 50.0, 60.0],
            ],
            conf=[0.90, 0.80],
            cls=[0, 1],
        )
        return [SimpleNamespace(boxes=boxes)]


def test_object_detector_suppresses_ignored_labels() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)
    detector.confidence = 0.35
    detector.ignored_labels = ("remote",)
    detector.yolo_size = 416
    detector.model = FakeYoloModel()
    detector.names = {0: "remote", 1: "person"}

    detections = detector.predict(SimpleNamespace())

    assert [detection.label for detection in detections] == ["person"]
    assert detector.model.last_kwargs["save"] is False
    assert detector.model.last_kwargs["show"] is False
    assert detector.model.last_kwargs["stream"] is False
    assert detector.model.last_kwargs["imgsz"] == 416


def test_object_detector_uses_configured_yolo_size() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)
    detector.confidence = 0.35
    detector.ignored_labels = ()
    detector.yolo_size = 320
    detector.model = FakeYoloModel()
    detector.names = {0: "remote", 1: "person"}

    detector.predict(SimpleNamespace())

    assert detector.model.last_kwargs["imgsz"] == 320


def test_object_detector_updates_ignored_labels() -> None:
    detector = ObjectDetector.__new__(ObjectDetector)

    ignored = detector.set_ignored_labels("remote, toothbrush")

    assert ignored == ("remote", "toothbrush")


def test_detection_no_longer_exposes_object_trails() -> None:
    tracked = Detection((0, 0, 10, 10), "person", 0.9, 1)

    assert not hasattr(tracked, "trail")


def test_hand_detector_reports_missing_legacy_mediapipe_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mediapipe", SimpleNamespace(__version__="test"))

    with pytest.raises(DependencyError, match="Hand tracking requires"):
        HandDetector()


def test_hand_detector_constructs_with_locked_backend(tmp_path) -> None:
    if importlib.util.find_spec("mediapipe") is None:
        pytest.skip("mediapipe is not installed in this environment")

    detector = HandDetector(outputs_dir=tmp_path / "outputs", workspace_root=tmp_path)
    detector.close()


def test_hand_detector_converts_legacy_landmarks() -> None:
    detector = HandDetector.__new__(HandDetector)
    landmarks = [
        SimpleNamespace(x=0.10, y=0.20),
        SimpleNamespace(x=2.00, y=-1.00),
    ]
    results = SimpleNamespace(
        multi_hand_landmarks=[SimpleNamespace(landmark=landmarks)],
        multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Right", score=0.91)])],
    )

    observations = detector._observations_from_legacy_result(results, width=100, height=50)

    assert len(observations) == 1
    assert observations[0].label == "Right"
    assert observations[0].confidence == 0.91
    assert observations[0].landmarks == ((10, 10), (99, 0))


def test_hand_tracking_frame_is_downscaled_for_speed() -> None:
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    resized = _resize_for_hand_tracking(cv2, frame, 640)

    assert resized.shape == (360, 640, 3)
    assert _resize_for_hand_tracking(cv2, resized, 640) is resized
