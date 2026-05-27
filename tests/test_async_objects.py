from __future__ import annotations

from threading import Event
from time import monotonic, sleep

import numpy as np

from vision_studio.async_objects import AsyncObjectTracker
from vision_studio.detectors import Detection


class BlockingObjectDetector:
    def __init__(self) -> None:
        self.predicted_values: list[int] = []
        self.first_predict_started = Event()
        self.release_first_predict = Event()

    def predict(self, frame) -> list[Detection]:
        value = int(frame[0, 0, 0])
        if not self.predicted_values:
            self.first_predict_started.set()
            assert self.release_first_predict.wait(timeout=2.0)
        self.predicted_values.append(value)
        return [Detection((value, 0, value + 10, 10), "person", 0.9)]


def test_async_object_tracker_drops_stale_pending_frames() -> None:
    detector = BlockingObjectDetector()
    tracker = AsyncObjectTracker(lambda: detector, stale_after_seconds=5.0)
    tracker.start()

    tracker.submit(frame_with_value(1))
    assert detector.first_predict_started.wait(timeout=2.0)
    tracker.submit(frame_with_value(2))
    tracker.submit(frame_with_value(3))
    detector.release_first_predict.set()

    result = wait_for_sequence(tracker, 3)
    tracker.close()

    assert result is not None
    assert result.sequence == 3
    assert result.detections[0].box == (3, 0, 13, 10)
    assert detector.predicted_values == [1, 3]


def frame_with_value(value: int):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[0, 0, 0] = value
    return frame


def wait_for_sequence(tracker: AsyncObjectTracker, sequence: int):
    deadline = monotonic() + 2.0
    while monotonic() < deadline:
        result = tracker.latest()
        if result is not None and result.sequence == sequence:
            return result
        sleep(0.01)
    return None
