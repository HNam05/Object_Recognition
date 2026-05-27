from __future__ import annotations

from threading import Event
from time import monotonic, sleep

import numpy as np

from vision_studio.async_hands import AsyncHandTracker
from vision_studio.detectors import HandObservation


class BlockingDetector:
    def __init__(self) -> None:
        self.detected_values: list[int] = []
        self.first_detect_started = Event()
        self.release_first_detect = Event()
        self.closed = False

    def detect(self, frame) -> list[HandObservation]:
        value = int(frame[0, 0, 0])
        if not self.detected_values:
            self.first_detect_started.set()
            assert self.release_first_detect.wait(timeout=2.0)
        self.detected_values.append(value)
        landmarks = tuple((value, value) for _ in range(9))
        return [HandObservation("Right", 0.9, landmarks)]

    def close(self) -> None:
        self.closed = True


def test_async_hand_tracker_drops_stale_pending_frames() -> None:
    detector = BlockingDetector()
    tracker = AsyncHandTracker(lambda: detector, stale_after_seconds=5.0)
    tracker.start()

    tracker.submit(frame_with_value(1))
    assert detector.first_detect_started.wait(timeout=2.0)
    tracker.submit(frame_with_value(2))
    tracker.submit(frame_with_value(3))
    detector.release_first_detect.set()

    result = wait_for_sequence(tracker, 3)
    tracker.close()

    assert result is not None
    assert result.sequence == 3
    assert detector.detected_values == [1, 3]
    assert detector.closed is True


def test_async_hand_tracker_hides_stale_result() -> None:
    now = [100.0]
    tracker = AsyncHandTracker(lambda: BlockingDetector(), stale_after_seconds=0.5, clock=lambda: now[0])
    tracker._latest_result = wait_result(sequence=1, completed_at=99.0)

    assert tracker.latest() is None


def frame_with_value(value: int):
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[0, 0, 0] = value
    return frame


def wait_for_sequence(tracker: AsyncHandTracker, sequence: int):
    deadline = monotonic() + 2.0
    while monotonic() < deadline:
        result = tracker.latest()
        if result is not None and result.sequence == sequence:
            return result
        sleep(0.01)
    return None


def wait_result(sequence: int, completed_at: float):
    from vision_studio.async_hands import AsyncHandResult

    return AsyncHandResult(sequence, (), completed_at)
