from __future__ import annotations

from dataclasses import dataclass
from threading import Condition, Thread
from time import monotonic
from typing import Callable

from .detectors import Detection, ObjectDetector


@dataclass(frozen=True)
class AsyncObjectResult:
    sequence: int
    detections: tuple[Detection, ...]
    completed_at: float


class AsyncObjectTracker:
    def __init__(
        self,
        detector_factory: Callable[[], ObjectDetector],
        *,
        stale_after_seconds: float = 1.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._detector_factory = detector_factory
        self._stale_after_seconds = max(0.05, float(stale_after_seconds))
        self._clock = clock
        self._condition = Condition()
        self._detector: ObjectDetector | None = None
        self._thread: Thread | None = None
        self._stopped = False
        self._pending_frame = None
        self._pending_sequence = 0
        self._submitted_sequence = 0
        self._latest_result: AsyncObjectResult | None = None

    def start(self) -> None:
        with self._condition:
            if self._thread is not None:
                return
            self._stopped = False
            self._detector = self._detector_factory()
            self._thread = Thread(target=self._run, name="vision-studio-yolo", daemon=True)
            self._thread.start()

    def submit(self, frame) -> int:
        if self._thread is None:
            self.start()
        with self._condition:
            self._submitted_sequence += 1
            self._pending_sequence = self._submitted_sequence
            self._pending_frame = frame.copy()
            self._condition.notify()
            return self._submitted_sequence

    def latest(self) -> AsyncObjectResult | None:
        with self._condition:
            result = self._latest_result
        if result is None:
            return None
        if self._clock() - result.completed_at > self._stale_after_seconds:
            return None
        return result

    def close(self) -> None:
        thread: Thread | None
        with self._condition:
            self._stopped = True
            self._pending_frame = None
            self._condition.notify_all()
            thread = self._thread
            self._thread = None
            self._detector = None
        if thread is not None:
            thread.join(timeout=3.0)

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending_frame is None and not self._stopped:
                    self._condition.wait()
                if self._stopped:
                    return
                frame = self._pending_frame
                sequence = self._pending_sequence
                self._pending_frame = None

            detector = self._detector
            if detector is None:
                return
            detections = tuple(detector.predict(frame))

            with self._condition:
                self._latest_result = AsyncObjectResult(sequence, detections, self._clock())
