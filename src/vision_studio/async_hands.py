from __future__ import annotations

from dataclasses import dataclass
from threading import Condition, Thread
from time import monotonic
from typing import Callable

from .detectors import HandDetector, HandObservation


@dataclass(frozen=True)
class AsyncHandResult:
    sequence: int
    hands: tuple[HandObservation, ...]
    completed_at: float


class AsyncHandTracker:
    def __init__(
        self,
        detector_factory: Callable[[], HandDetector],
        *,
        stale_after_seconds: float = 0.35,
        clock: Callable[[], float] = monotonic,
        thread_name: str = "async-hands",
    ) -> None:
        self._detector_factory = detector_factory
        self._stale_after_seconds = max(0.01, float(stale_after_seconds))
        self._clock = clock
        self._thread_name = thread_name
        self._condition = Condition()
        self._detector: HandDetector | None = None
        self._thread: Thread | None = None
        self._stopped = False
        self._error: Exception | None = None
        self._pending_frame = None
        self._pending_sequence = 0
        self._submitted_sequence = 0
        self._latest_result: AsyncHandResult | None = None

    def start(self) -> None:
        with self._condition:
            if self._thread is not None:
                return
            self._stopped = False
            self._error = None
            self._detector = self._detector_factory()
            self._thread = Thread(target=self._run, name=self._thread_name, daemon=True)
            self._thread.start()

    def submit(self, frame) -> int:
        if self._thread is None:
            self.start()
        with self._condition:
            if self._error is not None:
                raise self._error
            self._submitted_sequence += 1
            self._pending_sequence = self._submitted_sequence
            self._pending_frame = frame.copy()
            self._condition.notify()
            return self._submitted_sequence

    def latest(self) -> AsyncHandResult | None:
        with self._condition:
            if self._error is not None:
                raise self._error
            result = self._latest_result
        if result is None:
            return None
        if self._clock() - result.completed_at > self._stale_after_seconds:
            return None
        return result

    def close(self) -> None:
        thread: Thread | None
        detector: HandDetector | None
        with self._condition:
            self._stopped = True
            self._pending_frame = None
            self._condition.notify_all()
            thread = self._thread
            detector = self._detector
            self._thread = None
            self._detector = None
        if thread is not None:
            thread.join(timeout=1.0)
        if detector is not None:
            detector.close()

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
            try:
                hands = tuple(detector.detect(frame))
            except Exception as exc:
                with self._condition:
                    self._error = exc
                    self._latest_result = None
                    self._pending_frame = None
                    self._stopped = True
                    self._condition.notify_all()
                return

            with self._condition:
                self._latest_result = AsyncHandResult(sequence, hands, self._clock())
