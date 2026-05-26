from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import hypot

from .detectors import Detection, HandObservation


@dataclass
class _ObjectState:
    label: str
    center: tuple[int, int]
    missed: int = 0
    trail: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=24))


class CentroidTracker:
    def __init__(self, max_distance: float = 150.0, max_missed: int = 12) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self._next_id = 1
        self._objects: dict[int, _ObjectState] = {}

    def update(self, detections: list[Detection]) -> list[Detection]:
        matched_ids: set[int] = set()
        tracked: list[Detection] = []

        for detection in detections:
            track_id = self._best_match(detection, matched_ids)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
                state = _ObjectState(label=detection.label, center=detection.center)
                self._objects[track_id] = state
            else:
                state = self._objects[track_id]

            state.center = detection.center
            state.missed = 0
            state.trail.append(detection.center)
            matched_ids.add(track_id)
            tracked.append(detection.with_tracking(track_id, state.trail))

        for track_id, state in list(self._objects.items()):
            if track_id not in matched_ids:
                state.missed += 1
            if state.missed > self.max_missed:
                del self._objects[track_id]

        return tracked

    def reset(self) -> None:
        self._next_id = 1
        self._objects.clear()

    def _best_match(self, detection: Detection, used: set[int]) -> int | None:
        best_id: int | None = None
        best_distance = self.max_distance
        for track_id, state in self._objects.items():
            if track_id in used or state.label != detection.label:
                continue
            distance = hypot(state.center[0] - detection.center[0], state.center[1] - detection.center[1])
            if distance < best_distance:
                best_id = track_id
                best_distance = distance
        return best_id


class HandTrailTracker:
    def __init__(self, max_length: int = 48) -> None:
        self._max_length = max_length
        self._trails: dict[str, deque[tuple[int, int]]] = {}

    def update(self, hands: list[HandObservation]) -> list[HandObservation]:
        active: set[str] = set()
        tracked: list[HandObservation] = []
        for index, hand in enumerate(hands):
            key = f"{hand.label}-{index}"
            active.add(key)
            trail = self._trails.setdefault(key, deque(maxlen=self._max_length))
            if hand.fingertip is not None:
                trail.append(hand.fingertip)
            tracked.append(hand.with_trail(trail))

        for key in list(self._trails):
            if key not in active:
                del self._trails[key]
        return tracked

    def reset(self) -> None:
        self._trails.clear()
