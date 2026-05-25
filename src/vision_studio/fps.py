from __future__ import annotations

from collections import deque
from time import perf_counter


class FpsMeter:
    def __init__(self, window: int = 30) -> None:
        self._window = max(2, window)
        self._samples: deque[float] = deque(maxlen=self._window)
        self._last = perf_counter()

    def tick(self) -> float:
        now = perf_counter()
        delta = max(now - self._last, 1e-6)
        self._last = now
        self._samples.append(1.0 / delta)
        return self.value

    @property
    def value(self) -> float:
        if not self._samples:
            return 0.0
        return sum(self._samples) / len(self._samples)

    @property
    def ready(self) -> bool:
        return len(self._samples) >= min(10, self._window)

