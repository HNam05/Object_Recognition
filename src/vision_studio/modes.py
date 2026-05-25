from __future__ import annotations

from enum import Enum


class VisionMode(str, Enum):
    OBJECTS = "objects"
    HANDS = "hands"
    FUSION = "fusion"

    @classmethod
    def parse(cls, value: str | "VisionMode") -> "VisionMode":
        if isinstance(value, cls):
            return value
        normalized = value.lower().strip()
        for mode in cls:
            if mode.value == normalized:
                return mode
        valid = ", ".join(mode.value for mode in cls)
        raise ValueError(f"Unknown mode '{value}'. Expected one of: {valid}.")


MODE_ORDER = (VisionMode.OBJECTS, VisionMode.HANDS, VisionMode.FUSION)


def cycle_mode(mode: str | VisionMode) -> VisionMode:
    current = VisionMode.parse(mode)
    index = MODE_ORDER.index(current)
    return MODE_ORDER[(index + 1) % len(MODE_ORDER)]

