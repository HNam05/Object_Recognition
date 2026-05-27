from __future__ import annotations

from collections import Counter

from .detectors import Detection, HandObservation
from .modes import VisionMode

HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)

PALETTE = (
    (80, 220, 120),
    (80, 180, 255),
    (245, 205, 80),
    (255, 120, 180),
    (165, 130, 255),
    (70, 230, 230),
)


def draw_detections(frame, detections: list[Detection]) -> Counter[str]:
    import cv2

    counts: Counter[str] = Counter()
    for detection in detections:
        counts[detection.label] += 1
        color = color_for_label(detection.label)
        x1, y1, x2, y2 = detection.box
        if detection.label.lower() == "person":
            draw_corner_box(frame, detection.box, color)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        title = f"{detection.label} {detection.confidence:.0%}"
        if detection.track_id is not None:
            title = f"#{detection.track_id} {title}"
        draw_label(frame, title, (x1, max(22, y1 - 8)), color)

    return counts


def draw_hands(frame, hands: list[HandObservation]) -> None:
    import cv2

    for index, hand in enumerate(hands):
        color = PALETTE[(index + 1) % len(PALETTE)]
        for start, end in HAND_CONNECTIONS:
            if start < len(hand.landmarks) and end < len(hand.landmarks):
                cv2.line(frame, hand.landmarks[start], hand.landmarks[end], (8, 12, 16), 5, lineType=cv2.LINE_AA)
                cv2.line(frame, hand.landmarks[start], hand.landmarks[end], color, 2, lineType=cv2.LINE_AA)

        for point_index, point in enumerate(hand.landmarks):
            radius = 5 if point_index in {4, 8, 12, 16, 20} else 3
            cv2.circle(frame, point, radius + 2, (8, 12, 16), -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, point, radius, color, -1, lineType=cv2.LINE_AA)

        if len(hand.trail) > 1:
            for start, end in zip(hand.trail, hand.trail[1:], strict=False):
                cv2.line(frame, start, end, (8, 12, 16), 5, lineType=cv2.LINE_AA)
                cv2.line(frame, start, end, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        if hand.fingertip is not None:
            draw_label(frame, f"{hand.label} {hand.confidence:.0%}", (hand.fingertip[0] + 10, hand.fingertip[1] - 10), color)


def draw_hud(
    frame,
    *,
    mode: VisionMode,
    fps: float,
    confidence: float,
    model_name: str,
    object_counts: Counter[str],
    hand_count: int,
    hud_enabled: bool,
    mirror_enabled: bool,
    ignored_labels: tuple[str, ...],
    screenshot_message: str | None,
    low_fps: bool,
) -> None:
    import cv2

    if not hud_enabled:
        return

    height, width = frame.shape[:2]
    panel_width = min(540, width - 24)
    panel_height = 178
    x, y = 14, 14
    draw_panel(frame, (x, y), (x + panel_width, y + panel_height))

    title_color = (245, 245, 245)
    accent = (80, 220, 120) if not low_fps else (80, 160, 255)
    draw_text(frame, "AI Vision Studio", (x + 18, y + 36), scale=0.74, color=title_color, thickness=2)
    cv2.circle(frame, (x + panel_width - 28, y + 27), 8, accent, -1, lineType=cv2.LINE_AA)

    status = "LOW FPS" if low_fps else "LIVE"
    line_1 = f"Mode: {mode.value.upper()}    FPS: {fps:4.1f}    {status}"
    line_2 = f"Model: {compact_model_name(model_name)}    Conf: {confidence:.0%}"
    filters = ",".join(ignored_labels) if ignored_labels else "none"
    line_3 = f"Mirror: {'ON' if mirror_enabled else 'OFF'}    Ignore: {filters}"
    draw_text(frame, line_1, (x + 18, y + 70), scale=0.58)
    draw_text(frame, line_2, (x + 18, y + 100), scale=0.58)
    draw_text(frame, line_3, (x + 18, y + 130), scale=0.58)

    if object_counts:
        top_counts = "  ".join(f"{name}:{count}" for name, count in object_counts.most_common(4))
    else:
        top_counts = "objects: none"
    draw_text(frame, f"{top_counts}    hands:{hand_count}", (x + 18, y + 160), scale=0.56)

    help_text = "q quit   n fruit   m mode   s shot   h hud   f flip   r remote   +/- conf"
    draw_bottom_strip(frame, help_text)

    if screenshot_message:
        draw_label(frame, screenshot_message, (18, height - 48), (80, 220, 120))


def draw_panel(frame, top_left: tuple[int, int], bottom_right: tuple[int, int]) -> None:
    import cv2

    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, (8, 12, 16), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(overlay, top_left, bottom_right, (80, 220, 120), 1, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)


def draw_corner_box(frame, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    import cv2

    x1, y1, x2, y2 = box
    corner = max(16, min(42, (x2 - x1) // 6, (y2 - y1) // 6))
    muted = tuple(max(40, int(channel * 0.7)) for channel in color)
    segments = (
        ((x1, y1), (x1 + corner, y1)),
        ((x1, y1), (x1, y1 + corner)),
        ((x2, y1), (x2 - corner, y1)),
        ((x2, y1), (x2, y1 + corner)),
        ((x1, y2), (x1 + corner, y2)),
        ((x1, y2), (x1, y2 - corner)),
        ((x2, y2), (x2 - corner, y2)),
        ((x2, y2), (x2, y2 - corner)),
    )
    for start, end in segments:
        cv2.line(frame, start, end, muted, 1, lineType=cv2.LINE_AA)


def draw_bottom_strip(frame, text: str) -> None:
    import cv2

    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - 38), (width, height), (8, 12, 16), -1, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    draw_text(frame, text, (18, height - 14), scale=0.56, color=(245, 245, 245))


def draw_label(frame, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    import cv2

    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    x = max(4, min(x, frame.shape[1] - text_width - pad * 2 - 4))
    y = max(text_height + pad + 4, min(y, frame.shape[0] - baseline - 4))
    cv2.rectangle(frame, (x, y - text_height - pad), (x + text_width + pad * 2, y + baseline + pad // 2), (20, 24, 28), -1)
    cv2.rectangle(frame, (x, y - text_height - pad), (x + text_width + pad * 2, y + baseline + pad // 2), color, 1)
    cv2.putText(frame, text, (x + pad, y), font, scale, (245, 245, 245), thickness, cv2.LINE_AA)


def draw_text(
    frame,
    text: str,
    origin: tuple[int, int],
    *,
    scale: float = 0.5,
    color: tuple[int, int, int] = (220, 230, 235),
    thickness: int = 1,
) -> None:
    import cv2

    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def compact_model_name(model_name: str) -> str:
    return model_name.replace("\\", "/").split("/")[-1]


def color_for_label(label: str) -> tuple[int, int, int]:
    return PALETTE[sum(ord(char) for char in label) % len(PALETTE)]
