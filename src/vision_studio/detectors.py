from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from .config import DEFAULT_IGNORED_LABELS, DEFAULT_MODEL, DEFAULT_YOLO_SIZE, clamp_confidence, normalize_label_filter, validate_yolo_size
from .runtime import configure_local_runtime_paths
from .security import SecurityError, TrustedModel, block_network_connections, verify_trusted_model

HAND_PROCESSING_MAX_WIDTH = 640


class DependencyError(RuntimeError):
    pass


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Detection:
    box: tuple[int, int, int, int]
    label: str
    confidence: float
    track_id: int | None = None

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def with_tracking(self, track_id: int) -> "Detection":
        return replace(self, track_id=track_id)


@dataclass(frozen=True)
class HandObservation:
    label: str
    confidence: float
    landmarks: tuple[tuple[int, int], ...]
    trail: tuple[tuple[int, int], ...] = ()

    @property
    def fingertip(self) -> tuple[int, int] | None:
        if len(self.landmarks) <= 8:
            return None
        return self.landmarks[8]

    def with_trail(self, trail: Iterable[tuple[int, int]]) -> "HandObservation":
        return replace(self, trail=tuple(trail))


class ObjectDetector:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        confidence: float = 0.35,
        *,
        model_sha256: str | None = None,
        ignored_labels: Iterable[str] | str | None = DEFAULT_IGNORED_LABELS,
        yolo_size: int = DEFAULT_YOLO_SIZE,
        outputs_dir: Path = Path("outputs"),
        workspace_root: Path | None = None,
    ) -> None:
        self.confidence = clamp_confidence(confidence)
        self.ignored_labels = normalize_label_filter(ignored_labels)
        self.yolo_size = validate_yolo_size(yolo_size)
        self.trusted_model = verify_trusted_model(
            model_name,
            workspace_root=workspace_root,
            expected_sha256=model_sha256,
        )
        self.model_name = str(self.trusted_model.path.relative_to(Path(workspace_root or Path.cwd()).resolve()))
        self.model = self._load_local_model(self.trusted_model, outputs_dir, workspace_root)
        self.names = getattr(self.model, "names", {}) or {}

    def _load_local_model(self, trusted_model: TrustedModel, outputs_dir: Path, workspace_root: Path | None):
        configure_local_runtime_paths(outputs_dir, workspace_root)
        with block_network_connections():
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise DependencyError("Install the locked runtime dependencies first: uv sync --locked") from exc

            try:
                return YOLO(str(trusted_model.path))
            except Exception as exc:
                raise ModelLoadError(f"Could not load verified local YOLO model: {trusted_model.path}") from exc

    def set_confidence(self, confidence: float) -> float:
        self.confidence = clamp_confidence(confidence)
        return self.confidence

    def set_ignored_labels(self, ignored_labels: Iterable[str] | str | None) -> tuple[str, ...]:
        self.ignored_labels = normalize_label_filter(ignored_labels)
        return self.ignored_labels

    def set_yolo_size(self, yolo_size: int) -> int:
        self.yolo_size = validate_yolo_size(yolo_size)
        return self.yolo_size

    def predict(self, frame) -> list[Detection]:
        with block_network_connections():
            results = self.model.predict(
                frame,
                conf=self.confidence,
                imgsz=self.yolo_size,
                device="cpu",
                verbose=False,
                save=False,
                show=False,
                stream=False,
            )
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        detections: list[Detection] = []
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
        classes = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else boxes.cls

        for box, confidence, class_id in zip(xyxy, confs, classes, strict=False):
            x1, y1, x2, y2 = (int(round(value)) for value in box[:4])
            label = self.names.get(int(class_id), str(int(class_id)))
            if label.lower() in self.ignored_labels:
                continue
            detections.append(Detection((x1, y1, x2, y2), label, float(confidence)))
        return detections


class HandDetector:
    def __init__(
        self,
        max_num_hands: int = 2,
        *,
        max_process_width: int = HAND_PROCESSING_MAX_WIDTH,
        outputs_dir: Path = Path("outputs"),
        workspace_root: Path | None = None,
    ) -> None:
        self._hands = None
        self.max_process_width = max(1, int(max_process_width))

        configure_local_runtime_paths(outputs_dir, workspace_root)
        with block_network_connections():
            try:
                import mediapipe as mp
            except ImportError as exc:
                raise DependencyError("Install the locked runtime dependencies first: uv sync --locked") from exc

            solutions = getattr(mp, "solutions", None)
            hands_module = getattr(solutions, "hands", None) if solutions is not None else None
            if hands_module is None:
                raise DependencyError(
                    "Hand tracking requires the locked MediaPipe legacy hands backend. "
                    "Run uv sync --locked and keep mediapipe pinned to 0.10.21."
                )

            try:
                self._hands = hands_module.Hands(
                    static_image_mode=False,
                    max_num_hands=max_num_hands,
                    model_complexity=0,
                    min_detection_confidence=0.55,
                    min_tracking_confidence=0.5,
                )
            except SecurityError:
                raise
            except Exception as exc:
                raise DependencyError("Could not start the local MediaPipe hand tracker.") from exc

    def detect(self, frame) -> list[HandObservation]:
        with block_network_connections():
            import cv2

            height, width = frame.shape[:2]
            process_frame = _resize_for_hand_tracking(cv2, frame, self.max_process_width)
            rgb = cv2.cvtColor(process_frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self._hands.process(rgb)
            return self._observations_from_legacy_result(results, width, height)

    def _observations_from_legacy_result(self, results, width: int, height: int) -> list[HandObservation]:
        if not results.multi_hand_landmarks:
            return []
        hands: list[HandObservation] = []
        handedness = results.multi_handedness or []
        for index, landmark_set in enumerate(results.multi_hand_landmarks):
            classification = handedness[index].classification[0] if index < len(handedness) else None
            label = classification.label if classification else f"Hand {index + 1}"
            confidence = float(classification.score) if classification else 0.0
            hands.append(
                HandObservation(
                    label=label,
                    confidence=confidence,
                    landmarks=self._normalized_points(landmark_set.landmark, width, height),
                )
            )
        return hands

    def _normalized_points(self, landmarks, width: int, height: int) -> tuple[tuple[int, int], ...]:
        return tuple(
            (
                int(max(0, min(width - 1, landmark.x * width))),
                int(max(0, min(height - 1, landmark.y * height))),
            )
            for landmark in landmarks
        )

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()


def _resize_for_hand_tracking(cv2, frame, max_width: int):
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / width
    target_size = (max_width, max(1, int(round(height * scale))))
    return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
