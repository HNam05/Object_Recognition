from __future__ import annotations

import os
from collections import Counter
from dataclasses import replace
from time import monotonic

from rich.console import Console

from .config import CONFIDENCE_STEP, VisionConfig, clamp_confidence, normalize_label_filter
from .detectors import DependencyError, HandDetector, ModelLoadError, ObjectDetector
from .drawing import draw_detections, draw_hands, draw_hud
from .fps import FpsMeter
from .modes import VisionMode, cycle_mode
from .outputs import save_screenshot
from .security import SecurityError, block_network_connections
from .trackers import CentroidTracker, HandTrailTracker


class CameraOpenError(RuntimeError):
    pass


class VisionStudioApp:
    def __init__(self, config: VisionConfig, console: Console | None = None) -> None:
        self.config = config
        self.console = console or Console()
        self.hud_enabled = True
        self._object_detector: ObjectDetector | None = None
        self._hand_detector: HandDetector | None = None
        self._hand_tracking_error: str | None = None
        self._object_tracker = CentroidTracker()
        self._hand_tracker = HandTrailTracker()

    def run(self) -> None:
        with block_network_connections():
            import cv2

            if self.config.mode in {VisionMode.OBJECTS, VisionMode.FUSION}:
                self._ensure_object_detector()

            camera_api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            capture = cv2.VideoCapture(self.config.camera, camera_api)
            if not capture.isOpened():
                raise CameraOpenError(
                    f"Could not open webcam index {self.config.camera}. "
                    "Try --camera 1, close other camera apps, or allow camera permissions."
                )

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)

            self.console.print(
                f"[bold green]AI Vision Studio[/] running locally on camera {self.config.camera}. "
                "Press [bold]q[/] to quit."
            )
            cv2.namedWindow("AI Vision Studio", cv2.WINDOW_NORMAL)

            fps = FpsMeter()
            screenshot_message: str | None = None
            screenshot_message_until = 0.0

            try:
                while True:
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise CameraOpenError("The webcam opened but did not return frames.")
                    if self.config.mirror:
                        frame = cv2.flip(frame, 1)

                    object_counts: Counter[str] = Counter()
                    hand_count = 0
                    mode = self.config.mode

                    if mode in {VisionMode.OBJECTS, VisionMode.FUSION}:
                        detections = self._ensure_object_detector().predict(frame)
                        tracked_detections = self._object_tracker.update(detections)
                        object_counts = draw_detections(frame, tracked_detections)

                    if mode in {VisionMode.HANDS, VisionMode.FUSION}:
                        if self._hand_tracking_error is not None:
                            if mode is VisionMode.HANDS:
                                raise DependencyError(self._hand_tracking_error)
                            hands = []
                        else:
                            try:
                                hands = self._hand_tracker.update(self._ensure_hand_detector().detect(frame))
                            except DependencyError as exc:
                                if mode is VisionMode.HANDS:
                                    raise
                                self._disable_hand_tracking(exc)
                                hands = []
                            except SecurityError:
                                raise
                            except Exception as exc:
                                if mode is VisionMode.HANDS:
                                    raise DependencyError("Hand tracking failed during runtime.") from exc
                                self._disable_hand_tracking(DependencyError("Hand tracking failed during runtime."))
                                hands = []
                        hand_count = len(hands)
                        draw_hands(frame, hands)

                    current_fps = fps.tick()
                    low_fps = fps.ready and current_fps < 10
                    if monotonic() > screenshot_message_until:
                        screenshot_message = None

                    draw_hud(
                        frame,
                        mode=mode,
                        fps=current_fps,
                        confidence=self.config.confidence,
                        model_name=self._active_model_name,
                        object_counts=object_counts,
                        hand_count=hand_count,
                        hud_enabled=self.hud_enabled,
                        mirror_enabled=self.config.mirror,
                        ignored_labels=self.config.ignored_labels,
                        screenshot_message=screenshot_message,
                        low_fps=low_fps,
                    )

                    cv2.imshow("AI Vision Studio", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("m"):
                        try:
                            self._set_mode(cycle_mode(self.config.mode))
                        except (DependencyError, ModelLoadError, SecurityError) as exc:
                            self.console.print(f"[yellow]Could not switch mode:[/] {exc}")
                    elif key == ord("h"):
                        self.hud_enabled = not self.hud_enabled
                    elif key == ord("f"):
                        self._toggle_mirror()
                    elif key == ord("r"):
                        self._toggle_ignored_label("remote")
                    elif key == ord("s"):
                        path = save_screenshot(frame, self.config.outputs_dir, self.config.workspace_root)
                        screenshot_message = f"saved {path.name}"
                        screenshot_message_until = monotonic() + 2.0
                        self.console.print(f"[green]Saved screenshot:[/] {path}")
                    elif key in (ord("+"), ord("=")):
                        self._set_confidence(self.config.confidence + CONFIDENCE_STEP)
                    elif key in (ord("-"), ord("_")):
                        self._set_confidence(self.config.confidence - CONFIDENCE_STEP)
            finally:
                capture.release()
                cv2.destroyAllWindows()
                if self._hand_detector is not None:
                    self._hand_detector.close()

    @property
    def _active_model_name(self) -> str:
        if self._object_detector is None:
            return self.config.model
        return self._object_detector.model_name

    def _ensure_object_detector(self) -> ObjectDetector:
        if self._object_detector is None:
            self.console.print(f"[cyan]Loading YOLO model[/] {self.config.model} on CPU...")
            try:
                self._object_detector = ObjectDetector(
                    self.config.model,
                    self.config.confidence,
                    model_sha256=self.config.model_sha256,
                    ignored_labels=self.config.ignored_labels,
                    outputs_dir=self.config.outputs_dir,
                    workspace_root=self.config.workspace_root,
                )
            except (DependencyError, ModelLoadError, SecurityError):
                raise
            except Exception as exc:
                raise ModelLoadError(f"YOLO initialization failed: {exc}") from exc
            self.console.print(f"[green]Verified local model:[/] {self._object_detector.model_name}")
        return self._object_detector

    def _ensure_hand_detector(self) -> HandDetector:
        if self._hand_tracking_error is not None:
            raise DependencyError(self._hand_tracking_error)
        if self._hand_detector is None:
            self.console.print("[cyan]Starting MediaPipe hand tracker[/]...")
            self._hand_detector = HandDetector(
                outputs_dir=self.config.outputs_dir,
                workspace_root=self.config.workspace_root,
            )
        return self._hand_detector

    def _disable_hand_tracking(self, exc: DependencyError) -> None:
        self._hand_tracking_error = str(exc)
        self.console.print(
            "[yellow]Hand tracking unavailable; continuing fusion with object detection only.[/] "
            f"{self._hand_tracking_error}"
        )

    def _set_mode(self, mode: VisionMode) -> None:
        if mode in {VisionMode.OBJECTS, VisionMode.FUSION}:
            self._ensure_object_detector()
        self.config = replace(self.config, mode=mode)
        self.console.print(f"[bold]Mode:[/] {mode.value}")

    def _set_confidence(self, value: float) -> None:
        confidence = clamp_confidence(value)
        self.config = replace(self.config, confidence=confidence)
        if self._object_detector is not None:
            self._object_detector.set_confidence(confidence)
        self.console.print(f"[bold]Confidence:[/] {confidence:.0%}")

    def _toggle_mirror(self) -> None:
        self.config = replace(self.config, mirror=not self.config.mirror)
        self._object_tracker.reset()
        self._hand_tracker.reset()
        state = "on" if self.config.mirror else "off"
        self.console.print(f"[bold]Mirror:[/] {state}")

    def _toggle_ignored_label(self, label: str) -> None:
        normalized = normalize_label_filter(label)
        if not normalized:
            return
        label_name = normalized[0]
        labels = list(self.config.ignored_labels)
        if label_name in labels:
            labels.remove(label_name)
            action = "showing"
        else:
            labels.append(label_name)
            action = "suppressing"

        self.config = replace(self.config, ignored_labels=tuple(labels))
        if self._object_detector is not None:
            self._object_detector.set_ignored_labels(self.config.ignored_labels)
        self.console.print(f"[bold]Object filter:[/] {action} {label_name}")
