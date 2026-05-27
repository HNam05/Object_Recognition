from __future__ import annotations

import os
from collections import Counter
from dataclasses import replace
from time import monotonic

from rich.console import Console

from .async_hands import AsyncHandTracker
from .async_objects import AsyncObjectTracker
from .config import CONFIDENCE_STEP, VisionConfig, clamp_confidence, normalize_label_filter
from .detectors import DependencyError, Detection, HandDetector, HandObservation, ModelLoadError, ObjectDetector
from .drawing import draw_detections, draw_hands, draw_hud
from .fps import FpsMeter
from .fruit_ninja import (
    FRUIT_NINJA_CAPTURE_FPS,
    FRUIT_NINJA_CAPTURE_SIZE,
    FRUIT_NINJA_HAND_WIDTH,
    FRUIT_NINJA_WINDOW_SIZE,
    FruitNinjaAssets,
    FruitNinjaGame,
    load_fruit_ninja_assets,
)
from .modes import VisionMode, cycle_mode
from .outputs import save_screenshot
from .security import SecurityError, block_network_connections
from .trackers import CentroidTracker, HandTrailTracker

WINDOW_NAME = "AI Vision Studio"
STANDARD_CAPTURE_FPS = 30
STANDARD_WINDOW_SIZE = (1600, 900)


class CameraOpenError(RuntimeError):
    pass


class VisionStudioApp:
    def __init__(self, config: VisionConfig, console: Console | None = None) -> None:
        self.config = config
        self.console = console or Console()
        self.hud_enabled = True
        self._object_detector: ObjectDetector | None = None
        self._hand_tracking_error: str | None = None
        self._object_tracker = CentroidTracker()
        self._object_async_tracker: AsyncObjectTracker | None = None
        self._last_object_result_sequence = 0
        self._hand_async_tracker: AsyncHandTracker | None = None
        self._last_hand_result_sequence = 0
        self._hand_tracker = HandTrailTracker()
        self._standard_hands: list[HandObservation] = []
        self._cached_object_detections: list[Detection] | None = None
        self._object_frame_index = 0
        self.fruit_ninja_enabled = False
        self._fruit_ninja_assets: FruitNinjaAssets | None = None
        self._fruit_ninja_game: FruitNinjaGame | None = None
        self._fruit_ninja_hand_tracker: AsyncHandTracker | None = None
        self._fruit_ninja_hands: list[HandObservation] = []
        self._fruit_ninja_last_hand_sequence = 0
        self._fruit_ninja_last_frame_time: float | None = None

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

            self._apply_standard_capture(cv2, capture)

            self.console.print(
                f"[bold green]AI Vision Studio[/] running locally on camera {self.config.camera}. "
                "Press [bold]q[/] to quit or [bold]n[/] for Fruit Ninja."
            )
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            self._resize_standard_window(cv2)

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

                    current_fps = fps.tick()
                    low_fps = fps.ready and current_fps < 10
                    if monotonic() > screenshot_message_until:
                        screenshot_message = None

                    self._render_frame(
                        frame,
                        current_fps=current_fps,
                        screenshot_message=screenshot_message,
                        low_fps=low_fps,
                    )

                    cv2.imshow(WINDOW_NAME, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("n"):
                        try:
                            self._toggle_fruit_ninja(cv2, capture)
                        except (DependencyError, SecurityError) as exc:
                            self.console.print(f"[yellow]Could not start Fruit Ninja:[/] {exc}")
                    elif key == ord("m") and not self.fruit_ninja_enabled:
                        try:
                            self._set_mode(cycle_mode(self.config.mode))
                        except (DependencyError, ModelLoadError, SecurityError) as exc:
                            self.console.print(f"[yellow]Could not switch mode:[/] {exc}")
                    elif key == ord("h"):
                        self.hud_enabled = not self.hud_enabled
                    elif key == ord("f"):
                        self._toggle_mirror()
                    elif key == ord("r") and self.fruit_ninja_enabled:
                        self._restart_fruit_ninja()
                    elif key == ord("r") and not self.fruit_ninja_enabled:
                        self._toggle_ignored_label("remote")
                    elif key == ord("s"):
                        path = save_screenshot(frame, self.config.outputs_dir, self.config.workspace_root)
                        screenshot_message = f"saved {path.name}"
                        screenshot_message_until = monotonic() + 2.0
                        self.console.print(f"[green]Saved screenshot:[/] {path}")
                    elif key in (ord("+"), ord("=")) and not self.fruit_ninja_enabled:
                        self._set_confidence(self.config.confidence + CONFIDENCE_STEP)
                    elif key in (ord("-"), ord("_")) and not self.fruit_ninja_enabled:
                        self._set_confidence(self.config.confidence - CONFIDENCE_STEP)
            finally:
                self._close_fruit_ninja_hand_tracker()
                self._close_hand_async_tracker()
                self._close_object_async_tracker()
                capture.release()
                cv2.destroyAllWindows()

    def _render_frame(
        self,
        frame,
        *,
        current_fps: float,
        screenshot_message: str | None,
        low_fps: bool,
    ) -> None:
        if self.fruit_ninja_enabled:
            self._render_fruit_ninja_frame(frame, current_fps=current_fps)
            return
        self._render_standard_vision_frame(
            frame,
            current_fps=current_fps,
            screenshot_message=screenshot_message,
            low_fps=low_fps,
        )

    def _render_standard_vision_frame(
        self,
        frame,
        *,
        current_fps: float,
        screenshot_message: str | None,
        low_fps: bool,
    ) -> None:
        object_counts: Counter[str] = Counter()
        hand_count = 0
        mode = self.config.mode

        if mode in {VisionMode.OBJECTS, VisionMode.FUSION}:
            tracked_detections = self._tracked_object_detections(frame)
            object_counts = draw_detections(frame, tracked_detections)

        if mode in {VisionMode.HANDS, VisionMode.FUSION}:
            hands = self._tracked_hands(frame, required=mode is VisionMode.HANDS)
            hand_count = len(hands)
            draw_hands(frame, hands)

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

    def _render_fruit_ninja_frame(self, frame, *, current_fps: float) -> None:
        hands, collision_hands = self._fruit_ninja_hands_for_frame(frame)
        blade_trails = self._blade_trails_from_hands(hands)
        collision_trails = self._blade_trails_from_hands(collision_hands)
        game = self._ensure_fruit_ninja_game()
        game.update(frame.shape, collision_trails, dt_seconds=self._fruit_ninja_dt())
        game.draw(frame, blade_trails, fps=current_fps, hud_enabled=self.hud_enabled)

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
                    yolo_size=self.config.yolo_size,
                    outputs_dir=self.config.outputs_dir,
                    workspace_root=self.config.workspace_root,
                )
            except (DependencyError, ModelLoadError, SecurityError):
                raise
            except Exception as exc:
                raise ModelLoadError(f"YOLO initialization failed: {exc}") from exc
            self.console.print(f"[green]Verified local model:[/] {self._object_detector.model_name}")
        return self._object_detector

    def _tracked_object_detections(self, frame) -> list[Detection]:
        should_submit_frame = self._object_frame_index % self.config.object_every == 0
        tracker = self._ensure_object_async_tracker()
        if should_submit_frame:
            tracker.submit(frame)

        result = tracker.latest()
        if result is not None and result.sequence != self._last_object_result_sequence:
            self._last_object_result_sequence = result.sequence
            self._cached_object_detections = self._object_tracker.update(list(result.detections))
        self._object_frame_index += 1
        return list(self._cached_object_detections or [])

    def _ensure_object_async_tracker(self) -> AsyncObjectTracker:
        if self._object_async_tracker is None:
            detector = self._ensure_object_detector()
            tracker = AsyncObjectTracker(lambda: detector)
            tracker.start()
            self._object_async_tracker = tracker
        return self._object_async_tracker

    def _close_object_async_tracker(self) -> None:
        if self._object_async_tracker is not None:
            self._object_async_tracker.close()
            self._object_async_tracker = None

    def _ensure_hand_async_tracker(self) -> AsyncHandTracker:
        if self._hand_tracking_error is not None:
            raise DependencyError(self._hand_tracking_error)
        if self._hand_async_tracker is None:
            self.console.print("[cyan]Starting MediaPipe hand tracker[/]...")
            tracker = AsyncHandTracker(
                lambda: HandDetector(
                    outputs_dir=self.config.outputs_dir,
                    workspace_root=self.config.workspace_root,
                ),
                thread_name="standard-hands",
            )
            tracker.start()
            self._hand_async_tracker = tracker
        return self._hand_async_tracker

    def _close_hand_async_tracker(self) -> None:
        if self._hand_async_tracker is not None:
            self._hand_async_tracker.close()
            self._hand_async_tracker = None

    def _tracked_hands(self, frame, *, required: bool) -> list[HandObservation]:
        if self._hand_tracking_error is not None:
            if required:
                raise DependencyError(self._hand_tracking_error)
            return []
        try:
            tracker = self._ensure_hand_async_tracker()
            tracker.submit(frame)
            result = tracker.latest()
            if result is None:
                self._hand_tracker.reset()
                self._standard_hands = []
                return []
            if result.sequence != self._last_hand_result_sequence:
                self._last_hand_result_sequence = result.sequence
                self._standard_hands = self._hand_tracker.update(list(result.hands))
            return list(self._standard_hands)
        except DependencyError as exc:
            if required:
                raise
            self._disable_hand_tracking(exc)
            return []
        except SecurityError:
            raise
        except Exception as exc:
            if required:
                raise DependencyError("Hand tracking failed during runtime.") from exc
            self._disable_hand_tracking(DependencyError("Hand tracking failed during runtime."))
            return []

    def _blade_trails_from_hands(self, hands: list[HandObservation]) -> tuple[tuple[tuple[int, int], ...], ...]:
        trails: list[tuple[tuple[int, int], ...]] = []
        for hand in hands:
            if hand.trail:
                trails.append(tuple(hand.trail))
            elif hand.fingertip is not None:
                trails.append((hand.fingertip,))
        return tuple(trails)

    def _ensure_fruit_ninja_game(self) -> FruitNinjaGame:
        if self._fruit_ninja_game is not None:
            return self._fruit_ninja_game
        if self._fruit_ninja_assets is None:
            self._fruit_ninja_assets = load_fruit_ninja_assets(self.config.workspace_root)
        self._fruit_ninja_game = FruitNinjaGame(self._fruit_ninja_assets)
        return self._fruit_ninja_game

    def _ensure_fruit_ninja_hand_tracker(self) -> AsyncHandTracker:
        if self._fruit_ninja_hand_tracker is None:
            tracker = AsyncHandTracker(
                lambda: HandDetector(
                    max_process_width=FRUIT_NINJA_HAND_WIDTH,
                    outputs_dir=self.config.outputs_dir,
                    workspace_root=self.config.workspace_root,
                ),
                thread_name="fruit-ninja-hands",
            )
            tracker.start()
            self._fruit_ninja_hand_tracker = tracker
        return self._fruit_ninja_hand_tracker

    def _close_fruit_ninja_hand_tracker(self) -> None:
        if self._fruit_ninja_hand_tracker is not None:
            self._fruit_ninja_hand_tracker.close()
            self._fruit_ninja_hand_tracker = None

    def _fruit_ninja_hands_for_frame(
        self,
        frame,
    ) -> tuple[list[HandObservation], list[HandObservation]]:
        tracker = self._ensure_fruit_ninja_hand_tracker()
        tracker.submit(frame)
        result = tracker.latest()
        if result is None:
            self._hand_tracker.reset()
            self._fruit_ninja_hands = []
            return [], []
        if result.sequence == self._fruit_ninja_last_hand_sequence:
            return self._fruit_ninja_hands, []

        self._fruit_ninja_last_hand_sequence = result.sequence
        self._fruit_ninja_hands = self._hand_tracker.update(list(result.hands))
        return self._fruit_ninja_hands, self._fruit_ninja_hands

    def _fruit_ninja_dt(self) -> float:
        now = monotonic()
        previous = self._fruit_ninja_last_frame_time
        self._fruit_ninja_last_frame_time = now
        if previous is None:
            return 1.0 / FRUIT_NINJA_CAPTURE_FPS
        return now - previous

    def _disable_hand_tracking(self, exc: DependencyError) -> None:
        self._hand_tracking_error = str(exc)
        self._reset_hand_tracking(close_async=True)
        self.console.print(
            "[yellow]Hand tracking unavailable; continuing fusion with object detection only.[/] "
            f"{self._hand_tracking_error}"
        )

    def _set_mode(self, mode: VisionMode) -> None:
        if mode is not self.config.mode:
            self._reset_object_tracking()
            self._reset_hand_tracking(close_async=mode not in {VisionMode.HANDS, VisionMode.FUSION})
        if mode in {VisionMode.OBJECTS, VisionMode.FUSION}:
            self._ensure_object_detector()
        self.config = replace(self.config, mode=mode)
        self.console.print(f"[bold]Mode:[/] {mode.value}")

    def _toggle_fruit_ninja(self, cv2_module=None, capture=None) -> None:
        if cv2_module is None:
            import cv2 as cv2_module

        if self.fruit_ninja_enabled:
            self._stop_fruit_ninja(cv2_module, capture)
        else:
            self._start_fruit_ninja(cv2_module, capture)

    def _start_fruit_ninja(self, cv2_module, capture=None) -> None:
        self._reset_object_tracking()
        self._reset_hand_tracking(close_async=True)
        self._ensure_fruit_ninja_hand_tracker()
        game = self._ensure_fruit_ninja_game()
        game.reset()
        self._fruit_ninja_hands = []
        self._fruit_ninja_last_hand_sequence = 0
        self._fruit_ninja_last_frame_time = None
        self._apply_fruit_ninja_capture(cv2_module, capture)
        self.fruit_ninja_enabled = True
        cv2_module.resizeWindow(WINDOW_NAME, *FRUIT_NINJA_WINDOW_SIZE)
        self.console.print("[bold]Fruit Ninja:[/] on")

    def _restart_fruit_ninja(self) -> None:
        game = self._ensure_fruit_ninja_game()
        game.reset()
        self._hand_tracker.reset()
        self._fruit_ninja_hands = []
        self._fruit_ninja_last_hand_sequence = 0
        self._fruit_ninja_last_frame_time = None
        self.console.print("[bold]Fruit Ninja:[/] restarted")

    def _stop_fruit_ninja(self, cv2_module, capture=None) -> None:
        self.fruit_ninja_enabled = False
        self._close_fruit_ninja_hand_tracker()
        self._hand_tracker.reset()
        self._fruit_ninja_hands = []
        self._fruit_ninja_last_hand_sequence = 0
        self._fruit_ninja_last_frame_time = None
        self._restore_standard_capture(cv2_module, capture)
        self._resize_standard_window(cv2_module)
        self.console.print("[bold]Fruit Ninja:[/] off")

    def _resize_standard_window(self, cv2_module) -> None:
        cv2_module.resizeWindow(WINDOW_NAME, *STANDARD_WINDOW_SIZE)

    def _apply_fruit_ninja_capture(self, cv2_module, capture) -> None:
        if capture is None:
            return
        width, height = FRUIT_NINJA_CAPTURE_SIZE
        self._set_capture_property(cv2_module, capture, "CAP_PROP_FRAME_WIDTH", width)
        self._set_capture_property(cv2_module, capture, "CAP_PROP_FRAME_HEIGHT", height)
        self._set_capture_property(cv2_module, capture, "CAP_PROP_FPS", FRUIT_NINJA_CAPTURE_FPS)
        self._set_capture_property(cv2_module, capture, "CAP_PROP_BUFFERSIZE", 1)

    def _restore_standard_capture(self, cv2_module, capture) -> None:
        self._apply_standard_capture(cv2_module, capture)

    def _apply_standard_capture(self, cv2_module, capture) -> None:
        if capture is None:
            return
        self._set_capture_property(cv2_module, capture, "CAP_PROP_FRAME_WIDTH", self.config.width)
        self._set_capture_property(cv2_module, capture, "CAP_PROP_FRAME_HEIGHT", self.config.height)
        self._set_capture_property(cv2_module, capture, "CAP_PROP_FPS", STANDARD_CAPTURE_FPS)
        self._set_capture_property(cv2_module, capture, "CAP_PROP_BUFFERSIZE", 1)

    def _set_capture_property(self, cv2_module, capture, property_name: str, value: float) -> None:
        property_id = getattr(cv2_module, property_name, None)
        if property_id is not None:
            capture.set(property_id, value)

    def _set_confidence(self, value: float) -> None:
        confidence = clamp_confidence(value)
        self.config = replace(self.config, confidence=confidence)
        if self._object_detector is not None:
            self._object_detector.set_confidence(confidence)
            self._reset_object_tracking()
        self.console.print(f"[bold]Confidence:[/] {confidence:.0%}")

    def _toggle_mirror(self) -> None:
        self.config = replace(self.config, mirror=not self.config.mirror)
        self._reset_object_tracking()
        self._reset_hand_tracking(close_async=True)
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
            self._reset_object_tracking()
        self.console.print(f"[bold]Object filter:[/] {action} {label_name}")

    def _reset_object_tracking(self) -> None:
        self._close_object_async_tracker()
        self._object_tracker.reset()
        self._cached_object_detections = None
        self._object_frame_index = 0
        self._last_object_result_sequence = 0

    def _reset_hand_tracking(self, *, close_async: bool = False) -> None:
        if close_async:
            self._close_hand_async_tracker()
        self._hand_tracker.reset()
        self._standard_hands = []
        self._last_hand_result_sequence = 0
