from inspect import signature
from pathlib import Path

import numpy as np

from vision_studio.async_hands import AsyncHandResult
from vision_studio.async_objects import AsyncObjectResult
from vision_studio.app import VisionStudioApp
from vision_studio.cli import run
from vision_studio.detectors import Detection, HandObservation
from vision_studio.config import DEFAULT_CAPTURE_HEIGHT, DEFAULT_CAPTURE_WIDTH, DEFAULT_MODEL, VisionConfig
from vision_studio.modes import VisionMode


class ResetProbe:
    def __init__(self) -> None:
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1


class ObjectDetectorProbe:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, _frame) -> list[Detection]:
        self.calls += 1
        return [Detection((self.calls, 0, self.calls + 10, 10), "person", 0.9)]


class ObjectTrackerProbe:
    def __init__(self) -> None:
        self.calls = 0

    def update(self, detections: list[Detection]) -> list[Detection]:
        self.calls += 1
        return [detection.with_tracking(1) for detection in detections]


class AsyncObjectTrackerProbe:
    def __init__(self) -> None:
        self.submitted_frames = 0
        self.result: AsyncObjectResult | None = None
        self.closed = False

    def submit(self, _frame) -> int:
        self.submitted_frames += 1
        return self.submitted_frames

    def latest(self) -> AsyncObjectResult | None:
        return self.result

    def close(self) -> None:
        self.closed = True


class FruitNinjaGameProbe:
    def __init__(self) -> None:
        self.reset_count = 0
        self.update_count = 0
        self.draw_count = 0
        self.blade_trails: tuple[tuple[tuple[int, int], ...], ...] = ()
        self.hud_enabled = True

    def reset(self) -> None:
        self.reset_count += 1

    def update(self, _frame_shape, blade_trails, *, dt_seconds: float | None = None) -> None:
        self.update_count += 1
        self.blade_trails = tuple(tuple(trail) for trail in blade_trails)

    def draw(self, _frame, _blade_trails, *, fps: float, hud_enabled: bool = True) -> None:
        self.draw_count += 1
        self.hud_enabled = hud_enabled
        assert fps == 30.0


class Cv2Probe:
    CAP_PROP_FRAME_WIDTH = 1
    CAP_PROP_FRAME_HEIGHT = 2
    CAP_PROP_FPS = 3
    CAP_PROP_BUFFERSIZE = 4

    def __init__(self) -> None:
        self.resize_calls: list[tuple[str, int, int]] = []

    def resizeWindow(self, name: str, width: int, height: int) -> None:
        self.resize_calls.append((name, width, height))


class CaptureProbe:
    def __init__(self) -> None:
        self.set_calls: list[tuple[int, float]] = []

    def set(self, property_id: int, value: float) -> None:
        self.set_calls.append((property_id, value))


class FruitNinjaHandTrackerProbe:
    def __init__(self, result: AsyncHandResult | None = None) -> None:
        self.result = result
        self.submitted_frames = 0
        self.closed = False

    def submit(self, _frame) -> int:
        self.submitted_frames += 1
        return self.submitted_frames

    def latest(self) -> AsyncHandResult | None:
        return self.result

    def close(self) -> None:
        self.closed = True


def test_toggle_mirror_resets_in_memory_tracking_state(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="hands", outputs_dir="outputs", workspace_root=tmp_path))
    object_tracker = ResetProbe()
    hand_tracker = ResetProbe()
    app._object_tracker = object_tracker
    app._hand_tracker = hand_tracker

    app._toggle_mirror()

    assert app.config.mirror is True
    assert object_tracker.reset_count == 1
    assert hand_tracker.reset_count == 1


def test_cli_defaults_to_fusion_with_standard_local_yolo_model() -> None:
    parameters = signature(run).parameters
    mode_option = parameters["mode"].default
    model_option = parameters["model"].default
    width_option = parameters["width"].default
    height_option = parameters["height"].default

    assert mode_option.default is VisionMode.FUSION
    assert model_option.default == DEFAULT_MODEL
    assert width_option.default == DEFAULT_CAPTURE_WIDTH
    assert height_option.default == DEFAULT_CAPTURE_HEIGHT


def test_object_scheduler_reuses_cached_detections_between_yolo_frames(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", object_every=2, outputs_dir="outputs", workspace_root=tmp_path))
    async_tracker = AsyncObjectTrackerProbe()
    tracker = ObjectTrackerProbe()
    async_tracker.result = AsyncObjectResult(1, (Detection((1, 0, 11, 10), "person", 0.9),), 1.0)
    app._object_async_tracker = async_tracker  # type: ignore[assignment]
    app._object_tracker = tracker

    first = app._tracked_object_detections(object())
    second = app._tracked_object_detections(object())
    async_tracker.result = AsyncObjectResult(2, (Detection((2, 0, 12, 10), "person", 0.9),), 1.0)
    third = app._tracked_object_detections(object())

    assert async_tracker.submitted_frames == 2
    assert tracker.calls == 2
    assert first == second
    assert third[0].box == (2, 0, 12, 10)


def test_n_toggle_starts_and_stops_fruit_ninja_with_reset(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="hands", outputs_dir="outputs", workspace_root=tmp_path))
    game = FruitNinjaGameProbe()
    cv2 = Cv2Probe()
    capture = CaptureProbe()
    hand_tracker = FruitNinjaHandTrackerProbe()
    standard_hand_tracker = FruitNinjaHandTrackerProbe()
    app._fruit_ninja_game = game
    app._hand_async_tracker = standard_hand_tracker  # type: ignore[assignment]
    app._ensure_fruit_ninja_hand_tracker = lambda: hand_tracker  # type: ignore[method-assign]
    app._close_fruit_ninja_hand_tracker = lambda: hand_tracker.close()  # type: ignore[method-assign]

    app._toggle_fruit_ninja(cv2, capture)
    app._toggle_fruit_ninja(cv2, capture)

    assert game.reset_count == 1
    assert app.fruit_ninja_enabled is False
    assert cv2.resize_calls[0] == ("AI Vision Studio", 1600, 900)
    assert cv2.resize_calls[1] == ("AI Vision Studio", 1600, 900)
    assert capture.set_calls == [
        (1, 640),
        (2, 480),
        (3, 30),
        (4, 1),
        (1, 640),
        (2, 480),
        (3, 30),
        (4, 1),
    ]
    assert hand_tracker.closed is True
    assert standard_hand_tracker.closed is True


def test_standard_capture_requests_30_fps_and_low_buffer(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", outputs_dir="outputs", workspace_root=tmp_path))
    cv2 = Cv2Probe()
    capture = CaptureProbe()

    app._apply_standard_capture(cv2, capture)

    assert capture.set_calls == [
        (1, 640),
        (2, 480),
        (3, 30),
        (4, 1),
    ]


def test_standard_window_uses_large_display_size(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", outputs_dir="outputs", workspace_root=tmp_path))
    cv2 = Cv2Probe()

    app._resize_standard_window(cv2)

    assert cv2.resize_calls == [("AI Vision Studio", 1600, 900)]


def test_standard_hand_tracking_uses_async_cached_results(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", outputs_dir="outputs", workspace_root=tmp_path))
    landmarks = tuple((10, 10) for _ in range(9))
    result = AsyncHandResult(1, (HandObservation("Right", 0.9, landmarks),), 1.0)
    tracker = FruitNinjaHandTrackerProbe(result)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    app._hand_async_tracker = tracker  # type: ignore[assignment]

    first = app._tracked_hands(frame, required=False)
    second = app._tracked_hands(frame, required=False)

    assert len(first) == 1
    assert first[0].trail == ((10, 10),)
    assert second == first
    assert tracker.submitted_frames == 2


def test_standard_hand_tracking_clears_stale_async_result(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", outputs_dir="outputs", workspace_root=tmp_path))
    tracker = FruitNinjaHandTrackerProbe(None)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    app._hand_async_tracker = tracker  # type: ignore[assignment]
    app._standard_hands = [HandObservation("Right", 0.9, tuple((10, 10) for _ in range(9)))]

    hands = app._tracked_hands(frame, required=False)

    assert hands == []
    assert tracker.submitted_frames == 1


def test_r_restarts_fruit_ninja_only_while_active(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", outputs_dir="outputs", workspace_root=tmp_path))
    game = FruitNinjaGameProbe()
    app._fruit_ninja_game = game
    app.fruit_ninja_enabled = True

    app._restart_fruit_ninja()

    assert game.reset_count == 1


def test_fruit_ninja_render_skips_object_detection(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", outputs_dir="outputs", workspace_root=tmp_path))
    detector = ObjectDetectorProbe()
    game = FruitNinjaGameProbe()
    landmarks = tuple((10, 10) for _ in range(9))
    hand = HandObservation("Right", 0.9, landmarks, trail=((10, 10), (40, 40)))
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    app._object_detector = detector
    app._fruit_ninja_game = game
    app.fruit_ninja_enabled = True
    app.hud_enabled = False
    app._fruit_ninja_hands_for_frame = lambda _frame: ([hand], [hand])  # type: ignore[method-assign]
    app._fruit_ninja_dt = lambda: 1 / 30  # type: ignore[method-assign]

    app._render_frame(frame, current_fps=30.0, screenshot_message=None, low_fps=False)

    assert detector.calls == 0
    assert game.update_count == 1
    assert game.draw_count == 1
    assert game.blade_trails == (((10, 10), (40, 40)),)
    assert game.hud_enabled is False


def test_fruit_ninja_trails_update_only_for_new_async_results(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", outputs_dir="outputs", workspace_root=tmp_path))
    landmarks = tuple((10, 10) for _ in range(9))
    result = AsyncHandResult(1, (HandObservation("Right", 0.9, landmarks),), 1.0)
    tracker = FruitNinjaHandTrackerProbe(result)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    app._fruit_ninja_hand_tracker = tracker  # type: ignore[assignment]

    first_hands, first_collision = app._fruit_ninja_hands_for_frame(frame)
    second_hands, second_collision = app._fruit_ninja_hands_for_frame(frame)

    assert len(first_hands) == 1
    assert first_collision == first_hands
    assert second_hands == first_hands
    assert second_collision == []
    assert tracker.submitted_frames == 2


def test_fruit_ninja_stale_async_result_clears_trails(tmp_path: Path) -> None:
    app = VisionStudioApp(VisionConfig(mode="fusion", outputs_dir="outputs", workspace_root=tmp_path))
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    tracker = FruitNinjaHandTrackerProbe(None)
    app._fruit_ninja_hand_tracker = tracker  # type: ignore[assignment]
    app._fruit_ninja_hands = [HandObservation("Right", 0.9, tuple((10, 10) for _ in range(9)))]

    hands, collision = app._fruit_ninja_hands_for_frame(frame)

    assert hands == []
    assert collision == []
