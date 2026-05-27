# Architecture

## Runtime Flow

`vision-studio` starts in `vision_studio.cli`, creates a `VisionConfig`, configures local runtime folders, then runs `VisionStudioApp`.

The app enables the Python network guard before importing runtime vision libraries. For `objects` and `fusion`, it verifies and loads the local YOLO model before opening the webcam. It then opens the webcam with OpenCV, requests fast `640x480` capture, keeps frames in memory, overlays detections or hand landmarks, displays the result in a larger `1600x900` OpenCV window, and exits cleanly on `q` or Escape.

## Vision Modes

`objects` loads a verified local YOLO `.pt` model from `models/`, submits frames to a local background inference worker every configured N frames, filters ignored labels such as the noisy default `remote`, and draws the latest completed boxes, labels, and counts without blocking the display loop. Person detections use subtle corner markers to keep the camera view readable.

`hands` uses the pinned MediaPipe legacy hands backend in a local background worker, draws the latest completed 21-point landmarks, and keeps fingertip trails without blocking the display loop. It does not require a YOLO model or a separate `.task` model file.

`fusion` combines async cached YOLO object detections with async cached hand landmarks when the locked MediaPipe backend is available. If hand tracking is unavailable, it continues locally with object detection only and prints a warning.

Fruit Ninja is a runtime overlay toggled with `n`. While active, the app skips
YOLO entirely, keeps `640x480` capture at 30 FPS, uses an in-process async
MediaPipe hand tracker, renders local PNG sprites from
`fruit_ninja_assets_split/fruit_ninja_assets_split/game_ready_128`, and resizes
the OpenCV window to `1600x900`. Pressing `n` again returns to the current
normal vision mode with `640x480` capture and the same `1600x900` display
window. Pressing `r` while active
restarts the game. Levels increase with score, raising fruit speed, spawn burst
size, and the active fruit cap.

## Outputs

Runtime config files are kept under `outputs/runtime/`. Screenshots are saved under `outputs/screenshots/` only after the user presses `s`.

The optional mirror mode flips each frame immediately after capture. Detection,
hand tracking, display, and manual screenshots all use the same displayed frame.

## Cleanup

The app releases the OpenCV camera, destroys OpenCV windows, closes MediaPipe hands, and restores the Python socket implementation when the runtime exits.
