# Architecture

## Runtime Flow

`vision-studio` starts in `vision_studio.cli`, creates a `VisionConfig`, configures local runtime folders, then runs `VisionStudioApp`.

The app enables the Python network guard before importing runtime vision libraries. For `objects` and `fusion`, it verifies and loads the local YOLO model before opening the webcam. It then opens the webcam with OpenCV, keeps frames in memory, overlays detections or hand landmarks, displays the result in an OpenCV window, and exits cleanly on `q` or Escape.

## Vision Modes

`objects` loads a verified local YOLO `.pt` model from `models/`, runs CPU inference, filters ignored labels such as the noisy default `remote`, and draws boxes, labels, counts, and tracking trails.

`hands` uses the pinned MediaPipe legacy hands backend, draws 21-point landmarks, and keeps fingertip trails. It does not require a YOLO model or a separate `.task` model file.

`fusion` combines object detection and hand landmarks when the locked MediaPipe backend is available. If hand tracking is unavailable, it continues locally with object detection only and prints a warning.

## Outputs

Runtime config files are kept under `outputs/runtime/`. Screenshots are saved under `outputs/screenshots/` only after the user presses `s`.

The optional mirror mode flips each frame immediately after capture. Detection,
hand tracking, display, and manual screenshots all use the same displayed frame.

## Cleanup

The app releases the OpenCV camera, destroys OpenCV windows, closes MediaPipe hands, and restores the Python socket implementation when the runtime exits.
