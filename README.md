# Webcam AI Vision Studio

A CPU-friendly computer vision playground for a laptop webcam. It combines
OpenCV video capture, Ultralytics YOLO object detection, MediaPipe hand
landmarks, hand fingertip trails, screenshots, and a live HUD.





## Quick start on Windows

From this folder in PowerShell:

```powershell
.\setup.cmd
```

Place the reviewed YOLO model artifact and SHA-256 sidecar here:

```text
models/yolo11n.pt
models/yolo11n.pt.sha256
```

Then start object detection plus hand tracking:

```powershell
.\run-fusion.cmd
```

The default balanced profile runs YOLO at `--yolo-size 416` every
`--object-every 2` frames. Add those options to the command to tune speed or
accuracy.

Normal object/fusion mode requests `640x480` capture at 30 FPS and displays it
in a larger `1600x900` OpenCV window. YOLO and hand tracking run in local
background workers so the display can stay smooth while detections update as CPU
inference finishes.

For a webcam-only hand tracking smoke test without YOLO:

```powershell
.\run-hands.cmd
```

If camera `0` does not open, edit the run script or pass `--camera 1` to the
underlying command.

## Manual setup

This repository uses `uv` so the runtime stays isolated from your system
Python. If `uv` has trouble with its default cache directory on Windows or
OneDrive, pin it to a short local path first:

```powershell
$env:UV_CACHE_DIR = "C:\tmp\vision-studio-uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "C:\tmp\vision-studio-uv-python"
uv sync --locked
```

The app is strict-offline at runtime. It will not download YOLO weights for you.
Place trusted model files under `models/`, and provide a SHA-256 digest either
with `--model-sha256` or a sidecar file:

```text
models/yolo11n.pt
models/yolo11n.pt.sha256
```

The sidecar must contain the expected 64-character SHA-256 digest. Treat `.pt`
files as trusted code artifacts, not harmless media files.

Hand tracking uses the locked `mediapipe==0.10.21` legacy hands backend. Do not
upgrade MediaPipe casually: a local audit found the newer Tasks wheel attempted
native Clearcut telemetry during task-model loading, which does not meet this
project's strict local-only runtime policy.

## Run

```powershell
uv run --locked --offline --no-sync vision-studio --camera 0 --width 640 --height 480 --mode fusion --model models/yolo11n.pt
```

For hand tracking only, no YOLO model is needed:

```powershell
uv run --locked --offline --no-sync vision-studio --camera 0 --width 640 --height 480 --mode hands
```

Useful options:

```text
--camera INT
--model TEXT
--model-sha256 TEXT
--yolo-size INT
--object-every INT
--ignore-labels TEXT
--mirror / --no-mirror
--mode objects|hands|fusion
--confidence FLOAT
--width INT
--height INT
```

`remote` is suppressed by default because the small CPU YOLO model commonly
mistakes rectangular objects for remotes. Use `--ignore-labels ""` to show every
YOLO label, or press `r` while running to toggle the remote filter.

Person detections use corner markers instead of a full box so hand landmarks
remain visible.

Press `n` to enter Fruit Ninja mode. It keeps the OpenCV window at `1600x900`,
uses `640x480` capture for higher FPS, skips YOLO while active, and uses async
index-fingertip tracking as the slice blade. Press
`r` to restart the game, or `n` again to return to the normal vision mode and
capture size. Fruit Ninja levels advance as the score rises; higher levels spawn
more fruits and move them faster.

Keyboard controls:

```text
q      quit
n      toggle Fruit Ninja hand-slicing overlay
m      cycle objects / hands / fusion
s      save screenshot to outputs/screenshots/
h      toggle HUD
f      toggle mirrored/selfie view
r      toggle remote false-positive filter; restart in Fruit Ninja
+ / -  adjust YOLO confidence
```

## Test

```powershell
uv sync --locked --extra dev
uv run --locked --offline --no-sync python -m pytest
```

The unit tests avoid opening the webcam. The runtime import smoke test skips
dependencies that are not installed yet.

Security and handoff docs live in `docs/`.
