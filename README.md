# Webcam AI Vision Studio

A CPU-friendly computer vision playground for a laptop webcam. It combines
OpenCV video capture, Ultralytics YOLO object detection, MediaPipe hand
landmarks, tracking trails, screenshots, and a live HUD.

## Setup

This repository uses `uv` so the runtime stays isolated from your system
Python. If `uv` has trouble with its default cache directory on Windows, pin it
inside the repo first:

```powershell
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
uv sync --locked
```

The app is strict-offline at runtime. It will not download YOLO weights for you.
Place trusted model files under `models/`, and provide a SHA-256 digest either
with `--model-sha256` or a sidecar file:

```text
models/yolo26n.pt
models/yolo26n.pt.sha256
```

The sidecar must contain the expected 64-character SHA-256 digest. Treat `.pt`
files as trusted code artifacts, not harmless media files.

## Run

```powershell
uv run --locked vision-studio --camera 0 --width 1280 --height 720 --mode fusion --model models/yolo26n.pt
```

Useful options:

```text
--camera INT
--model TEXT
--model-sha256 TEXT
--mode objects|hands|fusion
--confidence FLOAT
--width INT
--height INT
```

Keyboard controls:

```text
q      quit
m      cycle objects / hands / fusion
s      save screenshot to outputs/screenshots/
h      toggle HUD
+ / -  adjust YOLO confidence
```

## Test

```powershell
uv sync --locked --extra dev
uv run --locked python -m pytest
```

The unit tests avoid opening the webcam. The runtime import smoke test skips
dependencies that are not installed yet.

Security and handoff docs live in `docs/`.
