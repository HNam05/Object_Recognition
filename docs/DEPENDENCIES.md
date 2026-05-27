# Dependencies

## Direct Dependencies

`opencv-python` handles webcam capture, drawing, keyboard input, and image writing.

`ultralytics` provides YOLO object detection. It pulls in PyTorch, torchvision, requests, scipy, polars, psutil, and other packages.

`mediapipe==0.10.21` provides the legacy hands backend used for hand landmarks. It pulls in opencv-contrib-python, matplotlib, sounddevice, protobuf, jax, jaxlib, sentencepiece, scipy, and related packages. Keep this pin unless a security review approves a newer backend.

`numpy` supports image and array handling.

`typer` and `rich` provide the command-line interface and terminal output.

## Dependency Rules

Use `uv.lock` for reproducible installs:

```powershell
uv sync --locked
uv sync --locked --extra dev
uv run --locked --offline --no-sync python -m pytest
```

Use the first command for runtime-only setup. Use the second command only when
running tests or doing development work.

Do not casually add dependencies or upgrade heavy vision libraries. Any new dependency should have a clear reason, a local-only runtime story, and tests or documentation that explain the security effect.

## Runtime Network Policy

Dependency installation is a setup-time action. Runtime model downloads and dependency auto-installation are disabled. YOLO model files must be reviewed, placed under `models/`, and verified with SHA-256 before loading.

MediaPipe Tasks is not used by default. A local audit of a newer Tasks wheel observed a native Clearcut connection attempt during task-model loading, which Python-level socket blocking cannot guarantee to stop.
