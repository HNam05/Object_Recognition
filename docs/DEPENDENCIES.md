# Dependencies

## Direct Dependencies

`opencv-python` handles webcam capture, drawing, keyboard input, and image writing.

`ultralytics` provides YOLO object detection. It pulls in PyTorch, torchvision, requests, scipy, polars, psutil, and other packages.

`mediapipe` provides hand landmarks. It pulls in opencv-contrib-python, matplotlib, sounddevice, and related packages.

`numpy` supports image and array handling.

`typer` and `rich` provide the command-line interface and terminal output.

## Dependency Rules

Use `uv.lock` for reproducible installs:

```powershell
uv sync --locked
uv sync --locked --extra dev
uv run --locked python -m pytest
```

Use the first command for runtime-only setup. Use the second command only when
running tests or doing development work.

Do not casually add dependencies. Any new dependency should have a clear reason, a local-only runtime story, and tests or documentation that explain the security effect.

## Runtime Network Policy

Dependency installation is a setup-time action. Runtime model downloads and dependency auto-installation are disabled. Model files must be reviewed, placed under `models/`, and verified with SHA-256 before loading.
