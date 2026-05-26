# Agent Handoff

## Current Goal

This project is a local-only webcam computer vision app with strict hardware-security priorities. Keep changes conservative and security-first.

## Commands

```powershell
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
uv sync --locked --extra dev
uv lock --check
uv run --locked python -m pytest
uv run --locked vision-studio --mode hands
uv run --locked vision-studio --mode fusion --model models/yolo26n.pt
```

Use `--mode hands` for a hand-tracking webcam smoke test without YOLO. Use `--mode objects --model models/yolo26n.pt` for a YOLO-only webcam smoke test when the model file and SHA-256 are available. `fusion` falls back to object-only if the locked MediaPipe legacy hands backend is unavailable.

The default object filter suppresses `remote` because the small CPU YOLO model often labels rectangular objects as remotes. Use `--ignore-labels ""` to inspect raw YOLO output, or press `r` while running to toggle that filter. Press `f` to toggle mirrored/selfie view.

## Security Rules

Do not add network calls, remote model URLs, automatic downloads, telemetry, background services, or broad filesystem writes.

Keep outputs under `outputs/` and models under `models/`.

Do not commit model weights. Commit documentation, tests, and small source files only.

Keep `mediapipe==0.10.21` unless a future security review proves a newer backend does not attempt native telemetry. The 0.10.35 Tasks path was tested locally and attempted a Clearcut connection during task-model loading.

## Project Layout

`src/vision_studio/security.py` owns path boundaries, model trust checks, SHA-256 verification, strict offline environment, and the network guard.

`src/vision_studio/app.py` owns webcam lifecycle and runtime interaction.

`src/vision_studio/detectors.py` owns YOLO and MediaPipe adapters.

`tests/` should cover security rules before behavior is changed.
